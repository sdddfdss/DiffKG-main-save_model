
#新加入了可视化，查看测试中为什么做不好
import torch
import Utils.TimeLogger as logger
from Utils.TimeLogger import log
from Params import args
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use('Agg')   
from sklearn.decomposition import PCA
from Model import Model, Denoise, GaussianDiffusion
from DataHandler import DataHandler
import numpy as np
import pickle
from Utils.Utils import *
import os
import random

class Coach:
	def __init__(self, handler):
		self.handler = handler

		print('USER', args.user, 'ITEM', args.item)
		print('NUM OF INTERACTIONS', self.handler.trnLoader.dataset.__len__())
		self.metrics = dict()
		mets = ['Loss', 'preLoss', 'Recall', 'NDCG']
		for met in mets:
			self.metrics['Train' + met] = list()
			self.metrics['Test' + met] = list()
	
	def makePrint(self, name, ep, reses, save):
		ret = 'Epoch %d/%d, %s: ' % (ep, args.epoch, name)
		for metric in reses:
			val = reses[metric]
			ret += '%s = %.4f, ' % (metric, val)
			tem = name + metric
			if save and tem in self.metrics:
				self.metrics[tem].append(val)
		ret = ret[:-2] + '  '
		return ret
	def save_model(self, epoch, recall, ndcg):
		save_dir = f"checkpoints/{args.save_path}"
		os.makedirs(save_dir, exist_ok=True)
		torch.save({
        'epoch': epoch,
        'recall': recall,
        'ndcg': ndcg,
        'model_state_dict': self.model.state_dict(),
        'denoise_model_state_dict': self.denoise_model.state_dict(),
        'optimizer_state_dict': self.opt.state_dict(),
        'denoise_optimizer_state_dict': self.denoise_opt.state_dict(),
        'args': args,
        'user_num': args.user,
        'item_num': args.item,
        'entity_num': args.entity_n,
        'relation_num': args.relation_num,
		   }, f"{save_dir}/best_model.pt")
		print(f"Best model saved at epoch {epoch} (Recall={recall:.4f}, NDCG={ndcg:.4f})")
	def visualize_embeddings(self, user_emb ,item_emb ,epoch ,save_dir='./vis'):
		"""
        user_emb: numpy array (num_users, dim)
        item_emb: numpy array (num_items, dim)
        epoch: int, current epoch number
        save_dir: directory to save images"""
		max_points = 2000
		if len(user_emb) > max_points:
			idx_u = np.random.choice(len(user_emb), max_points, replace=False)
			user_emb = user_emb[idx_u]
			user_labels = ['user'] * max_points
		else:
			user_labels = ['user'] * max_points
		if len(item_emb) > max_points:
			idx_i = np.random.choice(len(item_emb), max_points, replace=False)
			item_emb = item_emb[idx_i]
			item_labels = ['item'] * max_points
		else:
			item_labels = ['item'] * max_points
		
		all_embeds = np.vstack([user_emb, item_emb])
		labels = user_labels + item_labels
		if all_embeds.shape[0] == 0:
			print("No data to visualize")
			return
		pca = PCA(n_components=2, random_state=42)
		embeds_2d = pca.fit_transform(all_embeds)
		
		all_embeds = np.vstack([user_emb, item_emb])
		embeds_2d = pca.fit_transform(all_embeds)
		if not os.path.exists(save_dir):
			os.makedirs(save_dir)
		plt.figure(figsize=(10, 8))
		colors = {'user': 'blue', 'item': 'red'}
		for label, color in colors.items():
			mask = np.array(labels) == label
			plt.scatter(embeds_2d[mask, 0], embeds_2d[mask, 1], c=color, label=label, alpha=0.6, s=10)
		plt.legend()
		plt.title(f'User and Item Embeddings (Epoch {epoch})')
		plt.savefig(os.path.join(save_dir, f'embeds_epoch_{epoch}.png'))
		plt.close()
		print(f"Embedding visualization saved to {os.path.join(save_dir, f'embeds_epoch_{epoch}.png')}")
		
	def run(self):
		self.prepareModel()
		log('Model Prepared')
		log('Model Initialized')

		recallMax = 0
		ndcgMax = 0
		bestEpoch = 0

		for ep in range(0, 75):
			self.current_epoch = ep
			
			tstFlag = (ep % args.tstEpoch == 0)
			reses = self.trainEpoch()
			log(self.makePrint('Train', ep, reses, tstFlag))
			if tstFlag:
				reses = self.testEpoch()
				if (reses['Recall'] > recallMax):
					recallMax = reses['Recall']
					ndcgMax = reses['NDCG']
					bestEpoch = ep
					self.save_model(ep, recallMax, ndcgMax) #在这里保存模型
				log(self.makePrint('Test', ep, reses, tstFlag))
			print()
		print('Best epoch : ', bestEpoch, ' , Recall : ', recallMax, ' , NDCG : ', ndcgMax)

	def prepareModel(self):
		self.model = Model(self.handler).cuda()
		self.opt = torch.optim.Adam(self.model.parameters(), lr=args.lr, weight_decay=0)

		self.diffusion_model = GaussianDiffusion(args.noise_scale, args.noise_min, args.noise_max, args.steps).cuda()
		out_dims = eval(args.dims) + [args.entity_n]
		in_dims = out_dims[::-1]
		self.denoise_model = Denoise(in_dims, out_dims, args.d_emb_size, norm=args.norm).cuda()
		self.denoise_opt = torch.optim.Adam(self.denoise_model.parameters(), lr=args.lr, weight_decay=0)

	def trainEpoch(self):
		#新增接收位
		trnLoader = self.handler.trnLoader
		trnLoader.dataset.negSampling()
		epLoss, epRecLoss, epClLoss = 0, 0, 0
		epDiLoss, epUKLoss = 0, 0
		steps = trnLoader.dataset.__len__() // args.batch

		diffusionLoader = self.handler.diffusionLoader

		for i, batch in enumerate(diffusionLoader):
			
			batch_item, batch_index , sparse_flag= batch
			batch_item, batch_index = batch_item.cuda(), batch_index.cuda()
			sparse_flag = sparse_flag.cuda()  # 移到 GPU
			ui_matrix = self.handler.ui_matrix
			
			iEmbeds = self.model.getEntityEmbeds().detach()
			uEmbeds = self.model.getUserEmbeds().detach()

			self.denoise_opt.zero_grad()

			diff_loss, ukgc_loss = self.diffusion_model.training_losses(self.denoise_model, batch_item, ui_matrix, uEmbeds, iEmbeds, batch_index,sparse_flag)
			loss = diff_loss.mean() * (1-args.e_loss) + ukgc_loss.mean() * args.e_loss

			epDiLoss += diff_loss.mean().item()
			epUKLoss += ukgc_loss.mean().item()

			loss.backward()

			self.denoise_opt.step()

			log('Diffusion Step %d/%d' % (i, diffusionLoader.dataset.__len__() // args.batch), save=False, oneline=True)

		log('')
		log('Start to re-build kg')

		with torch.no_grad():
			denoised_edges = []
			h_list = []
			t_list = []

			for _, batch in enumerate(diffusionLoader):
				
				batch_item, batch_index ,sparse_flag = batch
				batch_item, batch_index = batch_item.cuda(), batch_index.cuda()
				sparse_flag = sparse_flag.cuda()
				# 按样本分别去噪，收集结果
				denoised_samples = []
				for j in range(batch_item.shape[0]):
					flag = sparse_flag[j].item()
					denoised = self.diffusion_model.p_sample(self.denoise_model, batch_item[j:j+1], args.sampling_steps, sparse_flag=flag)
					denoised_samples.append(denoised)
				denoised_batch = torch.cat(denoised_samples, dim=0)
				#denoised_batch = self.diffusion_model.p_sample(self.denoise_model, batch_item, args.sampling_steps)
				top_item, indices_ = torch.topk(denoised_batch, k=args.rebuild_k)
				for i in range(batch_index.shape[0]):
					for j in range(indices_[i].shape[0]):
						h_list.append(batch_index[i])
						t_list.append(indices_[i][j])

			edge_set = set()
			for index in range(len(h_list)):
				edge_set.add((int(h_list[index].cpu().numpy()), int(t_list[index].cpu().numpy())))
			for index in range(len(h_list)):
				if (int(t_list[index].cpu().numpy()), int(h_list[index].cpu().numpy())) not in edge_set:
					h_list.append(t_list[index])
					t_list.append(h_list[index])

			relation_dict = self.handler.relation_dict
			for index in range(len(h_list)):
				try:
					denoised_edges.append([h_list[index], t_list[index], relation_dict[int(h_list[index].cpu().numpy())][int(t_list[index].cpu().numpy())]])
				except Exception:
					continue
			graph_tensor = torch.tensor(denoised_edges)
			index_ = graph_tensor[:, :-1]
			type_ = graph_tensor[:, -1]
			denoisedKG = (index_.t().long().cuda(), type_.long().cuda())
		
		log('KG built!')

		with torch.no_grad():
			index_, type_ = denoisedKG
			mask = ((torch.rand(type_.shape[0]) + args.keepRate).floor()).type(torch.bool)
			denoisedKG = (index_[:, mask], type_[mask])
			self.generatedKG = denoisedKG

		for i, tem in enumerate(trnLoader):
			ancs, poss, negs = tem
			ancs = ancs.long().cuda()
			poss = poss.long().cuda()
			negs = negs.long().cuda()

			self.opt.zero_grad()

			if args.cl_pattern == 0:
				usrEmbeds, itmEmbeds = self.model(self.handler.torchBiAdj, kg=denoisedKG)
			else:
				usrEmbeds, itmEmbeds = self.model(self.handler.torchBiAdj)
			ancEmbeds = usrEmbeds[ancs]
			posEmbeds = itmEmbeds[poss]
			negEmbeds = itmEmbeds[negs]

			scoreDiff = pairPredict(ancEmbeds, posEmbeds, negEmbeds)
			bprLoss = - (scoreDiff).sigmoid().log().sum() / args.batch
			regLoss = calcRegLoss(self.model) * args.reg

			if args.cl_pattern == 0:
				usrEmbeds_kg, itmEmbeds_kg = self.model(self.handler.torchBiAdj)
			else:
				usrEmbeds_kg, itmEmbeds_kg = self.model(self.handler.torchBiAdj, kg = denoisedKG)
			denoisedKGEmbeds = torch.concat([usrEmbeds, itmEmbeds], axis=0)
			kgEmbeds = torch.concat([usrEmbeds_kg, itmEmbeds_kg], axis=0)

			clLoss = (contrastLoss(kgEmbeds[args.user:], denoisedKGEmbeds[args.user:], poss, args.temp) + contrastLoss(kgEmbeds[:args.user], denoisedKGEmbeds[:args.user], ancs, args.temp)) * args.ssl_reg

			loss = bprLoss + regLoss + clLoss

			epLoss += loss.item()
			epRecLoss += bprLoss.item()
			epClLoss += clLoss.item()

			loss.backward()
			self.opt.step()

			log('Step %d/%d: loss = %.3f, regLoss = %.3f' % (i, steps, loss, regLoss), save=False, oneline=True)

		ret = dict()
		ret['Loss'] = epLoss / steps
		ret['recLoss'] = epRecLoss / steps
		ret['clLoss'] = epClLoss / steps
		ret['diLoss'] = epDiLoss / diffusionLoader.dataset.__len__()
		ret['UKGCLoss'] = epUKLoss / diffusionLoader.dataset.__len__()
		return ret

	def testEpoch(self):
		tstLoader = self.handler.tstLoader
		epRecall, epNdcg = [0] * 2
		i = 0
		num = tstLoader.dataset.__len__()
		steps = num // args.tstBat

		with torch.no_grad():
			if args.cl_pattern == 0:
				denoisedKG = self.generatedKG
				usrEmbeds, itmEmbeds = self.model(self.handler.torchBiAdj, mess_dropout=False, kg=denoisedKG)
			else:
				usrEmbeds, itmEmbeds = self.model(self.handler.torchBiAdj, mess_dropout=False)
		if self.current_epoch % 2 == 0:
			user_np = usrEmbeds.cpu().numpy()
			item_np = itmEmbeds.cpu().numpy()
			self.visualize_embeddings(user_np, item_np ,self.current_epoch,save_dir='./vis')
		for usr, trnMask in tstLoader:
			i += 1
			usr = usr.long().cuda()
			trnMask = trnMask.cuda()

			allPreds = t.mm(usrEmbeds[usr], t.transpose(itmEmbeds, 1, 0)) * (1 - trnMask) - trnMask * 1e8
			_, topLocs = t.topk(allPreds, args.topk)
			recall, ndcg = self.calcRes(topLocs.cpu().numpy(), self.handler.tstLoader.dataset.tstLocs, usr)
			epRecall += recall
			epNdcg += ndcg
			log('Steps %d/%d: recall = %.2f, ndcg = %.2f' % (i, steps, recall, ndcg), save=False, oneline=True)
		ret = dict()
		ret['Recall'] = epRecall / num
		ret['NDCG'] = epNdcg / num
		return ret

	def calcRes(self, topLocs, tstLocs, batIds):
		assert topLocs.shape[0] == len(batIds)
		allRecall = allNdcg = 0
		for i in range(len(batIds)):
			temTopLocs = list(topLocs[i])
			temTstLocs = tstLocs[batIds[i]]
			tstNum = len(temTstLocs)
			maxDcg = np.sum([np.reciprocal(np.log2(loc + 2)) for loc in range(min(tstNum, args.topk))])
			recall = dcg = 0
			for val in temTstLocs:
				if val in temTopLocs:
					recall += 1
					dcg += np.reciprocal(np.log2(temTopLocs.index(val) + 2))
			recall = recall / tstNum
			ndcg = dcg / maxDcg
			allRecall += recall
			allNdcg += ndcg
		return allRecall, allNdcg
	
def seed_it(seed):
	random.seed(seed)
	os.environ["PYTHONSEED"] = str(seed)
	np.random.seed(seed)
	torch.cuda.manual_seed(seed)
	torch.cuda.manual_seed_all(seed)
	torch.backends.cudnn.deterministic = True
	torch.backends.cudnn.benchmark = True 
	torch.backends.cudnn.enabled = True
	torch.manual_seed(seed)

if __name__ == '__main__':
	
	seed_it(args.seed)
	if torch.cuda.is_available():
		device = torch.device("cuda")  # 使用 GPUdevice = torch.device("cuda")  # 使用 GPU
		print("CUDA is available. Using GPU.")
	else:
		device = torch.device("cpu")  # 使用 CPU
		print("CUDA is not available. Using CPU.")
	os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
	logger.saveDefault = True
	
	log('Start')
	handler = DataHandler()
	handler.LoadData()
	log('Load Data')

	coach = Coach(handler)
	coach.run()

