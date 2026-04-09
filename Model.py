import torch
from torch import nn
import torch.nn.functional as F
from Params import args
import numpy as np
import random
from torch_scatter import scatter_sum, scatter_softmax
import math

init = nn.init.xavier_uniform_
uniformInit = nn.init.uniform


class Model(nn.Module):
    def __init__(self, handler):
        super(Model, self).__init__()
        self.uEmbeds = nn.Parameter(init(torch.empty(args.user, args.latdim)))
        self.eEmbeds = nn.Parameter(init(torch.empty(args.entity_n, args.latdim)))
        self.rEmbeds = nn.Parameter(init(torch.empty(args.relation_num, args.latdim)))
        self.gcnLayers = nn.Sequential(*[GCNLayer() for i in range(args.gnn_layer)])
        # 移除了RGAT
        self.kg_dict = handler.kg_dict
        self.edge_index, self.edge_type = self.sampleEdgeFromDict(self.kg_dict, triplet_num=args.triplet_num)

    def getEntityEmbeds(self):
        return self.eEmbeds

    def getUserEmbeds(self):
        return self.uEmbeds

    def forward(self, adj, mess_dropout=True, kg=None):
        # 移除了RGAT调用，直接使用初始的entity embeddings
        hids_KG = self.eEmbeds
        embeds = torch.concat([self.uEmbeds, hids_KG[:args.item, :]], axis=0)
        embedsLst = [embeds]
        for gcn in self.gcnLayers:
            embeds = gcn(adj, embedsLst[-1])
            embedsLst.append(embeds)
            embeds = sum(embedsLst)
        return embeds[:args.user], embeds[args.user:]

    def sampleEdgeFromDict(self, kg_dict, triplet_num=None):
        sampleEdges = []
        for h in kg_dict:
            t_list = kg_dict[h]
            if triplet_num != -1 and len(t_list) > triplet_num:
                sample_edges_i = random.sample(t_list, triplet_num)
            else:
                sample_edges_i = t_list
            for r, t in sample_edges_i:
                sampleEdges.append([h, t, r])
        return self.getEdges(sampleEdges)

    def getEdges(self, kg_edges):
        graph_tensor = torch.tensor(kg_edges)
        index = graph_tensor[:, :-1]
        type = graph_tensor[:, -1]
        return index.t().long().cuda(), type.long().cuda()


class GCNLayer(nn.Module):
    def __init__(self):
        super(GCNLayer, self).__init__()

    def forward(self, adj, embeds):
        return torch.spmm(adj, embeds)


# 完全移除了RGAT类

class Denoise(nn.Module):
    def __init__(self, in_dims, out_dims, emb_size, norm=False, dropout=0.5):
        super(Denoise, self).__init__()
        self.in_dims = in_dims
        self.out_dims = out_dims
        self.time_emb_dim = emb_size
        self.norm = norm

        self.emb_layer = nn.Linear(self.time_emb_dim, self.time_emb_dim)

        in_dims_temp = [self.in_dims[0] + self.time_emb_dim] + self.in_dims[1:]

        out_dims_temp = self.out_dims

        self.in_layers = nn.ModuleList([nn.Linear(d_in, d_out) for d_in, d_out in zip(in_dims_temp[:-1], in_dims_temp[1:])])
        self.out_layers = nn.ModuleList([nn.Linear(d_in, d_out) for d_in, d_out in zip(out_dims_temp[:-1], out_dims_temp[1:])])

        self.drop = nn.Dropout(dropout)
        self.init_weights()

    def init_weights(self):
        for layer in self.in_layers:
            size = layer.weight.size()
            std = np.sqrt(2.0 / (size[0] + size[1]))
            layer.weight.data.normal_(0.0, std)
            layer.bias.data.normal_(0.0, 0.001)

        for layer in self.out_layers:
            size = layer.weight.size()
            std = np.sqrt(2.0 / (size[0] + size[1]))
            layer.weight.data.normal_(0.0, std)
            layer.bias.data.normal_(0.0, 0.001)

        size = self.emb_layer.weight.size()
        std = np.sqrt(2.0 / (size[0] + size[1]))
        self.emb_layer.weight.data.normal_(0.0, std)
        self.emb_layer.bias.data.normal_(0.0, 0.001)

    def forward(self, x, timesteps, mess_dropout=True):
        freqs = torch.exp(-math.log(10000) * torch.arange(start=0, end=self.time_emb_dim // 2, dtype=torch.float32) / (self.time_emb_dim // 2)).cuda()
        temp = timesteps[:, None].float() * freqs[None]
        time_emb = torch.cat([torch.cos(temp), torch.sin(temp)], dim=-1)
        if self.time_emb_dim % 2:
            time_emb = torch.cat([time_emb, torch.zeros_like(time_emb[:, :1])], dim=-1)
        emb = self.emb_layer(time_emb)
        if self.norm:
            x = F.normalize(x)
        if mess_dropout:
            x = self.drop(x)
        h = torch.cat([x, emb], dim=-1)
        for i, layer in enumerate(self.in_layers):
            h = layer(h)
            h = torch.tanh(h)
        for i, layer in enumerate(self.out_layers):
            h = layer(h)
            if i != len(self.out_layers) - 1:
                h = torch.tanh(h)

        return h


class GaussianDiffusion(nn.Module):
    """
    2026.4.1更新，新增稀疏位的steps判断，同时修改train_losses 和p_sample方法，接受稀疏标志
    """
    def __init__(self, noise_scale, noise_min, noise_max, steps, beta_fixed=True, steps_sparse=None):
        super(GaussianDiffusion, self).__init__()
        self.noise_scale = noise_scale
        self.noise_min = noise_min
        self.noise_max = noise_max
        self.steps = steps
        self.steps_sparse = steps_sparse if steps_sparse is not None else steps // 2
        self.steps_dense = steps
        if noise_scale != 0:
            self.betas = torch.tensor(self.get_betas(), dtype=torch.float64).cuda()
            if beta_fixed:
                self.betas[0] = 0.0001

        self.calculate_for_diffusion()

    def get_betas(self):
        start = self.noise_scale * self.noise_min
        end = self.noise_scale * self.noise_max
        variance = np.linspace(start, end, self.steps, dtype=np.float64)
        alpha_bar = 1 - variance
        betas = []
        betas.append(1 - alpha_bar[0])
        for i in range(1, self.steps):
            betas.append(min(1 - alpha_bar[i] / alpha_bar[i - 1], 0.999))
        return np.array(betas)

    def calculate_for_diffusion(self):
        alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(alphas, axis=0).cuda()
        self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0]).cuda(), self.alphas_cumprod[:-1]]).cuda()
        self.alphas_cumprod_next = torch.cat([self.alphas_cumprod[1:], torch.tensor([0.0]).cuda()]).cuda()

        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.log_one_minus_alphas_cumprod = torch.log(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod - 1)

        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_log_variance_clipped = torch.log(torch.cat([self.posterior_variance[1].unsqueeze(0), self.posterior_variance[1:]]))
        self.posterior_mean_coef1 = (self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod))
        self.posterior_mean_coef2 = ((1.0 - self.alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - self.alphas_cumprod))

    def p_sample(self, model, x_start, steps, sparse_flag=None):
        """
        2026.4.1 ,传入稀疏位后，确定实际步数
        """
        if steps == 0:
            x_t = x_start
            if sparse_flag is None:
                actual_steps = steps

            else:
                # t = torch.tensor([steps-1] * x_start.shape[0]).cuda()
                # x_t = self.q_sample(x_start, t)
                # sparse_flag 可以是标量或 batch 向量，此处简化：如果传入，则对所有样本使用同一规则
                actual_steps = self.steps_sparse if sparse_flag else self.steps_dense
                t_start = torch.tensor([actual_steps - 1] * x_start.shape[0]).cuda()
                x_t = self.q_sample(x_start, t_start)

                indices = list(range(self.steps))[::-1]

                for i in indices:
                    t = torch.tensor([i] * x_t.shape[0]).cuda()
                    model_mean, model_log_variance = self.p_mean_variance(model, x_t, t)
                    x_t = model_mean
                return x_t

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)
        return self._extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start + self._extract_into_tensor(
            self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise

    def _extract_into_tensor(self, arr, timesteps, broadcast_shape):
        arr = arr.cuda()
        res = arr[timesteps].float()
        while len(res.shape) < len(broadcast_shape):
            res = res[..., None]
        return res.expand(broadcast_shape)

    def p_mean_variance(self, model, x, t):
        model_output = model(x, t, False)

        model_variance = self.posterior_variance
        model_log_variance = self.posterior_log_variance_clipped

        model_variance = self._extract_into_tensor(model_variance, t, x.shape)
        model_log_variance = self._extract_into_tensor(model_log_variance, t, x.shape)

        model_mean = (self._extract_into_tensor(self.posterior_mean_coef1, t, x.shape) * model_output +
                      self._extract_into_tensor(self.posterior_mean_coef2, t, x.shape) * x)

        return model_mean, model_log_variance

    def training_losses(self, model, x_start, ui_matrix, userEmbeds, itmEmbeds, batch_index, sparse_flag):
        batch_size = x_start.size(0)
        # 根据稀疏标志确定每个样本的最大步数
        max_steps = torch.where(sparse_flag == 1, self.steps_sparse, self.steps_dense)
        ts = torch.randint(0, max_steps.max().item(), (batch_size,)).long().cuda()
        ts = torch.clamp(ts, max=max_steps - 1)  # 确保每个样本不超过其上限

        # ts = torch.randint(0, self.steps, (batch_size,)).long().cuda()
        noise = torch.randn_like(x_start)
        if self.noise_scale != 0:
            x_t = self.q_sample(x_start, ts, noise)
        else:
            x_t = x_start

        model_output = model(x_t, ts)
        mse = self.mean_flat((x_start - model_output) ** 2)

        weight = self.SNR(ts - 1) - self.SNR(ts)
        weight = torch.where((ts == 0), 1.0, weight)

        diff_loss = weight * mse

        item_user_matrix = torch.spmm(ui_matrix, model_output[:, :args.item].t()).t()
        itmEmbeds_kg = torch.mm(item_user_matrix, userEmbeds)
        ukgc_loss = self.mean_flat((itmEmbeds_kg - itmEmbeds[batch_index]) ** 2)

        return diff_loss, ukgc_loss

    def mean_flat(self, tensor):
        return tensor.mean(dim=list(range(1, len(tensor.shape))))

    def SNR(self, t):
        self.alphas_cumprod = self.alphas_cumprod.cuda()
        return self.alphas_cumprod[t] / (1 - self.alphas_cumprod[t])