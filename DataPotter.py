import networkx as nx
import matplotlib.pyplot as plt
from collections import deque
import os

# ========== 配置部分 ==========
FILE_PATH = "./Datasets/mind/kg.txt"          # 三元组文件路径
DELIMITER = " "                     # 文件分隔符，如 '\t'
MAX_DEPTH = 7                       # 探索深度（从每个头实体出发）
SAVE_IMAGES = True                  # True: 保存图片到文件夹; False: 直接显示窗口
OUTPUT_DIR = "subgraph_images"      # 保存图片的文件夹（当 SAVE_IMAGES=True 时有效）
# =============================

# 设置中文字体（根据系统环境调整）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def load_triples_from_file(file_path, delimiter=','):
    """
    从文本文件加载三元组，每行格式：头实体,关系,尾实体
    可指定分隔符（如 '\t' 用于制表符分隔）
    返回三元组列表 [(head, relation, tail), ...]
    """
    triples = []
    with open(file_path, 'r', encoding='utf-8-sig') as f:  # utf-8-sig 自动处理 BOM
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith('#'):  # 忽略空行和注释行
                continue
            parts = line.split(delimiter)
            if len(parts) != 3:
                print(f"警告：第 {line_num} 行格式不正确，已跳过: {line}")
                continue
            head, relation, tail = [part.strip() for part in parts]
            triples.append((head, relation, tail))
    return triples

def build_graph_from_triples(triples):
    """根据三元组构建有向图"""
    G = nx.DiGraph()
    for head, relation, tail in triples:
        G.add_edge(head, tail, label=relation)
    return G

def extract_subgraph_by_bfs(G, start_entity, max_depth=2):
    """
    从起始实体开始，通过BFS提取指定深度内的子图
    仅沿出边方向探索（头实体 -> 尾实体）
    """
    queue = deque()
    queue.append((start_entity, 0))
    
    visited_entities = set()
    visited_edges = set()
    
    while queue:
        entity, depth = queue.popleft()
        if entity in visited_entities:
            continue
        visited_entities.add(entity)
        
        if depth >= max_depth:
            continue
        
        # 遍历所有出边
        for _, tail, key in G.out_edges(entity, data=True):
            edge = (entity, tail)
            if edge not in visited_edges:
                visited_edges.add(edge)
            if tail not in visited_entities:
                queue.append((tail, depth + 1))
    
    # 构建子图
    subG = nx.DiGraph()
    for u, v in visited_edges:
        attrs = G.get_edge_data(u, v)
        subG.add_edge(u, v, **attrs)
    return subG

def visualize_subgraph(subG, title="知识图谱子图", save_path=None, scale_by_degree = True,min_size = 50, max_size = 3000):
    """可视化子图，可选择保存到文件或显示"""
    if subG.number_of_nodes() == 0:
        print("子图为空，无法可视化。")
        return
    if scale_by_degree:
        degrees = dict(subG.degree())
        max_deg = max(degrees.values()) if degrees else 1
        min_deg = min(degrees.values()) if degrees else 0
        if max_deg == min_deg:
            node_sizes = [ (min_size + max_size) / 2 ] * len(subG.nodes())
        else:
            node_sizes = [
                    min_size + (max_size - min_size) * (deg - min_deg) / (max_deg - min_deg)
                    for deg in degrees.values()]
    else:
        node_sizes = [1500] * len(subG.nodes())
        
    plt.figure(figsize=(24, 16))
    pos = nx.spring_layout(subG, k=2, seed=42)
    
    nx.draw_networkx_nodes(subG, pos, node_color='lightblue', node_size=1500)
    nx.draw_networkx_edges(subG, pos, edge_color='gray', arrows=True, arrowstyle='->', arrowsize=10)
    nx.draw_networkx_labels(subG, pos, font_size=10, font_family='sans-serif')
    
    edge_labels = {(u, v): data.get('label', '') for u, v, data in subG.edges(data=True)}
    nx.draw_networkx_edge_labels(subG, pos, edge_labels=edge_labels, font_size=8)
    
    plt.title(title)
    plt.axis('off')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"子图已保存至: {save_path}")
    else:
        plt.show()

def main():
    # 1. 加载三元组
    print("正在加载三元组...")
    triples = load_triples_from_file(FILE_PATH, DELIMITER)
    if not triples:
        print("未加载到任何三元组，请检查文件。")
        return
    print(f"成功加载 {len(triples)} 条三元组。")

    # 2. 构建完整图
    fullG = build_graph_from_triples(triples)

    # 3. 获取所有头实体（有出边的节点）
    head_entities = [node for node, out_deg in fullG.out_degree() if out_deg > 0]
    print(f"共发现 {len(head_entities)} 个头实体：{head_entities}")

    if not head_entities:
        print("没有头实体，程序退出。")
        return

    # 如果选择保存图片，确保输出文件夹存在
    if SAVE_IMAGES:
        os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 询问用户是否继续（当实体较多时）
    if len(head_entities) > 10:
        response = input(f"共有 {len(head_entities)} 个头实体，将 {'保存图片' if SAVE_IMAGES else '显示窗口'}。是否继续？(y/n): ")
        if response.lower() != 'y':
            print("操作取消。")
            return

    # 4. 遍历每个头实体，提取子图并可视化
    for i, start in enumerate(head_entities, 1):
        print(f"处理第 {i}/{len(head_entities)} 个头实体: '{start}'")
        subG = extract_subgraph_by_bfs(fullG, start, max_depth=MAX_DEPTH)
        
        if SAVE_IMAGES:
            # 生成安全的文件名（替换可能不合法的字符）
            safe_name = "".join(c for c in start if c.isalnum() or c in (' ', '-', '_')).rstrip()
            if not safe_name:
                safe_name = f"entity_{i}"
            save_path = os.path.join(OUTPUT_DIR, f"{safe_name}_depth{MAX_DEPTH}.png")
            visualize_subgraph(subG, title=f"头实体 '{start}' 的子图 (深度 {MAX_DEPTH})", save_path=save_path)
        else:
            visualize_subgraph(subG, title=f"头实体 '{start}' 的子图 (深度 {MAX_DEPTH})")
            # 显示窗口后暂停，避免窗口一闪而过（用户可按关闭继续下一个）
            if i < len(head_entities):
                input("按 Enter 键继续下一个...")

    print("所有头实体处理完毕。")

if __name__ == "__main__":
    main()