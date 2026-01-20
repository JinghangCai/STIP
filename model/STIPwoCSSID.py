from math import sqrt
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.cluster.hierarchy import linkage, fcluster

try:
    import cupy as cp
    from cuml.cluster import AgglomerativeClustering

    CUML_AVAILABLE = True
except ImportError:
    CUML_AVAILABLE = False


class HierarchicalClustering(nn.Module):
    def __init__(self, node_num, num_clusters, spatio_embedding_dim, cluster_use_gpu=False):
        super().__init__()
        self.node_num = node_num
        self.num_clusters = num_clusters
        self.spatio_embedding_dim = spatio_embedding_dim
        self.use_gpu = cluster_use_gpu

        # 添加精度控制参数
        self.use_double_precision = True  # 设置为 True 以使用双精度
        self.normalize_data = True  # 是否标准化数据

        self.cluster_ids = nn.Parameter(torch.zeros(node_num, dtype=torch.int), requires_grad=False)  # [N]

    def forward_cpu(self, X, device):
        X = X.detach().cpu().numpy()
        Z = linkage(X, method='ward', metric='euclidean')
        cluster_ids = fcluster(Z, t=self.num_clusters, criterion='maxclust') - 1
        cluster_ids = torch.tensor(cluster_ids, dtype=torch.int, device=device)
        return cluster_ids

    def forward_gpu(self, X, device):
        # 确保使用双精度
        if self.use_double_precision:
            X = X.detach().to(torch.float64)  # 转换为双精度

        # 数据标准化（在GPU上直接计算）
        if self.normalize_data:
            mean = torch.mean(X, dim=0, keepdim=True)
            std = torch.std(X, dim=0, keepdim=True)
            std[std == 0] = 1  # 避免除零
            X = (X - mean) / std

        # 转换为 cupy 数组，但不要通过 CPU
        X_cp = cp.asarray(X.detach())

        try:
            clustering = AgglomerativeClustering(
                n_clusters=self.num_clusters,
                metric='euclidean',
                linkage='single'
            )
            clustering.fit(X_cp)
            cluster_ids_cp = clustering.labels_

        except Exception as e:
            print(f"GPU 聚类失败: {e}")
            # 降级到 CPU 版本（但需要转换到 CPU）
            print("降级到 CPU 版本...")
            return self.forward_cpu(X, device)

        # 直接使用 cupy 到 torch 的转换
        cluster_ids = torch.as_tensor(cluster_ids_cp, device=device, dtype=torch.int)
        return cluster_ids

    def forward(self, X):  # [N, d]
        if not self.training:
            return self.cluster_ids

        device = X.device

        # 检查聚类数是否有效
        if self.num_clusters <= 0 or self.num_clusters > X.shape[0]:
            print(f"警告: 聚类数 {self.num_clusters} 无效, 调整为节点数的一半")
            self.num_clusters = max(2, X.shape[0] // 2)

        try:
            if self.use_gpu and CUML_AVAILABLE:
                cluster_ids = self.forward_gpu(X, device)
            else:
                cluster_ids = self.forward_cpu(X, device)
        except Exception as e:
            print(f"所有聚类方法失败: {e}")
            # 返回随机聚类作为后备
            cluster_ids = torch.randint(0, self.num_clusters, (self.node_num,), device=device, dtype=torch.int)

        self.cluster_ids.data = cluster_ids
        return cluster_ids


def cluster_mean_embeddings(E, cluster_ids, K):
    """
    Args:
        E: [N, d] 节点嵌入
        cluster_ids: [N] 聚类ID，从0到K-1
        K: 聚类个数

    Returns:
        E2: [K, d] 每个聚类的平均嵌入
    """
    cluster_ids_expanded = cluster_ids.unsqueeze(1).expand(-1, E.size(1)).type(torch.int64)

    E2 = torch.zeros(K, E.size(1), device=E.device)
    E2 = E2.scatter_reduce(
        0, cluster_ids_expanded, E, reduce='mean', include_self=False
    )

    return E2


def cluster_mean_traffic_flow(X, cluster_ids, K):
    """
    Args:
        X: [B, T, N, C] 输入张量
        cluster_ids: [N] 聚类ID，从0到K-1
        K: 聚类个数

    Returns:
        X2: [B, T, K, C] 聚类平均后的张量
    """
    B, T, N, C = X.shape

    X_flat = X.reshape(B * T, N, C)

    cluster_ids_expanded = cluster_ids.unsqueeze(0).unsqueeze(-1)  # [1, N, 1]
    cluster_ids_expanded = cluster_ids_expanded.expand(B * T, -1, C).type(torch.int64)  # [B*T, N, C]

    X2_flat = torch.zeros(B * T, K, C, device=X.device)
    X2_flat = X2_flat.scatter_reduce(
        1, cluster_ids_expanded, X_flat, reduce='mean', include_self=False
    )

    X2 = X2_flat.reshape(B, T, K, C)

    return X2


class TimeConvDownsample(nn.Module):
    def __init__(self, kernel_size=2, stride=2):
        super().__init__()
        self.conv = nn.AvgPool1d(kernel_size=kernel_size, stride=stride)

    def forward(self, x):
        B, T, N, C = x.shape
        x = x.permute(0, 2, 3, 1).reshape(-1, C, T)
        x = self.conv(x)
        x = x.view(B, N, C, -1).permute(0, 3, 1, 2)
        return x


class TimeSeriesEmbedTLinear(nn.Module):
    def __init__(self,
                 input_len: int = 12,  # T
                 embed_dim: int = 32,  # d
                 ):
        super().__init__()
        self.t_linear = nn.Linear(input_len, embed_dim)

    def forward(self, x):  # [B, T, N, 1]
        x = x.squeeze(-1)  # [B, T, N]
        x = x.permute(0, 2, 1)  # [B, N, T]
        x = self.t_linear(x)  # [B, N, d]
        x = x.permute(0, 2, 1)  # [B, d, N]
        x = x.unsqueeze(-1)  # [B, d, N, 1]
        return x  # [B, d, N, 1]


def full_attention(queries, keys, values, dropout_p):
    B, L, H, E = queries.shape
    _, S, _, D = values.shape
    scale = 1. / sqrt(E)
    scores = torch.einsum("blhe,bshe->bhls", queries, keys)
    A = torch.dropout(torch.softmax(scale * scores, dim=-1), dropout_p, dropout_p > 0)
    V = torch.einsum("bhls,bshd->blhd", A, values)
    return V.contiguous()


class AttentionLayer(nn.Module):
    def __init__(self, c_in: int, c_hid: int, n_heads: int, dropout: float):
        super().__init__()
        self.dropout_rate = dropout
        self.n_heads = n_heads
        self.query_projection = nn.Linear(c_in, c_hid)
        self.key_projection = nn.Linear(c_in, c_hid)
        self.value_projection = nn.Linear(c_in, c_hid)
        self.out_projection = nn.Linear(c_hid, c_in)

    def forward(self, queries, keys, values):
        # queries, keys, values: [B, N, c_in]
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads

        queries = self.query_projection(queries).view(B, L, H, -1)  # [B, N, H, c_hid//H]
        keys = self.key_projection(keys).view(B, S, H, -1)  # [B, N, H, c_hid//H]
        values = self.value_projection(values).view(B, S, H, -1)  # [B, N, H, c_hid//H]

        out = full_attention(queries, keys, values, dropout_p=self.dropout_rate if self.training else 0)
        # [B, N, H, c_hid//H]

        out = out.reshape(B, L, -1)  # [B, N, c_hid]
        out = self.out_projection(out)  # [B, N, c_in]

        return out  # [B, N, c_in]


class TrmBlock(nn.Module):
    def __init__(self, c_in: int, c_hid: int, n_heads: int, dropout: float):
        super().__init__()
        self.attention = AttentionLayer(c_in, c_hid, n_heads, dropout)
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(c_in)
        self.norm2 = nn.LayerNorm(c_in)
        self.linear1 = nn.Linear(c_in, c_hid)
        self.linear2 = nn.Linear(c_hid, c_in)

    def forward(self, x):  # [B, N, C]
        y = self.attention(x, x, x)
        x = x + self.dropout(y)
        x = self.norm1(x)
        y = x
        y = self.linear1(y)
        y = F.relu(y)
        y = self.dropout(y)
        y = self.linear2(y)
        y = self.dropout(y)
        x = self.norm2(x + y)
        return x


class STransformer(nn.Module):
    def __init__(self,
                 t_in: int = 12,
                 c_in: int = 1,
                 c_hid: int = 64,
                 n_heads: int = 4,
                 dropout: float = 0.1,
                 trm_layer: int = 1):
        super().__init__()
        self.spatio_transformers = nn.Sequential(*[TrmBlock(t_in * c_in, c_hid, n_heads, dropout)
                                                   for _ in range(trm_layer)])

    def forward(self, x):  # [B, T, N, C]
        B, T, N, C = x.shape
        x = x.permute(0, 2, 1, 3)  # [B, N, T, C]
        x = x.reshape((B, N, -1))  # [B, N, T*C]
        x = self.spatio_transformers(x)  # [B, N, T*C]
        x = x.reshape((B, N, T, C))  # [B, N, T, C]
        x = x.permute(0, 2, 1, 3)  # [B, T, N, C]
        return x  # [B, T, N, C]


class MLPConv2d(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Conv2d(in_channels=input_dim, out_channels=hidden_dim, kernel_size=(1, 1), bias=True)
        self.fc2 = nn.Conv2d(in_channels=hidden_dim, out_channels=input_dim, kernel_size=(1, 1), bias=True)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(p=0.15)

    def forward(self, input_data: torch.Tensor) -> torch.Tensor:  # [B, d, N, 1]
        hidden = self.fc1(input_data)  # [B, h, N, 1]
        hidden = self.act(hidden)
        hidden = self.drop(hidden)
        hidden = self.fc2(hidden)  # [B, d, N, 1]
        hidden = hidden + input_data
        return hidden  # [B, d, N, 1]


class MLPConv2dSequential(nn.Module):
    def __init__(self, input_dim, num_layer):
        super().__init__()
        self.sequential = nn.Sequential(*[MLPConv2d(input_dim, input_dim) for _ in range(num_layer)])

    def forward(self, x):  # [B, d, N, 1]
        x = self.sequential(x)  # [B, d, N, 1]
        return x  # [B, d, N, 1]


class MLPSTransformer(nn.Module):
    def __init__(self, input_dim, attention_dim, num_layer, use_transformer):
        super().__init__()
        self.input_dim = input_dim
        self.attention_dim = attention_dim
        self.num_layer = num_layer
        self.use_transformer = use_transformer

        self.t_mlp = MLPConv2dSequential(self.input_dim, self.num_layer)
        if self.use_transformer:
            self.s_transformer = STransformer(t_in=self.attention_dim,
                                              c_in=1,
                                              c_hid=64,
                                              n_heads=4,
                                              dropout=0.1,
                                              trm_layer=1)
            self.proj = nn.Linear(self.input_dim + self.attention_dim, self.input_dim)
        else:
            self.proj = nn.Linear(self.input_dim, self.input_dim)

    def forward(self, x):  # [B, d, N, 1]
        x_t = self.t_mlp(x)  # [B, d, N, 1]
        if self.use_transformer:
            x_s = self.s_transformer(x[:, :self.attention_dim, :, :])  # [B, d//2, N, 1]
            x = torch.concat([x_t, x_s], dim=1)  # [B, 3*d//2, N, 1]
        else:
            x = x_t
        x = self.proj(x.permute(0, 3, 2, 1)).permute(0, 3, 2, 1)
        return x  # [B, d, N, 1]


class STIDformer(nn.Module):
    def __init__(self,
                 node_num,
                 input_len,  # 12, 输入时间步数，T
                 input_dim,  # 1, 输入时间序列维度
                 output_len,  # 12, 6, 3, 1, 输出时间步数
                 node_dim,  # 结点嵌入维度
                 embed_dim,  # 时间序列嵌入维度，d
                 temp_dim_tid,  # 时间嵌入维度，一天中的位置
                 temp_dim_diw,  # 时间嵌入维度，一周中的位置
                 use_transformer,
                 time_of_day_size=288,  # 一天的时间步数
                 day_of_week_size=7,  # 一周的时间步数
                 num_layer=3,  # 隐藏层数
                 ):
        super().__init__()
        self.node_num = node_num
        self.input_len = input_len
        self.input_dim = input_dim
        self.output_len = output_len
        self.num_layer = num_layer
        self.node_dim = node_dim
        self.embed_dim = embed_dim
        self.temp_dim_tid = temp_dim_tid
        self.temp_dim_diw = temp_dim_diw
        self.use_transformer = use_transformer
        self.time_of_day_size = time_of_day_size
        self.day_of_week_size = day_of_week_size

        self.spatial_embed = nn.Parameter(torch.empty(self.node_num, self.node_dim))
        self.time_in_day_emb = nn.Parameter(torch.empty(self.time_of_day_size, self.temp_dim_tid))  # [288, d]
        self.day_in_week_emb = nn.Parameter(torch.empty(self.day_of_week_size, self.temp_dim_diw))  # [7, d]

        nn.init.xavier_uniform_(self.spatial_embed)
        nn.init.xavier_uniform_(self.time_in_day_emb)
        nn.init.xavier_uniform_(self.day_in_week_emb)

        self.hidden_dim = self.embed_dim + self.node_dim + self.temp_dim_tid + self.temp_dim_diw

        self.time_series_emb_layer = TimeSeriesEmbedTLinear(input_len=self.input_len, embed_dim=self.embed_dim)
        self.encoder = MLPSTransformer(input_dim=self.hidden_dim,
                                       attention_dim=self.embed_dim + self.node_dim,
                                       num_layer=self.num_layer,
                                       use_transformer=self.use_transformer)

        # regression
        self.regression_layer = nn.Conv2d(
            in_channels=self.hidden_dim, out_channels=self.output_len, kernel_size=(1, 1), bias=True)

    def forward(self, input_data, node_emb, index):  # [B, T, N, C], [N, d], [B]
        batch_size, _, num_nodes, _ = input_data.shape
        input_data = input_data.transpose(1, 2).contiguous().view(batch_size, num_nodes, -1) \
            .transpose(1, 2).unsqueeze(-1)  # [B, T*C, N, 1]
        hidden = [
            self.time_series_emb_layer(input_data)  # [B, d, N, 1]
        ]
        node_emb = node_emb.unsqueeze(0).expand(batch_size, -1, -1).transpose(1, 2).unsqueeze(-1)  # [B, d, N, 1]
        hidden.append(node_emb)
        if self.temp_dim_tid is not None and self.temp_dim_tid != 0:
            time_in_day_index = index % self.time_of_day_size  # [B]
            time_in_day_emb = self.time_in_day_emb[time_in_day_index]  # [B, d]
            time_in_day_emb = time_in_day_emb[:, :, None, None].repeat(1, 1, num_nodes, 1)  # [B, d, N, 1]
            hidden.append(time_in_day_emb)
        if self.temp_dim_diw is not None and self.temp_dim_diw != 0:
            day_in_week_index = (index // self.time_of_day_size) % self.day_of_week_size  # [B]
            day_in_week_emb = self.day_in_week_emb[day_in_week_index]  # [B, d]
            day_in_week_emb = day_in_week_emb[:, :, None, None].repeat(1, 1, num_nodes, 1)  # [B, d, N, 1]
            hidden.append(day_in_week_emb)
        hidden = torch.cat(hidden, dim=1)  # [B, 4d, N, 1]
        prediction = self.encoder(hidden)  # [B, 4d, N, 1]
        prediction = self.regression_layer(prediction)  # [B, 12, N, 1]

        return hidden, prediction


class Fusion(nn.Module):
    def __init__(self, dim, layer_num):
        super().__init__()
        self.d = dim
        self.l = layer_num
        self.E_dim = (self.l * 2 + 2) * self.d
        self.gate = MLPConv2dSequential(self.E_dim, 3)
        self.out = nn.Conv2d(self.E_dim, self.l, kernel_size=1)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, E_list, X_list):  # [B, 4d, N, 1] * l, [B, T, N, 1] * l
        E = [E_list[0][:, 2 * self.d:, :, :]]
        for e in E_list:
            E.append(e[:, :2 * self.d, :, :])
        E = torch.cat(E, dim=1).detach()  # [B, 10d, N, 1]
        E = self.gate(E)
        W = self.out(E)  # [B, l, N, 1]
        W = self.softmax(W).permute(0, 3, 2, 1)  # [B, 1, N, l]
        X = torch.cat(X_list, dim=-1) * W  # [B, T, N, l]
        X = torch.sum(X, dim=-1, keepdim=True)  # [B, T, N, 1]
        return W.squeeze(1), X  # [B, N, l], [B, T, N, 1]


class STIP(nn.Module):
    def __init__(self, **args):
        super().__init__()
        self.node_num_list = args['node_num_list']
        self.layer_num = args['layer_num']
        self.embedding_dim = args['embedding_dim']
        self.window = args['window']
        self.horizon = args['horizon']
        self.num_features = args['num_features']
        self.use_transformer = args['use_transformer']
        self.is_gate = args['is_gate']
        self.is_truncate = args['is_truncate']

        self.spatio_embedding_dim = self.embedding_dim
        self.tid_embedding_dim = self.embedding_dim
        self.diw_embedding_dim = self.embedding_dim
        self.time_series_embedding_dim = self.embedding_dim
        self.truncated_time_len = self.window // 2 ** (self.layer_num - 1)

        self.time_of_day_size = 288
        self.day_of_week_size = 7

        if self.layer_num < len(self.node_num_list):
            self.node_num_list = self.node_num_list[:self.layer_num]

        self.clustering_list = nn.ModuleList([
            HierarchicalClustering(self.node_num_list[i], self.node_num_list[i + 1], self.spatio_embedding_dim)
            for i in range(len(self.node_num_list) - 1)])

        self.STIDformer_list = nn.ModuleList([
            STIDformer(node_num=self.node_num_list[0],
                       input_len=self.truncated_time_len if self.is_truncate else self.window // 2 ** i,
                       input_dim=self.num_features,
                       output_len=self.horizon // 2 ** i,
                       node_dim=self.spatio_embedding_dim,
                       embed_dim=self.time_series_embedding_dim,
                       temp_dim_tid=self.tid_embedding_dim,
                       temp_dim_diw=self.diw_embedding_dim,
                       use_transformer=self.use_transformer)
            for i in range(self.layer_num)])

        self.time_conv_downsample = TimeConvDownsample()

        self.ES = None

        if self.is_gate:
            self.fusion = Fusion(self.diw_embedding_dim, self.layer_num)

    def get_ST_downsampling(self, history_data):
        E_S_list_avg = [self.STIDformer_list[i].spatial_embed for i in range(self.layer_num)]
        X_S_list = [history_data]
        X_ST_list = [history_data]
        cluster_ids_list = []

        for i in range(self.layer_num - 1):
            if i < len(self.node_num_list) - 1:
                cluster_ids_i = self.clustering_list[i](E_S_list_avg[i])
                cluster_ids_list.append(cluster_ids_i)
                # E_S_list_avg.append(cluster_mean_embeddings(E_S_list_avg[-1], cluster_ids_i, self.node_num_list[i + 1]))
                X_S_list.append(cluster_mean_traffic_flow(X_ST_list[-1], cluster_ids_i, self.node_num_list[i + 1]))
            else:
                # E_S_list_avg.append(E_S_list_avg[-1])
                X_S_list.append(X_ST_list[-1])
            X_ST_list.append(self.time_conv_downsample(X_S_list[-1]))

        X_truncate_list = [x[:, -self.truncated_time_len:, :, :] for x in X_ST_list] if self.is_truncate else X_ST_list
        return E_S_list_avg, X_S_list, X_ST_list, cluster_ids_list, X_truncate_list

    def get_multilayer_predict(self, X_list, E_S_list, index):
        hids, X_pred = zip(*[self.STIDformer_list[i](X_list[i], E_S_list[i], index) for i in range(self.layer_num)])
        return hids, X_pred

    def get_ST_upsampling(self, cluster_ids_list, hids, X_pred):
        hids_up, X_pred_up = list(hids), list(X_pred)
        for i, x in enumerate(X_pred_up[1:]):
            X_pred_up[i + 1] = x.repeat_interleave(2 ** (i + 1) if i < 2 else self.horizon, dim=1)
        for i, x in enumerate(X_pred_up[1:]):
            cid = i if i < len(self.node_num_list) - 1 else len(self.node_num_list) - 2
            for j in reversed(range(cid + 1)):
                X_pred_up[i + 1] = X_pred_up[i + 1][:, :, cluster_ids_list[j], :]
                hids_up[i + 1] = hids_up[i + 1][:, :, cluster_ids_list[j], :]
        return hids_up, X_pred_up

    def get_fusion(self, hids_up, X_pred_up):
        if self.is_gate:
            W, pred = self.fusion(hids_up, X_pred_up)
        else:
            W = None
            pred = torch.sum(torch.cat(X_pred_up, dim=-1), dim=-1, keepdim=True)
        return W, pred

    def forward(self, history_data, index, future_data: torch.Tensor, batch_seen: int, epoch: int, train: bool):
        index = index + self.window

        E_S_list_avg, X_S_list, X_ST_list, cluster_ids_list, X_truncate_list = self.get_ST_downsampling(history_data)
        hids, X_pred = self.get_multilayer_predict(X_truncate_list, E_S_list_avg, index)
        hids_up, X_pred_up = self.get_ST_upsampling(cluster_ids_list, hids, X_pred)
        W, pred = self.get_fusion(hids_up, X_pred_up)

        return pred, X_pred_up
