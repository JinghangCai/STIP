from math import sqrt
from typing import Optional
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
    def __init__(self, node_num: int, num_clusters: int, spatio_embedding_dim: int, cluster_use_gpu: bool = False):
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
            clustering = AgglomerativeClustering(n_clusters=self.num_clusters, metric='euclidean', linkage='single')
            clustering.fit(X_cp)
            cluster_ids_cp = clustering.labels_
        except Exception as e:
            print(f"GPU 聚类失败: {e}")
            print("降级到 CPU 版本...")
            return self.forward_cpu(X, device)

        # 直接使用 cupy 到 torch 的转换
        cluster_ids = torch.as_tensor(cluster_ids_cp, device=device, dtype=torch.int)
        return cluster_ids

    def forward(self, X, is_update=True):  # [N, d]
        if not self.training:
            return self.cluster_ids
        if not is_update:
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
    E2 = E2.scatter_reduce(0, cluster_ids_expanded, E, reduce='mean', include_self=False)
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
    X2_flat = X2_flat.scatter_reduce(1, cluster_ids_expanded, X_flat, reduce='mean', include_self=False)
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


class ProgressiveSmoothing(nn.Module):
    def __init__(self, input_len, segments):
        super().__init__()
        self.segments = segments
        self.segment_len = input_len // segments
        self.smoother = TimeConvDownsample(kernel_size=2, stride=1)

    def forward(self, x):
        processed_segments = [x[:, self.segment_len * (self.segments - 1):, :, :]]
        for i in range(self.segments - 2, -1, -1):
            pad = self.segments - i - 1
            x_i = x[:, self.segment_len * i:self.segment_len * (i + 1) + pad, :, :]
            for j in range(pad):
                x_i = self.smoother(x_i)
            processed_segments.insert(0, x_i)
        output = torch.cat(processed_segments, dim=1)
        return output


class TimeSeriesEmbedTLinear(nn.Module):
    def __init__(self, d_i: int, d_o: int):
        super().__init__()
        self.input_len = d_i
        self.embed_dim = d_o
        self.t_linear = nn.Linear(d_i, d_o)

    def forward(self, x) -> torch.Tensor:  # [B, d_i, N, 1] -> [B, d_o, N, 1]
        x = x.squeeze(-1)  # [B, d_i, N]
        x = x.permute(0, 2, 1)  # [B, N, d_i]
        x = self.t_linear(x)  # [B, N, d_o]
        x = x.permute(0, 2, 1)  # [B, d_o, N]
        x = x.unsqueeze(-1)  # [B, d_o, N, 1]
        return x  # [B, d_o, N, 1]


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
    def __init__(self,
                 embed_dim: int,
                 history_embed_dim: int,
                 attention_embed_dim: int,
                 node_dim: int,
                 temp_dim_tid: int,
                 temp_dim_diw: int,
                 num_layer: int,
                 use_transformer: bool):
        super().__init__()
        self.embed_dim = embed_dim
        self.history_embed_dim = history_embed_dim
        self.attention_embed_dim = attention_embed_dim
        self.node_dim = node_dim
        self.temp_dim_tid = temp_dim_tid
        self.temp_dim_diw = temp_dim_diw
        self.num_layer = num_layer
        self.use_transformer = use_transformer

        self.SFT_dim = self.attention_embed_dim + self.node_dim
        self.TFT_dim = self.embed_dim + self.history_embed_dim + self.node_dim + self.temp_dim_tid + self.temp_dim_diw

        self.st_mlp = MLPConv2dSequential(self.TFT_dim, self.num_layer)
        if self.use_transformer:
            self.s_transformer = STransformer(
                t_in=self.SFT_dim, c_in=1, c_hid=64, n_heads=4, dropout=0.1, trm_layer=1)

    def forward(self, SFT, TFT):
        """
        SFT: [B, SFT_dim, N, 1]
        TFT: [B, TFT_dim, N, 1]
        """
        SFT_out = None
        TFT_out = self.st_mlp(TFT)
        if self.use_transformer:
            SFT_out = self.s_transformer(SFT)
        return SFT_out, TFT_out


class STIDformer(nn.Module):
    def __init__(self,
                 input_len: int,  # 12, 输入时间步数，T
                 attention_input_len: int,  # 用于 Transformer 的输入的历史时间步
                 input_dim: int,  # 1, 输入时间序列维度
                 output_len: int,  # 12, 6, 3, 1, 输出时间步数
                 node_dim: int,  # 结点嵌入维度
                 embed_dim: int,  # 时间序列嵌入维度，d
                 history_embed_dim: int,  # 昨天前天等嵌入维度
                 temp_dim_tid: int,  # 时间嵌入维度，一天中的位置
                 temp_dim_diw: int,  # 时间嵌入维度，一周中的位置
                 use_transformer: bool,
                 time_of_day_size: int = 288,  # 一天的时间步数
                 day_of_week_size: int = 7,  # 一周的时间步数
                 num_layer: int = 3,  # 隐藏层数
                 depth: int = 2,
                 forward_features: Optional[list[int]] = None,
                 target_features: Optional[list[int]] = None,
                 is_residual: bool = False,
                 is_concat: bool = False,
                 ):
        super().__init__()
        self.input_len = input_len
        self.attention_input_len = attention_input_len
        self.input_dim = input_dim
        self.output_len = output_len
        self.num_layer = num_layer
        self.node_dim = node_dim
        self.attention_embed_dim = embed_dim
        self.history_embed_dim = history_embed_dim
        self.embed_dim = embed_dim
        self.temp_dim_tid = temp_dim_tid
        self.temp_dim_diw = temp_dim_diw
        self.use_transformer = use_transformer
        self.time_of_day_size = time_of_day_size
        self.day_of_week_size = day_of_week_size
        self.depth = depth
        self.forward_features = forward_features if forward_features is not None else [0]
        self.target_features = target_features if target_features is not None else [0]
        self.is_residual = is_residual
        self.is_concat = is_concat

        self.is_history_embed = self.history_embed_dim > 0
        self.SFT_dim = self.attention_embed_dim + self.node_dim
        self.TFT_dim = self.history_embed_dim + self.embed_dim + self.node_dim + self.temp_dim_tid + self.temp_dim_diw
        self.STFT_dim = (self.SFT_dim + self.TFT_dim) if self.use_transformer else self.TFT_dim

        self.time_in_day_emb = nn.Parameter(torch.empty(self.time_of_day_size, self.temp_dim_tid))  # [288, d]
        self.day_in_week_emb = nn.Parameter(torch.empty(self.day_of_week_size, self.temp_dim_diw))  # [7, d]

        nn.init.xavier_uniform_(self.time_in_day_emb)
        nn.init.xavier_uniform_(self.day_in_week_emb)
        self.time_series_emb_layer = TimeSeriesEmbedTLinear(self.input_len * len(self.forward_features), self.embed_dim)
        self.time_series_emb_for_attention_layer = \
            TimeSeriesEmbedTLinear(self.attention_input_len * len(self.forward_features), self.attention_embed_dim)
        if self.is_history_embed:
            self.history_emb_layer = TimeSeriesEmbedTLinear(self.output_len, self.history_embed_dim)

        self.encoder = nn.ModuleList([MLPSTransformer(embed_dim=self.embed_dim,
                                                      history_embed_dim=self.history_embed_dim,
                                                      attention_embed_dim=self.attention_embed_dim,
                                                      node_dim=self.node_dim,
                                                      temp_dim_tid=self.temp_dim_tid,
                                                      temp_dim_diw=self.temp_dim_diw,
                                                      num_layer=self.num_layer,
                                                      use_transformer=self.use_transformer) for _ in range(depth)])

        self.regression_layer = nn.Conv2d(
            in_channels=self.STFT_dim, out_channels=self.output_len * len(self.target_features), kernel_size=(1, 1),
            bias=True)

    def embed_flow(self, input_data, yesterday, before_yesterday, history_day_num):
        """
        input_data: [B, 36, N, C]
                    最近36个时间步
        yesterday: [B, 12/6/3/1, N, C]
                    昨天的预测值
        before_yesterday: [B, 7*24, N, C], 7*24, 7*12, 7*6, 7*3
                    昨天、前天、等一周之内的12/6/3/1步历史12/6/3/1步预测
        history_day_num: [B]
                    一周内有效天数
        return: input_embed: [B, d, N, 1]
                history_embed: [B, d, N, 1]
        """
        batch_size, _, node_num, input_dim = input_data.shape
        if self.is_history_embed:
            max_days = 7
            kv = before_yesterday.unsqueeze(1).reshape(batch_size, max_days, -1, node_num, input_dim)
            query = input_data[:, -self.output_len:, :, :1]  # [B, 12/6/3/1, N, 1]
            key = kv[:, :, :self.output_len, :, :1]  # [B, 7, 12/6/3/1, N, 1]
            value = kv[:, :, -self.output_len:, :, :1]  # [B, 7, 12/6/3/1, N, 1]
            # 用 yesterday 填补缺失的 value
            zero_mask = history_day_num == 0
            if zero_mask.any():
                value_zero_mask = value[zero_mask].clone()
                value_zero_mask[:, 0, :, :, :] = yesterday[..., :1][zero_mask]
                value[zero_mask] = value_zero_mask
                history_day_num = history_day_num.clone()
                history_day_num[zero_mask] = 1
            query = self.history_emb_layer(query)  # [B, d, N, 1]
            key = self.history_emb_layer(key.reshape(-1, self.output_len, node_num, 1)).reshape(
                batch_size, max_days, -1, node_num, 1)  # [B, 7, d, N, 1]
            value = self.history_emb_layer(value.reshape(-1, self.output_len, node_num, 1)).reshape(
                batch_size, max_days, -1, node_num, 1)  # [B, 7, d, N, 1]
            query_adj = query.permute(0, 2, 1, 3).contiguous().squeeze(-1)  # [B, N, d]
            key_adj = key.permute(0, 3, 1, 2, 4).contiguous().squeeze(-1)  # [B, N, 7, d]
            value_adj = value.permute(0, 3, 1, 2, 4).contiguous().squeeze(-1)  # [B, N, 7, d]
            attention_scores = torch.matmul(query_adj.unsqueeze(2), key_adj.transpose(-1, -2))
            day_indices = torch.arange(max_days, device=attention_scores.device).unsqueeze(0)  # [1, 7]
            history_mask = day_indices < history_day_num.unsqueeze(1)  # [B, 7]
            history_mask = history_mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, 7]
            attention_scores_masked = attention_scores.masked_fill(~history_mask, float('-inf'))  # [B, N, 1, 7]
            topk_values, topk_indices = torch.topk(attention_scores_masked, k=1, dim=-1)  # [B, N, 1, k], [B, N, 1, k]
            sparse_attention = torch.zeros_like(attention_scores_masked)  # [B, N, 1, 7]
            sparse_attention.scatter_(-1, topk_indices, F.softmax(topk_values / (query_adj.size(-1) ** 0.5), dim=-1))
            weighted_value = torch.matmul(sparse_attention, value_adj)  # [B, N, 1, d]
            history_embed = weighted_value.squeeze(2).permute(0, 2, 1).unsqueeze(-1)  # [B, d, N, 1]
        else:
            history_embed = None
        input_embed = self.time_series_emb_layer(
            input_data.transpose(1, 2).contiguous().view(batch_size, node_num, -1).transpose(1, 2).unsqueeze(-1))
        input_embed_for_attention = self.time_series_emb_for_attention_layer(
            input_data[:, -self.attention_input_len:, :, :].transpose(1, 2).contiguous(). \
                view(batch_size, node_num, -1).transpose(1, 2).unsqueeze(-1)) if self.use_transformer else None
        return input_embed, history_embed, input_embed_for_attention

    def forward(self, input_data, yesterday, before_yesterday, history_day_num, node_emb, index):
        batch_size, _, num_nodes, _ = input_data.shape
        if self.is_concat:
            input_data = torch.concat([input_data, yesterday], dim=1)
        input_embed, history_embed, input_embed_for_attention = \
            self.embed_flow(input_data, yesterday, before_yesterday, history_day_num)
        node_emb = node_emb.unsqueeze(0).expand(batch_size, -1, -1).transpose(1, 2).unsqueeze(-1)  # [B, d, N, 1]
        time_in_day_index = index % self.time_of_day_size  # [B]
        time_in_day_emb = self.time_in_day_emb[time_in_day_index]  # [B, d]
        time_in_day_emb = time_in_day_emb[:, :, None, None].repeat(1, 1, num_nodes, 1)  # [B, d, N, 1]
        day_in_week_index = (index // self.time_of_day_size) % self.day_of_week_size  # [B]
        day_in_week_emb = self.day_in_week_emb[day_in_week_index]  # [B, d]
        day_in_week_emb = day_in_week_emb[:, :, None, None].repeat(1, 1, num_nodes, 1)  # [B, d, N, 1]
        SFT = torch.concat([input_embed_for_attention, node_emb], dim=1) if self.use_transformer else None
        if self.is_history_embed:
            TFT = torch.concat([history_embed, input_embed, node_emb, time_in_day_emb, day_in_week_emb], dim=1)
        else:
            TFT = torch.concat([input_embed, node_emb, time_in_day_emb, day_in_week_emb], dim=1)
        for d in range(self.depth):
            SFT_out, TFT_out = self.encoder[d](SFT, TFT)
            if self.is_residual:
                if self.use_transformer:
                    SFT = SFT + SFT_out
                TFT = TFT + TFT_out
            else:
                if self.use_transformer:
                    SFT = SFT_out
                TFT = TFT_out
        if self.is_history_embed:
            hidden = torch.concat([input_embed, history_embed, node_emb, time_in_day_emb, day_in_week_emb], dim=1)
        else:
            hidden = torch.concat([input_embed, node_emb, time_in_day_emb, day_in_week_emb], dim=1)
        STFT = torch.concat([SFT, TFT], dim=1) if self.use_transformer else TFT
        prediction = self.regression_layer(STFT)
        C = len(self.target_features)
        B, T_times_C, N, _ = prediction.shape
        T = T_times_C // C
        prediction = prediction.squeeze(-1).reshape(B, T, C, N).permute(0, 1, 3, 2)

        return hidden, prediction


class PhysicsFeatureInjector(nn.Module):
    def __init__(self, num_features: int, hidden_dim: int = 32):
        super().__init__()
        # 输入通道：原始特征数 (通常是3) + 3个物理差分 = 6
        in_channels = num_features + 3

        # 1x1 卷积做特征投影（相当于对每个节点、每个时间步独立做 MLP）
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=hidden_dim, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=hidden_dim, out_channels=num_features, kernel_size=1)
        )

    def forward(self, history_data: torch.Tensor, nearest_idx: torch.Tensor):
        """
        Args:
            history_data: [B, T, N, C]
            nearest_idx: [N] 每个节点对应的最近邻节点索引 (从 gso 算出)
        Returns:
            projected_data: [B, T, N, C]
        """
        B, T, N, C = history_data.shape

        # 1. 提取流量 (Q) 和速度 (V)，假设索引 0=Q, 1=V（请根据你的数据调整）
        Q = history_data[:, :, :, 0]  # [B, T, N]
        V = history_data[:, :, :, 2]  # [B, T, N]

        # 2. 时间差分 (∂Q/∂t, ∂V/∂t) —— 开头补 0 保持长度一致
        dQ_dt = torch.diff(Q, dim=1, prepend=Q[:, :1, :])  # [B, T, N]
        dV_dt = torch.diff(V, dim=1, prepend=V[:, :1, :])  # [B, T, N]

        # 3. 空间差分 (∂Q/∂x) —— 直接用最近邻索引取数，省略除以距离 x
        # 根据论文，因为数据会做标准化，省略除以 x 不影响模型学习
        Q_nearest = Q[:, :, nearest_idx]  # [B, T, N] （索引取值）
        dQ_dx = Q - Q_nearest  # [B, T, N]

        # 4. 拼接物理特征
        phys_features = torch.stack([dQ_dt, dV_dt, dQ_dx], dim=-1)  # [B, T, N, 3]

        # 5. 原始特征 + 物理特征 -> 投影回原始维度
        combined = torch.cat([history_data, phys_features], dim=-1)  # [B, T, N, C+3]

        # Conv2d 需要 [B, C, T, N] 格式
        combined = combined.permute(0, 3, 1, 2)  # [B, C+3, T, N]
        projected = self.proj(combined)  # [B, C, T, N]
        projected = projected.permute(0, 2, 3, 1)  # [B, T, N, C]

        return projected


class STIP(nn.Module):
    def __init__(self, **args: dict):
        super().__init__()
        self.node_num_list: list = args.get('node_num_list', [1])
        self.layer_num: int = args.get('layer_num', 4)
        self.depth: int = args.get('depth', 1)
        self.is_residual: bool = args.get('is_residual', True)
        self.embedding_dim: int = args.get('embedding_dim', 32)
        self.window: int = args.get('window', 288)
        self.horizon: int = args.get('horizon', 12)
        self.attention_input_len: int = args.get('attention_input_len', 12)
        self.num_features: int = args.get('num_features', 1)
        self.use_transformer = args.get('use_transformer', [True] * self.layer_num)
        if self.use_transformer is True:
            self.use_transformer = [True] * self.layer_num
        elif self.use_transformer is False:
            self.use_transformer = [False] * self.layer_num
        self.is_gate: bool = args.get('is_gate', True)
        self.is_truncate: bool = args.get('is_truncate', True)
        self.truncated_time_len: int = args.get('truncated_time_len', int(self.window // 2 ** (self.layer_num - 1)))
        self.is_look_back: bool = args.get('is_look_back', True)
        self.is_smooth: bool = args.get('is_smooth', True)
        self.time_of_day_size: int = args.get('time_of_day_size', 288)
        self.day_of_week_size: int = args.get('day_of_week_size', 7)
        self.gso: Optional[torch.Tensor] = args.get('gso', None)
        self.forward_features = args.get('forward_features', [0])
        self.target_features = args.get('target_features', [0])
        self.use_physics = args.get('use_physics', False)
        self.is_distance_constraint = args.get('is_distance_constraint', False) and self.gso is not None
        self.is_spatial_embedding_cluster = args.get('is_spatial_embedding_cluster', True)
        self.is_align_gap = args.get('is_align_gap', False)
        self.is_node_generalization = args.get('is_node_generalization', False)
        if self.is_node_generalization:
            self.selected_generalize_nodes = args.get('selected_generalize_nodes', [])
            self.selected_training_nodes = sorted(
                set(range(self.node_num_list[0])) - set(self.selected_generalize_nodes))
            self.node_num_list = [len(self.selected_training_nodes)]
        if self.use_physics and self.gso is not None:
            # 注意：self.gso 此时已经是经过高斯核计算后的相似度矩阵 [N, N]
            # 值越大表示距离越近（因为 exp(-dist^2)）
            with torch.no_grad():
                # 1. 复制一份，避免修改原始 gso
                gso_temp = self.gso.detach().clone()
                # 2. 将对角线（自连接）设为负无穷，防止节点选到自己
                gso_temp.fill_diagonal_(float('-inf'))
                # 3. 按行取最大值索引，即为每个节点的最近邻
                nearest_idx = torch.argmax(gso_temp, dim=1)  # shape: [N]
                # 4. 注册为 buffer（不参与梯度计算，但会随模型保存和移动）
                self.register_buffer('nearest_idx', nearest_idx)
            self.physics_feature_injector = PhysicsFeatureInjector(len(self.forward_features), self.embedding_dim)
        self.spatio_embedding_dim = self.embedding_dim
        self.tid_embedding_dim = self.embedding_dim
        self.diw_embedding_dim = self.embedding_dim
        self.time_series_embedding_dim = self.embedding_dim
        if self.layer_num < len(self.node_num_list):
            self.node_num_list = self.node_num_list[:self.layer_num]
        ES = torch.empty(self.node_num_list[0], self.spatio_embedding_dim)
        self.ES = nn.Parameter(ES)
        nn.init.xavier_uniform_(self.ES)
        self.is_cluster_update = True
        if self.gso is not None:
            eigenvalues, eigenvectors = torch.linalg.eigh(self.gso)
            gso_embedding = eigenvectors[:, 1:1 + self.spatio_embedding_dim // 3]  # [N, d]
            self.register_buffer('gso_embedding', gso_embedding)
        self.clustering_list = nn.ModuleList([
            HierarchicalClustering(self.node_num_list[i], self.node_num_list[i + 1], self.spatio_embedding_dim)
            for i in range(len(self.node_num_list) - 1)])
        self.STIDformer_list = nn.ModuleList([
            STIDformer(input_len=self.truncated_time_len + (self.horizon // 2 ** i if not self.is_look_back else 0),
                       attention_input_len=self.attention_input_len,
                       input_dim=self.num_features,
                       output_len=self.horizon // 2 ** i,
                       node_dim=self.spatio_embedding_dim,
                       embed_dim=self.time_series_embedding_dim,
                       history_embed_dim=self.horizon // 2 ** i if i < 2 and self.is_look_back else 0,
                       temp_dim_tid=self.tid_embedding_dim,
                       temp_dim_diw=self.diw_embedding_dim,
                       use_transformer=self.use_transformer[i],
                       depth=self.depth,
                       forward_features=self.forward_features,
                       target_features=self.target_features,
                       is_residual=self.is_residual,
                       is_concat=not self.is_look_back)
            for i in range(self.layer_num)])
        self.time_conv_downsample = TimeConvDownsample()
        if self.is_smooth:
            self.smoother = ProgressiveSmoothing(input_len=self.truncated_time_len, segments=3)
        if self.is_gate:
            self.fusion_E_dim = self.tid_embedding_dim + self.diw_embedding_dim + self.spatio_embedding_dim + \
                                sum([o.embed_dim + o.history_embed_dim for o in self.STIDformer_list])
            self.fusion_gate = MLPConv2dSequential(self.fusion_E_dim, 3)
            self.fusion_out = nn.Conv2d(self.fusion_E_dim, self.layer_num, kernel_size=1)
            self.fusion_softmax = nn.Softmax(dim=1)
        if self.is_align_gap:
            self.align_gap_mlp = nn.ModuleList([nn.Sequential(
                MLPConv2dSequential(2 * self.spatio_embedding_dim + self.horizon // 2 ** (i + 1), 3),
                nn.ReLU(),
                nn.Conv2d(in_channels=2 * self.spatio_embedding_dim + self.horizon // 2 ** (i + 1),
                          out_channels=self.horizon // 2 ** (i + 1), kernel_size=(1, 1), bias=True))
                for i in range(self.layer_num - 1)])

    def get_ST_downsampling(self, history_data, history_data_list):
        if self.gso is not None:
            gso_embedding = self.gso_embedding
            if self.is_node_generalization and self.training:
                gso_embedding = gso_embedding[self.selected_training_nodes, :]
        if not self.is_distance_constraint and self.is_spatial_embedding_cluster:
            E_S_list_avg = [self.ES]
        else:
            E_S_list_avg = [torch.cat([self.ES, gso_embedding], dim=-1)]
        X_S_list = [history_data]
        X_ST_list = [history_data]
        history_data_list_down_S = [history_data_list]
        history_data_list_down_ST = [history_data_list]
        cluster_ids_list = []

        for i in range(self.layer_num - 1):
            if i < len(self.node_num_list) - 1:
                cluster_ids_i = self.clustering_list[i](
                    E_S_list_avg[i] if self.is_spatial_embedding_cluster \
                        else E_S_list_avg[i][:, self.spatio_embedding_dim:],
                    is_update=self.is_cluster_update and self.is_spatial_embedding_cluster)
                cluster_ids_list.append(cluster_ids_i)
                E_S_list_avg.append(cluster_mean_embeddings(E_S_list_avg[-1], cluster_ids_i, self.node_num_list[i + 1]))
                X_S_list.append(cluster_mean_traffic_flow(X_ST_list[-1], cluster_ids_i, self.node_num_list[i + 1]))
                history_data_list_down_S.append(cluster_mean_traffic_flow(
                    history_data_list_down_ST[-1], cluster_ids_i, self.node_num_list[i + 1]))
            else:
                E_S_list_avg.append(E_S_list_avg[-1])
                X_S_list.append(X_ST_list[-1])
                history_data_list_down_S.append(history_data_list_down_ST[-1])
            X_ST_list.append(self.time_conv_downsample(X_S_list[-1]))
            history_data_list_down_ST.append(self.time_conv_downsample(history_data_list_down_S[-1]))
        X_truncate_list = [x[:, -self.truncated_time_len:, :, :] for x in X_ST_list] if self.is_truncate else X_ST_list
        X_back_list = [x[:, :self.horizon // 2 ** i, :, :] for i, x in enumerate(X_ST_list)]
        E_S_list_avg_ = [e[:, :self.spatio_embedding_dim] for e in E_S_list_avg]

        return E_S_list_avg_, X_S_list, X_ST_list, cluster_ids_list, X_truncate_list, X_back_list, history_data_list_down_ST

    def get_multilayer_predict(self, X_list, yesterday_list, before_yesterday_list, history_day_num, E_S_list, index):
        hids, X_pred = zip(*[self.STIDformer_list[i](
            X_list[i], yesterday_list[i], before_yesterday_list[i], history_day_num, E_S_list[i], index)
            for i in range(self.layer_num)])
        return hids, X_pred

    def get_S_upsampling(self, cluster_ids_list, hids, X_pred):
        hids_up, X_pred_up = list(hids), list(X_pred)
        for i, x in enumerate(X_pred_up[1:]):
            cid = i if i < len(self.node_num_list) - 1 else len(self.node_num_list) - 2
            for j in reversed(range(cid + 1)):
                X_pred_up[i + 1] = X_pred_up[i + 1][:, :, cluster_ids_list[j], :]
                hids_up[i + 1] = hids_up[i + 1][:, :, cluster_ids_list[j], :]
        return hids_up, X_pred_up

    def get_T_upsampling(self, X_pred):
        X_pred_up = list(X_pred)
        for i, x in enumerate(X_pred_up[1:]):
            X_pred_up[i + 1] = x.repeat_interleave(2 ** (i + 1) if i < 2 else self.horizon, dim=1)
        return X_pred_up

    def align_gap(self, hids_up, X_pred_up):
        node_embeds = []  # 提取所有尺度的空间嵌入 [B, d, N, 1]
        for h in hids_up:
            node_embeds.append(
                h[:, -(self.spatio_embedding_dim + self.tid_embedding_dim + self.diw_embedding_dim):
                     -(self.tid_embedding_dim + self.diw_embedding_dim), :, :])
        ref_embed = node_embeds[0]  # 参考节点嵌入 [B, d, N, 1]
        for i in range(1, len(node_embeds)):
            node_embed = node_embeds[i]  # 当前层节点嵌入 [B, d, N, 1]
            node_flat = node_embed[0].squeeze(-1).permute(1, 0)  # [N, d]
            ref_flat = ref_embed[0].squeeze(-1).permute(1, 0)  # [N, d]
            dis = torch.norm(node_flat - ref_flat, dim=1)  # 计算每个节点与参考节点的距离 [N]
            mask = dis > 1e-3  # [N]
            if not mask.any(): continue  # 如果没有需要对齐的节点，直接跳过
            idx = mask.nonzero(as_tuple=False).squeeze(-1)  # 获取需要对齐的节点索引 [M]
            node_sel = node_embed[:, :, idx, :]  # [B, d, M, 1]
            ref_sel = ref_embed[:, :, idx, :]  # [B, d, M, 1]
            X_sel = X_pred_up[i][:, :, idx, :]  # [B, H, M, 1]
            feat = torch.cat([node_sel, ref_sel, X_sel], dim=1)  # 拼接通道 → [B, 2*d + H, M, 1]
            aligned_out = self.align_gap_mlp[i - 1](feat)  # MLP 计算（此处假设网络由 1x1 卷积组成，对每个空间位置独立） [K, H, 1, 1] → 调整形状
            X_pred_up[i] = X_pred_up[i].clone()  # 写回到 X_pred_up[i] 的对应位置（保留梯度） 避免原始张量共享
            X_pred_up[i][:, :, idx, :] = aligned_out
        return X_pred_up

    def get_ST_upsampling(self, cluster_ids_list, hids, X_pred):
        hids_up, X_pred_up = self.get_S_upsampling(cluster_ids_list, hids, X_pred)
        if len(self.node_num_list) > 1 and self.layer_num > 1 and self.is_align_gap:
            X_pred_up = self.align_gap(hids_up, X_pred_up)
        X_pred_up = self.get_T_upsampling(X_pred_up)
        return hids_up, X_pred_up

    def get_fusion(self, hids_up, X_pred_up):
        if self.is_gate:
            E = [hids_up[0][:, -(self.tid_embedding_dim + self.diw_embedding_dim + self.spatio_embedding_dim):, :, :]]
            for i, e in enumerate(hids_up):
                E.append(e[:, :self.STIDformer_list[i].embed_dim + self.STIDformer_list[i].history_embed_dim, :, :])
            E = torch.cat(E, dim=1).detach()  # [B, 10d, N, 1]
            E = self.fusion_gate(E)
            W = self.fusion_out(E)  # [B, l, N, 1]
            W = self.fusion_softmax(W).permute(0, 3, 2, 1)  # [B, 1, N, l]
            X = torch.cat(X_pred_up, dim=-1)  # [B, T, N, C*l]
            C = len(self.target_features)  # 通道数
            l = X.shape[-1] // C  # 每个通道的特征长度
            B, T, N, Cl = X.shape
            X = X.view(B, T, N, C, l)  # [B, T, N, C, l]
            X = X.permute(0, 3, 1, 2, 4)  # [B, C, T, N, l]
            X = X.reshape(B, C * T, N, l)  # [B, C*T, N, l]
            X = X * W  # [B, C*T, N, l] * [B, 1, N, l] = [B, C*T, N, l]
            X = X.view(B, C, T, N, l).permute(0, 2, 3, 1, 4)  # [B, T, N, C, l]
            X = torch.sum(X, dim=-1, keepdim=False)  # [B, T, N, C]
            W, pred = W.squeeze(1), X  # [B, N, l], [B, T, N, C]
        else:
            W = None
            pred = torch.sum(torch.cat(X_pred_up, dim=-1), dim=-1, keepdim=True)
        return W, pred

    def _get_expanded_ES(self):
        """
        利用高斯核 kNN 加权平均，基于图结构嵌入将已知节点嵌入扩充到全部节点。
        返回: full_ES (nn.Parameter), full_node_num (int)
        """
        full_node_num = self.gso_embedding.shape[0]
        known_idx = torch.tensor(self.selected_training_nodes, device=self.ES.device)
        unknown_idx = torch.tensor(self.selected_generalize_nodes, device=self.ES.device)

        gso_known = self.gso_embedding[known_idx]  # [M, d_gso]
        gso_unknown = self.gso_embedding[unknown_idx]  # [N-M, d_gso]

        # 欧氏距离，取 k 近邻
        dist = torch.cdist(gso_unknown, gso_known, p=2)  # [N-M, M]
        k = min(5, known_idx.size(0))
        topk_dist, topk_indices = torch.topk(dist, k=k, dim=1, largest=False)

        # 高斯核权重，带宽自适应（取距离中位数）
        sigma = torch.median(topk_dist, dim=1, keepdim=True).values.clamp(min=1e-3)
        weights = torch.exp(-0.5 * (topk_dist / sigma) ** 2)
        weights = weights / weights.sum(dim=1, keepdim=True)

        # 加权平均已知节点的嵌入
        known_ES = self.ES[topk_indices]  # [N-M, k, d]
        unknown_emb = (known_ES * weights.unsqueeze(-1)).sum(dim=1)  # [N-M, d]

        # 构造完整嵌入
        full_ES = torch.empty(full_node_num, self.spatio_embedding_dim, device=self.ES.device, dtype=self.ES.dtype)
        full_ES[known_idx] = self.ES
        full_ES[unknown_idx] = unknown_emb

        return nn.Parameter(full_ES, requires_grad=self.ES.requires_grad), full_node_num

    def forward(self, history_data, history_data_list, history_day_num, index,
                future_data: torch.Tensor, batch_seen: int, epoch: int, train: bool):
        if self.use_physics:
            history_data = self.physics_feature_injector(history_data, self.nearest_idx)
        need_restore = False
        if self.is_node_generalization:
            if self.training:
                history_data = history_data[:, :, self.selected_training_nodes, :]
                history_data_list = history_data_list[:, :, self.selected_training_nodes, :]
            else:
                # 推理时用全节点嵌入，临时补全 ES
                orig_ES = self.ES
                orig_node_num0 = self.node_num_list[0]
                expanded_ES, expanded_node_num = self._get_expanded_ES()
                self.ES = expanded_ES
                self.node_num_list[0] = expanded_node_num
                need_restore = True

        index = index + self.window
        E_S_list_avg, X_S_list, X_ST_list, cluster_ids_list, X_truncate_list, X_back_list, history_data_list_down_ST = \
            self.get_ST_downsampling(history_data, history_data_list)
        if self.is_smooth:
            X_truncate_list = [self.smoother(x) if i < 2 else x for i, x in enumerate(X_truncate_list)]
        hids, X_pred = self.get_multilayer_predict(X_truncate_list, X_back_list, history_data_list_down_ST,
                                                   history_day_num, E_S_list_avg, index)
        hids_up, X_pred_up = self.get_ST_upsampling(cluster_ids_list, hids, X_pred)
        W, pred = self.get_fusion(hids_up, X_pred_up)

        # 恢复原始参数
        if need_restore:
            self.ES = orig_ES
            self.node_num_list[0] = orig_node_num0

        return pred, X_pred_up
