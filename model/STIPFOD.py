import torch
import torch.nn as nn
import torch.fft
import torch.nn.functional as F
from math import sqrt


def frequency_decompose(X, L):
    """
    将交通流数据在时间维度进行频域正交分解。

    参数:
        X: 输入张量，形状为 [B, T, N, C]
        L: 分解的分量个数

    返回:
        components: 列表，包含 L 个张量，每个形状为 [B, T, N, C]
                    满足 sum(components) ≈ X (数值误差可忽略)
    """
    B, T, N, C = X.shape
    # 使用实值快速傅里叶变换 (rfft)，只保留正频率和奈奎斯特频率
    # 变换后的形状: [B, N, C, F] 其中 F = T//2 + 1
    X_fft = torch.fft.rfft(X, dim=1, norm='backward')  # 在时间维度 T 上进行变换
    # 重新排列维度便于处理: [B, N, C, F]
    X_fft = X_fft.permute(0, 2, 3, 1)
    F = X_fft.shape[-1]

    # 计算每个节点的能量谱 (幅值平方)
    energy = X_fft.abs().pow(2)  # [B, N, C, F]
    # 累积能量 (沿频率轴)
    cum_energy = torch.cumsum(energy, dim=-1)  # [B, N, C, F]
    total_energy = cum_energy[..., -1:]  # [B, N, C, 1]
    # 累积能量比例 (避免除以0)
    cum_ratio = cum_energy / (total_energy + 1e-8)

    # 确定每个分量的频率分界点 (等能量划分)
    # 对于第 k 个分量 (k=0,...,L-1)，保留能量比例在 [k/L, (k+1)/L) 内的频率
    boundaries = []
    for k in range(L):
        low = k / L
        high = (k + 1) / L
        boundaries.append((low, high))

    # 生成掩码并分解
    components_fft = []
    for low, high in boundaries:
        # 掩码形状 [B, N, C, F]
        mask = (cum_ratio >= low) & (cum_ratio < high)
        # 边缘处理：确保每个频率只属于一个分量 (high边界归属下一分量)
        # 由于浮点误差，对 high 边界取稍微小于 high
        # 对于最后一个分量，确保包含 high==1.0 的频率
        if high == 1.0:
            mask = (cum_ratio >= low) & (cum_ratio <= high)
        # 应用掩码
        comp_fft = X_fft * mask.float()
        components_fft.append(comp_fft)

    # 逆变换回时域
    components = []
    for comp_fft in components_fft:
        # 恢复形状 [B, C, N, F] -> 实际需要 [B, N, C, F] 再 permute 回去
        comp_fft = comp_fft.permute(0, 3, 1, 2)  # [B, F, N, C]
        # 逆变换 (实值)
        comp_time = torch.fft.irfft(comp_fft, n=T, dim=1, norm='backward')
        components.append(comp_time)

    return components


def spatial_orthogonal_decompose(E, L):
    """
    空间正交分解：根据节点嵌入构造邻接矩阵，特征分解后得到 L 个互不相交的掩码矩阵。

    参数:
        E: 节点身份嵌入矩阵，形状 [N, d]
        L: 分解的分量个数（频带个数）

    返回:
        masks: 列表，包含 L 个张量，每个形状 [N, N]，值为 0 或 1，
               不同掩码之间互不相交（即每个节点对只属于一个掩码）
    """
    N, d = E.shape
    # 1. 构造自适应邻接矩阵（对称、归一化）
    # 使用余弦相似度 + softmax 使得每行和为 1（类似图注意力）
    E_norm = F.normalize(E, p=2, dim=1)  # [N, d]
    A = torch.mm(E_norm, E_norm.t())  # [N, N] 相似度矩阵
    # 可选：将对角线置零（避免自环）
    A = A - torch.diag(torch.diag(A))

    # 2. 特征分解（对称矩阵，使用 eigh 得到升序特征值）
    # 由于 A 是实对称，可以用 torch.linalg.eigh
    eigvals, eigvecs = torch.linalg.eigh(A)  # eigvals: [N] 升序, eigvecs: [N, N]

    # 特征值升序：小特征值对应高频（变化剧烈），大特征值对应低频（全局平滑）
    # 按特征值等个数划分为 L 组（最后一组可能多几个）
    group_size = N // L
    remainder = N % L
    indices = list(range(N))
    groups = []
    start = 0
    for g in range(L):
        end = start + group_size + (1 if g < remainder else 0)
        groups.append(indices[start:end])
        start = end

    # 3. 为每个频带计算节点对归属能量（基于特征向量外积）
    # energy_g[i, j] = sum_{k in group_g} eigvecs[i, k] * eigvecs[j, k]
    # 即 V_g @ V_g^T，其中 V_g = eigvecs[:, group_g]
    energies = []  # 存储 L 个 [N, N] 能量矩阵
    for g_idx in groups:
        V_g = eigvecs[:, g_idx]  # [N, len_g]
        energy = torch.mm(V_g, V_g.t())  # [N, N]
        energies.append(energy)

    # 将 L 个能量矩阵堆叠为 [N, N, L]
    energy_stack = torch.stack(energies, dim=-1)  # [N, N, L]

    # 4. 确定每个节点对归属的频带（取能量最大的频带）
    ownership = torch.argmax(energy_stack, dim=-1)  # [N, N]

    # 5. 生成互不相交的二值掩码
    masks = []
    for g in range(L):
        mask_g = (ownership == g).float()
        # 可选：强制掩码对称（由于 ownership 对称，mask_g 自然对称）
        masks.append(mask_g)

    return masks


class TimeSeriesEmbedTLinear(nn.Module):
    def __init__(self, input_len: int = 36, embed_dim: int = 32):
        super().__init__()
        self.input_len = input_len
        self.embed_dim = embed_dim
        self.t_linear = nn.Linear(input_len, embed_dim)

    def forward(self, x) -> torch.Tensor:  # [B, T, N, C] -> [B, d, N, 1]
        x = x.squeeze(-1)  # [B, T, N]
        x = x.permute(0, 2, 1)  # [B, N, T]
        x = self.t_linear(x)  # [B, N, d]
        x = x.permute(0, 2, 1)  # [B, d, N]
        x = x.unsqueeze(-1)  # [B, d, N, 1]
        return x  # [B, d, N, 1]


def full_attention(queries, keys, values, mask, dropout_p):
    B, L, H, E = queries.shape
    _, S, _, D = values.shape
    scale = 1. / sqrt(E)
    scores = torch.einsum("blhe,bshe->bhls", queries, keys)
    scores = scale * scores

    if mask is not None:
        # mask 中值为 0 的位置表示需要屏蔽，将其注意力分数设为极小值
        # mask 的形状应能与 scores 广播，通常为 (B, H, L, S) 或 (B, 1, L, S)
        scores = scores.masked_fill(mask == 0, -1e9)

    A = torch.dropout(torch.softmax(scores, dim=-1), dropout_p, dropout_p > 0)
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

    def forward(self, queries, keys, values, mask):
        # queries, keys, values: [B, N, c_in]
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads
        queries = self.query_projection(queries).view(B, L, H, -1)  # [B, N, H, c_hid//H]
        keys = self.key_projection(keys).view(B, S, H, -1)  # [B, N, H, c_hid//H]
        values = self.value_projection(values).view(B, S, H, -1)  # [B, N, H, c_hid//H]
        out = full_attention(queries, keys, values, mask, dropout_p=self.dropout_rate if self.training else 0)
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

    def forward(self, x, mask):  # [B, N, C]
        y = self.attention(x, x, x, mask)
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
        self.spatio_transformers = nn.ModuleList([TrmBlock(t_in * c_in, c_hid, n_heads, dropout)
                                                   for _ in range(trm_layer)])

    def forward(self, x, mask):  # [B, T, N, C]
        B, T, N, C = x.shape
        x = x.permute(0, 2, 1, 3)  # [B, N, T, C]
        x = x.reshape((B, N, -1))  # [B, N, T*C]
        for transformer in self.spatio_transformers:
            x = transformer(x, mask)  # [B, N, T*C]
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
                 attention_embed_dim: int,
                 node_dim: int,
                 temp_dim_tid: int,
                 temp_dim_diw: int,
                 num_layer: int,
                 use_transformer: bool):
        super().__init__()
        self.embed_dim = embed_dim
        self.attention_embed_dim = attention_embed_dim
        self.node_dim = node_dim
        self.temp_dim_tid = temp_dim_tid
        self.temp_dim_diw = temp_dim_diw
        self.num_layer = num_layer
        self.use_transformer = use_transformer

        self.SFT_dim = self.attention_embed_dim + self.node_dim
        self.TFT_dim = self.embed_dim + self.node_dim + self.temp_dim_tid + self.temp_dim_diw

        self.st_mlp = MLPConv2dSequential(self.TFT_dim, self.num_layer)
        if self.use_transformer:
            self.s_transformer = STransformer(
                t_in=self.SFT_dim, c_in=1, c_hid=64, n_heads=4, dropout=0.1, trm_layer=1)

    def forward(self, SFT, TFT, mask):
        """
        SFT: [B, SFT_dim, N, 1]
        TFT: [B, TFT_dim, N, 1]
        """
        SFT_out = None
        TFT_out = self.st_mlp(TFT)
        if self.use_transformer:
            SFT_out = self.s_transformer(SFT, mask)
        return SFT_out, TFT_out


class STIDformer(nn.Module):
    def __init__(self,
                 input_len: int,  # 12, 输入时间步数，T
                 input_dim: int,  # 1, 输入时间序列维度
                 output_len: int,  # 12, 6, 3, 1, 输出时间步数
                 node_dim: int,  # 结点嵌入维度
                 embed_dim: int,  # 时间序列嵌入维度，d
                 temp_dim_tid: int,  # 时间嵌入维度，一天中的位置
                 temp_dim_diw: int,  # 时间嵌入维度，一周中的位置
                 use_transformer: bool,
                 time_of_day_size: int = 288,  # 一天的时间步数
                 day_of_week_size: int = 7,  # 一周的时间步数
                 num_layer: int = 3,  # 隐藏层数
                 depth: int = 2,
                 is_residual: bool = False,
                 is_concat: bool = False,
                 ):
        super().__init__()
        self.input_len = input_len
        self.input_dim = input_dim
        self.output_len = output_len
        self.num_layer = num_layer
        self.node_dim = node_dim
        self.attention_embed_dim = embed_dim
        self.embed_dim = embed_dim
        self.temp_dim_tid = temp_dim_tid
        self.temp_dim_diw = temp_dim_diw
        self.use_transformer = use_transformer
        self.time_of_day_size = time_of_day_size
        self.day_of_week_size = day_of_week_size
        self.depth = depth
        self.is_residual = is_residual
        self.is_concat = is_concat

        self.SFT_dim = self.attention_embed_dim + self.node_dim
        self.TFT_dim = self.embed_dim + self.node_dim + self.temp_dim_tid + self.temp_dim_diw
        self.STFT_dim = (self.SFT_dim + self.TFT_dim) if self.use_transformer else self.TFT_dim

        self.time_in_day_emb = nn.Parameter(torch.empty(self.time_of_day_size, self.temp_dim_tid))  # [288, d]
        self.day_in_week_emb = nn.Parameter(torch.empty(self.day_of_week_size, self.temp_dim_diw))  # [7, d]

        nn.init.xavier_uniform_(self.time_in_day_emb)
        nn.init.xavier_uniform_(self.day_in_week_emb)

        self.time_series_emb_layer = TimeSeriesEmbedTLinear(input_len=self.input_len, embed_dim=self.embed_dim)
        self.time_series_emb_for_attention_layer = TimeSeriesEmbedTLinear(
            input_len=12, embed_dim=self.attention_embed_dim)

        self.encoder = nn.ModuleList([MLPSTransformer(embed_dim=self.embed_dim,
                                                      attention_embed_dim=self.attention_embed_dim,
                                                      node_dim=self.node_dim,
                                                      temp_dim_tid=self.temp_dim_tid,
                                                      temp_dim_diw=self.temp_dim_diw,
                                                      num_layer=self.num_layer,
                                                      use_transformer=self.use_transformer) for _ in range(depth)])

        self.regression_layer = nn.Conv2d(
            in_channels=self.STFT_dim, out_channels=self.output_len, kernel_size=(1, 1), bias=True)

    def embed_flow(self, input_data):
        batch_size, _, node_num, input_dim = input_data.shape
        input_embed = self.time_series_emb_layer(
            input_data.transpose(1, 2).contiguous().view(batch_size, node_num, -1).transpose(1, 2).unsqueeze(-1))
        input_embed_for_attention = self.time_series_emb_for_attention_layer(
            input_data[:, -12:, :, :].transpose(1, 2).contiguous(). \
                view(batch_size, node_num, -1).transpose(1, 2).unsqueeze(-1)) if self.use_transformer else None
        return input_embed, input_embed_for_attention

    def forward(self, input_data, mask, node_emb, index):
        batch_size, _, num_nodes, _ = input_data.shape
        input_embed, input_embed_for_attention = self.embed_flow(input_data)
        node_emb = node_emb.unsqueeze(0).expand(batch_size, -1, -1).transpose(1, 2).unsqueeze(-1)  # [B, d, N, 1]
        time_in_day_index = index % self.time_of_day_size  # [B]
        time_in_day_emb = self.time_in_day_emb[time_in_day_index]  # [B, d]
        time_in_day_emb = time_in_day_emb[:, :, None, None].repeat(1, 1, num_nodes, 1)  # [B, d, N, 1]
        day_in_week_index = (index // self.time_of_day_size) % self.day_of_week_size  # [B]
        day_in_week_emb = self.day_in_week_emb[day_in_week_index]  # [B, d]
        day_in_week_emb = day_in_week_emb[:, :, None, None].repeat(1, 1, num_nodes, 1)  # [B, d, N, 1]
        SFT = torch.concat([input_embed_for_attention, node_emb], dim=1) if self.use_transformer else None
        TFT = torch.concat([input_embed, node_emb, time_in_day_emb, day_in_week_emb], dim=1)
        for d in range(self.depth):
            SFT_out, TFT_out = self.encoder[d](SFT, TFT, mask)
            if self.is_residual:
                if self.use_transformer:
                    SFT = SFT + SFT_out
                TFT = TFT + TFT_out
            else:
                if self.use_transformer:
                    SFT = SFT_out
                TFT = TFT_out
        STFT = torch.concat([SFT, TFT], dim=1) if self.use_transformer else TFT
        prediction = self.regression_layer(STFT)

        return prediction


class STIPFOD(nn.Module):
    def __init__(self, **args: dict):
        super().__init__()
        self.node_num: int = args.get('node_num', 1)
        self.layer_num: int = args.get('layer_num', 4)
        self.depth: int = args.get('depth', 1)
        self.is_residual: bool = args.get('is_residual', True)
        self.embedding_dim: int = args.get('embedding_dim', 32)
        self.window: int = args.get('window', 288)
        self.horizon: int = args.get('horizon', 12)
        self.num_features: int = args.get('num_features', 1)
        self.use_transformer: bool = args.get('use_transformer', True)
        self.time_of_day_size: int = args.get('time_of_day_size', 288)
        self.day_of_week_size: int = args.get('day_of_week_size', 7)
        self.spatio_embedding_dim = self.embedding_dim
        self.tid_embedding_dim = self.embedding_dim
        self.diw_embedding_dim = self.embedding_dim
        self.time_series_embedding_dim = self.embedding_dim

        self.ES = nn.Parameter(torch.empty(self.node_num, self.spatio_embedding_dim))
        self.STIDformer_list = nn.ModuleList([
            STIDformer(input_len=self.window,
                       input_dim=self.num_features,
                       output_len=self.horizon,
                       node_dim=self.spatio_embedding_dim,
                       embed_dim=self.time_series_embedding_dim,
                       temp_dim_tid=self.tid_embedding_dim,
                       temp_dim_diw=self.diw_embedding_dim,
                       use_transformer=self.use_transformer,
                       depth=self.depth,
                       is_residual=self.is_residual,
                       is_concat=False)
            for i in range(self.layer_num)])

        nn.init.xavier_uniform_(self.ES)

    def forward(self, history_data, history_data_list, history_day_num, index,
                future_data: torch.Tensor, batch_seen: int, epoch: int, train: bool):
        index = index + self.window
        X_decomp = frequency_decompose(history_data, self.layer_num)
        masks = spatial_orthogonal_decompose(self.ES, self.layer_num)
        preds = [self.STIDformer_list[i](X_decomp[i], masks[i], self.ES, index) for i in range(self.layer_num)]

        return sum(preds), []
