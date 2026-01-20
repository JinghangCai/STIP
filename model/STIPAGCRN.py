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


class AVWGCN(nn.Module):
    def __init__(self, dim_in, dim_out, cheb_k, embed_dim):
        super(AVWGCN, self).__init__()
        self.cheb_k = cheb_k
        self.weights_pool = nn.Parameter(torch.FloatTensor(embed_dim, cheb_k, dim_in, dim_out))
        self.bias_pool = nn.Parameter(torch.FloatTensor(embed_dim, dim_out))

    def forward(self, x, node_embeddings):
        # x shaped[B, N, C], node_embeddings shaped [N, D] -> supports shaped [N, N]
        # output shape [B, N, C]
        node_num = node_embeddings.shape[0]
        supports = F.softmax(F.relu(torch.mm(node_embeddings, node_embeddings.transpose(0, 1))), dim=1)
        support_set = [torch.eye(node_num).to(supports.device), supports]
        # default cheb_k = 3
        for k in range(2, self.cheb_k):
            support_set.append(torch.matmul(2 * supports, support_set[-1]) - support_set[-2])
        supports = torch.stack(support_set, dim=0)
        # N, cheb_k, dim_in, dim_out
        weights = torch.einsum('nd,dkio->nkio', node_embeddings, self.weights_pool)
        bias = torch.matmul(node_embeddings, self.bias_pool)  # N, dim_out
        x_g = torch.einsum("knm,bmc->bknc", supports, x)  # B, cheb_k, N, dim_in
        x_g = x_g.permute(0, 2, 1, 3)  # B, N, cheb_k, dim_in
        x_gconv = torch.einsum('bnki,nkio->bno', x_g, weights) + bias  # b, N, dim_out
        return x_gconv


class AGCRNCell(nn.Module):
    def __init__(self, node_num, dim_in, dim_out, cheb_k, embed_dim):
        super(AGCRNCell, self).__init__()
        self.node_num = node_num
        self.hidden_dim = dim_out
        self.gate = AVWGCN(dim_in + self.hidden_dim, 2 * dim_out, cheb_k, embed_dim)
        self.update = AVWGCN(dim_in + self.hidden_dim, dim_out, cheb_k, embed_dim)

    def forward(self, x, state, node_embeddings):
        # x: B, num_nodes, input_dim
        # state: B, num_nodes, hidden_dim
        state = state.to(x.device)
        input_and_state = torch.cat((x, state), dim=-1)
        z_r = torch.sigmoid(self.gate(input_and_state, node_embeddings))
        z, r = torch.split(z_r, self.hidden_dim, dim=-1)
        candidate = torch.cat((x, z * state), dim=-1)
        hc = torch.tanh(self.update(candidate, node_embeddings))
        h = r * state + (1 - r) * hc
        return h

    def init_hidden_state(self, batch_size):
        return torch.zeros(batch_size, self.node_num, self.hidden_dim)


class AVWDCRNN(nn.Module):
    def __init__(self, node_num, dim_in, dim_out, cheb_k, embed_dim, num_layers=1):
        super(AVWDCRNN, self).__init__()
        assert num_layers >= 1, 'At least one DCRNN layer in the Encoder.'
        self.node_num = node_num
        self.input_dim = dim_in
        self.num_layers = num_layers
        self.dcrnn_cells = nn.ModuleList()
        self.dcrnn_cells.append(AGCRNCell(node_num, dim_in, dim_out, cheb_k, embed_dim))
        for _ in range(1, num_layers):
            self.dcrnn_cells.append(AGCRNCell(node_num, dim_out, dim_out, cheb_k, embed_dim))

    def forward(self, x, init_state, node_embeddings):
        # shape of x: (B, T, N, D)
        # shape of init_state: (num_layers, B, N, hidden_dim)
        assert x.shape[2] == self.node_num and x.shape[3] == self.input_dim
        seq_length = x.shape[1]
        current_inputs = x
        output_hidden = []
        for i in range(self.num_layers):
            state = init_state[i]
            inner_states = []
            for t in range(seq_length):
                state = self.dcrnn_cells[i](current_inputs[:, t, :, :], state, node_embeddings)
                inner_states.append(state)
            output_hidden.append(state)
            current_inputs = torch.stack(inner_states, dim=1)
        # current_inputs: the outputs of last layer: (B, T, N, hidden_dim)
        # output_hidden: the last state for each layer: (num_layers, B, N, hidden_dim)
        # last_state: (B, N, hidden_dim)
        output_hidden = torch.stack(output_hidden, dim=0)
        return current_inputs, output_hidden

    def init_hidden(self, batch_size):
        init_states = []
        for i in range(self.num_layers):
            init_states.append(self.dcrnn_cells[i].init_hidden_state(batch_size))
        # (num_layers, B, N, hidden_dim)
        return torch.stack(init_states, dim=0)


class AGCRN(nn.Module):
    """
    Paper: Adaptive Graph Convolutional Recurrent Network for Trafﬁc Forecasting
    Official Code: https://github.com/LeiBAI/AGCRN
    Link: https://arxiv.org/abs/2007.02842
    Venue: NeurIPS 2020
    Task: Spatial-Temporal Forecasting
    """

    def __init__(self,
                 num_nodes=307,
                 input_dim=1,
                 rnn_units=64,
                 output_dim=1,
                 horizon=12,
                 num_layers=2,
                 embed_dim=32,
                 cheb_k=3,
                 is_share_node_emb=True):
        super(AGCRN, self).__init__()
        self.num_node = num_nodes
        self.input_dim = input_dim
        self.hidden_dim = rnn_units
        self.output_dim = output_dim
        self.horizon = horizon
        self.num_layers = num_layers
        self.is_share_node_emb = is_share_node_emb

        self.node_embeddings = nn.Parameter(torch.randn(self.num_node, embed_dim), requires_grad=True)

        self.encoder = AVWDCRNN(num_nodes, input_dim, rnn_units, cheb_k, embed_dim, num_layers)

        # predictor
        self.end_conv = nn.Conv2d(1, horizon * self.output_dim, kernel_size=(1, self.hidden_dim), bias=True)

        self.init_param()

    def init_param(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
            else:
                nn.init.uniform_(p)

    def forward(self, history_data: torch.Tensor, node_emb, index):
        """Feedforward function of AGCRN.

        Args:
            history_data (torch.Tensor): inputs with shape [B, L, N, C].

        Returns:
            torch.Tensor: outputs with shape [B, L, N, C]
        """
        init_state = self.encoder.init_hidden(history_data.shape[0])
        output, output_hidden = self.encoder(history_data, init_state,
                                             node_emb if self.is_share_node_emb else self.node_embeddings)
        # [B, T, N, hidden], (num_layers, B, N, hidden_dim)
        output = output[:, -1:, :, :]  # B, 1, N, hidden

        # CNN based predictor
        output = self.end_conv((output))  # B, T*C, N, 1
        output = output.squeeze(-1).reshape(-1, self.horizon, self.output_dim, self.num_node)
        output = output.permute(0, 1, 3, 2)  # B, T, N, C
        output_hidden = output_hidden.permute(1, 0, 3, 2).reshape(output.shape[0], -1, self.num_node).unsqueeze(-1)
        # (B, num_layers*hidden_dim, N, 1)
        return output_hidden, output


class Fusion(nn.Module):
    def __init__(self, dim, layer_num):
        super().__init__()
        self.d = dim
        self.l = layer_num
        self.E_dim = self.d * self.l
        self.gate = MLPConv2dSequential(self.E_dim, 3)
        self.out = nn.Conv2d(self.E_dim, self.l, kernel_size=1)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, E_list, X_list):  # [B, 4d, N, 1] * l, [B, T, N, 1] * l
        E = []
        for e in E_list:
            E.append(e)
        E = torch.cat(E, dim=1).detach()  # [B, 10d, N, 1]
        E = self.gate(E)
        W = self.out(E)  # [B, l, N, 1]
        W = self.softmax(W).permute(0, 3, 2, 1)  # [B, 1, N, l]
        X = torch.cat(X_list, dim=-1) * W  # [B, T, N, l]
        X = torch.sum(X, dim=-1, keepdim=True)  # [B, T, N, 1]
        return W.squeeze(1), X  # [B, N, l], [B, T, N, 1]


class STIPAGCRN(nn.Module):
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
        self.is_share_node_emb = args['is_share_node_emb']

        self.spatio_embedding_dim = self.embedding_dim
        self.tid_embedding_dim = self.embedding_dim
        self.diw_embedding_dim = self.embedding_dim
        self.time_series_embedding_dim = self.embedding_dim
        self.truncated_time_len = self.window // 2 ** (self.layer_num - 1)

        self.time_of_day_size = 288
        self.day_of_week_size = 7

        if self.layer_num < len(self.node_num_list):
            self.node_num_list = self.node_num_list[:self.layer_num]

        self.ES = nn.Parameter(torch.empty(self.node_num_list[0], self.spatio_embedding_dim))

        self.clustering_list = nn.ModuleList([
            HierarchicalClustering(self.node_num_list[i], self.node_num_list[i + 1], self.spatio_embedding_dim)
            for i in range(len(self.node_num_list) - 1)])

        rnn_hidden_dim = 64
        rnn_layer_num = 2
        self.STIDformer_list = nn.ModuleList([
            AGCRN(num_nodes=self.node_num_list[i] if i < len(self.node_num_list) - 1 else self.node_num_list[-1],
                  input_dim=1,
                  rnn_units=rnn_hidden_dim,
                  output_dim=1,
                  horizon=self.horizon // 2 ** i,
                  num_layers=rnn_layer_num,
                  embed_dim=self.embedding_dim,
                  cheb_k=3,
                  is_share_node_emb=self.is_share_node_emb)
            for i in range(self.layer_num)])

        self.time_conv_downsample = TimeConvDownsample()

        if self.is_gate:
            self.fusion = Fusion(rnn_hidden_dim * rnn_layer_num, self.layer_num)

        nn.init.xavier_uniform_(self.ES)

    def get_ST_downsampling(self, history_data):
        E_S_list_avg = [self.ES]
        X_S_list = [history_data]
        X_ST_list = [history_data]
        cluster_ids_list = []

        for i in range(self.layer_num - 1):
            if i < len(self.node_num_list) - 1:
                cluster_ids_i = self.clustering_list[i](E_S_list_avg[i])
                cluster_ids_list.append(cluster_ids_i)
                E_S_list_avg.append(cluster_mean_embeddings(E_S_list_avg[-1], cluster_ids_i, self.node_num_list[i + 1]))
                X_S_list.append(cluster_mean_traffic_flow(X_ST_list[-1], cluster_ids_i, self.node_num_list[i + 1]))
            else:
                E_S_list_avg.append(E_S_list_avg[-1])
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
