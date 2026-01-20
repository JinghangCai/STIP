from scipy.cluster.hierarchy import linkage, fcluster

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init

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


class Align(nn.Module):
    def __init__(self, c_in, c_out):
        super(Align, self).__init__()
        self.c_in = c_in
        self.c_out = c_out
        self.align_conv = nn.Conv2d(
            in_channels=c_in, out_channels=c_out, kernel_size=(1, 1))

    def forward(self, x):
        if self.c_in > self.c_out:
            x = self.align_conv(x)
        elif self.c_in < self.c_out:
            batch_size, _, timestep, n_vertex = x.shape
            x = torch.cat([x, torch.zeros(
                [batch_size, self.c_out - self.c_in, timestep, n_vertex]).to(x)], dim=1)
        else:
            x = x

        return x


class CausalConv1d(nn.Conv1d):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, enable_padding=False, dilation=1, groups=1,
                 bias=True):
        if enable_padding == True:
            self.__padding = (kernel_size - 1) * dilation
        else:
            self.__padding = 0
        super(CausalConv1d, self).__init__(in_channels, out_channels, kernel_size=kernel_size,
                                           stride=stride, padding=self.__padding, dilation=dilation, groups=groups,
                                           bias=bias)

    def forward(self, input):
        result = super(CausalConv1d, self).forward(input)
        if self.__padding != 0:
            return result[:, :, : -self.__padding]

        return result


class CausalConv2d(nn.Conv2d):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, enable_padding=False, dilation=1, groups=1,
                 bias=True):
        kernel_size = nn.modules.utils._pair(kernel_size)
        stride = nn.modules.utils._pair(stride)
        dilation = nn.modules.utils._pair(dilation)
        if enable_padding == True:
            self.__padding = [int((kernel_size[i] - 1) * dilation[i])
                              for i in range(len(kernel_size))]
        else:
            self.__padding = 0
        self.left_padding = nn.modules.utils._pair(self.__padding)
        super(CausalConv2d, self).__init__(in_channels, out_channels, kernel_size,
                                           stride=stride, padding=0, dilation=dilation, groups=groups, bias=bias)

    def forward(self, input):
        if self.__padding != 0:
            input = F.pad(
                input, (self.left_padding[1], 0, self.left_padding[0], 0))
        result = super(CausalConv2d, self).forward(input)

        return result


class TemporalConvLayer(nn.Module):

    # Temporal Convolution Layer (GLU)
    #
    #        |--------------------------------| * Residual Connection *
    #        |                                |
    #        |    |--->--- CasualConv2d ----- + -------|
    # -------|----|                                   ⊙ ------>
    #             |--->--- CasualConv2d --- Sigmoid ---|
    #

    # param x: tensor, [bs, c_in, ts, n_vertex]

    def __init__(self, Kt, c_in, c_out, n_vertex, act_func):
        super(TemporalConvLayer, self).__init__()
        self.Kt = Kt
        self.c_in = c_in
        self.c_out = c_out
        self.n_vertex = n_vertex
        self.align = Align(c_in, c_out)
        if act_func == 'glu' or act_func == 'gtu':
            self.causal_conv = CausalConv2d(
                in_channels=c_in, out_channels=2 * c_out, kernel_size=(Kt, 1), enable_padding=False, dilation=1)
        else:
            self.causal_conv = CausalConv2d(in_channels=c_in, out_channels=c_out, kernel_size=(
                Kt, 1), enable_padding=False, dilation=1)
        self.act_func = act_func
        self.sigmoid = nn.Sigmoid()
        self.tanh = nn.Tanh()
        self.relu = nn.ReLU()
        self.leaky_relu = nn.LeakyReLU()
        self.silu = nn.SiLU()

    def forward(self, x):
        x_in = self.align(x)[:, :, self.Kt - 1:, :]
        x_causal_conv = self.causal_conv(x)

        if self.act_func == 'glu' or self.act_func == 'gtu':
            x_p = x_causal_conv[:, : self.c_out, :, :]
            x_q = x_causal_conv[:, -self.c_out:, :, :]

            if self.act_func == 'glu':
                # GLU was first purposed in
                # *Language Modeling with Gated Convolutional Networks*.
                # URL: https://arxiv.org/abs/1612.08083
                # Input tensor X is split by a certain dimension into tensor X_a and X_b.
                # In the original paper, GLU is defined as Linear(X_a) ⊙ Sigmoid(Linear(X_b)).
                # However, in PyTorch, GLU is defined as X_a ⊙ Sigmoid(X_b).
                # URL: https://pytorch.org/docs/master/nn.functional.html#torch.nn.functional.glu
                # Because in original paper, the representation of GLU and GTU is ambiguous.
                # So, it is arguable which one version is correct.

                # (x_p + x_in) ⊙ Sigmoid(x_q)
                x = torch.mul((x_p + x_in), self.sigmoid(x_q))

            else:
                # Tanh(x_p + x_in) ⊙ Sigmoid(x_q)
                x = torch.mul(self.tanh(x_p + x_in), self.sigmoid(x_q))

        elif self.act_func == 'relu':
            x = self.relu(x_causal_conv + x_in)

        elif self.act_func == 'leaky_relu':
            x = self.leaky_relu(x_causal_conv + x_in)

        elif self.act_func == 'silu':
            x = self.silu(x_causal_conv + x_in)

        else:
            raise NotImplementedError(
                f'ERROR: The activation function {self.act_func} is not implemented.')

        return x


class ChebGraphConv(nn.Module):
    def __init__(self, c_in, c_out, Ks, gso, bias):
        super(ChebGraphConv, self).__init__()
        self.c_in = c_in
        self.c_out = c_out
        self.Ks = Ks
        self.gso = gso
        self.weight = nn.Parameter(torch.FloatTensor(Ks, c_in, c_out))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(c_out))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        # bs, c_in, ts, n_vertex = x.shape
        x = torch.permute(x, (0, 2, 3, 1))

        self.gso = self.gso.to(x.device)

        if self.Ks - 1 < 0:
            raise ValueError(
                f'ERROR: the graph convolution kernel size Ks has to be a positive integer, but received {self.Ks}.')
        elif self.Ks - 1 == 0:
            x_0 = x
            x_list = [x_0]
        elif self.Ks - 1 == 1:
            x_0 = x
            x_1 = torch.einsum('hi,btij->bthj', self.gso, x)
            x_list = [x_0, x_1]
        elif self.Ks - 1 >= 2:
            x_0 = x
            x_1 = torch.einsum('hi,btij->bthj', self.gso, x)
            x_list = [x_0, x_1]
            for k in range(2, self.Ks):
                x_list.append(torch.einsum('hi,btij->bthj', 2 *
                                           self.gso, x_list[k - 1]) - x_list[k - 2])

        x = torch.stack(x_list, dim=2)

        cheb_graph_conv = torch.einsum('btkhi,kij->bthj', x, self.weight)

        if self.bias is not None:
            cheb_graph_conv = torch.add(cheb_graph_conv, self.bias)
        else:
            cheb_graph_conv = cheb_graph_conv

        return cheb_graph_conv


class GraphConv(nn.Module):
    def __init__(self, c_in, c_out, gso, bias):
        super(GraphConv, self).__init__()
        self.c_in = c_in
        self.c_out = c_out
        self.gso = gso
        self.weight = nn.Parameter(torch.FloatTensor(c_in, c_out))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(c_out))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        # bs, c_in, ts, n_vertex = x.shape
        x = torch.permute(x, (0, 2, 3, 1))

        self.gso = self.gso.to(x.device)

        first_mul = torch.einsum('hi,btij->bthj', self.gso, x)
        second_mul = torch.einsum('bthi,ij->bthj', first_mul, self.weight)

        if self.bias is not None:
            graph_conv = torch.add(second_mul, self.bias)
        else:
            graph_conv = second_mul

        return graph_conv


class GraphConvLayer(nn.Module):
    def __init__(self, graph_conv_type, c_in, c_out, Ks, gso, bias):
        super(GraphConvLayer, self).__init__()
        self.graph_conv_type = graph_conv_type
        self.c_in = c_in
        self.c_out = c_out
        self.align = Align(c_in, c_out)
        self.Ks = Ks
        self.gso = gso
        if self.graph_conv_type == 'cheb_graph_conv':
            self.cheb_graph_conv = ChebGraphConv(c_out, c_out, Ks, gso, bias)
        elif self.graph_conv_type == 'graph_conv':
            self.graph_conv = GraphConv(c_out, c_out, gso, bias)

    def forward(self, x):
        x_gc_in = self.align(x)
        if self.graph_conv_type == 'cheb_graph_conv':
            x_gc = self.cheb_graph_conv(x_gc_in)
        elif self.graph_conv_type == 'graph_conv':
            x_gc = self.graph_conv(x_gc_in)
        x_gc = x_gc.permute(0, 3, 1, 2)
        x_gc_out = torch.add(x_gc, x_gc_in)

        return x_gc_out


class STConvBlock(nn.Module):
    # STConv Block contains 'TGTND' structure
    # T: Gated Temporal Convolution Layer (GLU or GTU)
    # G: Graph Convolution Layer (ChebGraphConv or GraphConv)
    # T: Gated Temporal Convolution Layer (GLU or GTU)
    # N: Layer Normolization
    # D: Dropout

    def __init__(self, Kt, Ks, n_vertex, last_block_channel, channels, act_func, graph_conv_type, gso, bias, droprate):
        super(STConvBlock, self).__init__()
        self.tmp_conv1 = TemporalConvLayer(
            Kt, last_block_channel, channels[0], n_vertex, act_func)
        self.graph_conv = GraphConvLayer(
            graph_conv_type, channels[0], channels[1], Ks, gso, bias)
        self.tmp_conv2 = TemporalConvLayer(
            Kt, channels[1], channels[2], n_vertex, act_func)
        self.tc2_ln = nn.LayerNorm([n_vertex, channels[2]])
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=droprate)

    def forward(self, x):
        x = self.tmp_conv1(x)
        x = self.graph_conv(x)
        x = self.relu(x)
        x = self.tmp_conv2(x)
        x = self.tc2_ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        x = self.dropout(x)

        return x


class OutputBlock(nn.Module):
    # Output block contains 'TNFF' structure
    # T: Gated Temporal Convolution Layer (GLU or GTU)
    # N: Layer Normolization
    # F: Fully-Connected Layer
    # F: Fully-Connected Layer

    def __init__(self, Ko, last_block_channel, channels, end_channel, n_vertex, act_func, bias, droprate):
        super(OutputBlock, self).__init__()
        self.tmp_conv1 = TemporalConvLayer(
            Ko, last_block_channel, channels[0], n_vertex, act_func)
        self.fc1 = nn.Linear(
            in_features=channels[0], out_features=channels[1], bias=bias)
        self.fc2 = nn.Linear(
            in_features=channels[1], out_features=end_channel, bias=bias)
        self.tc1_ln = nn.LayerNorm([n_vertex, channels[0]])
        self.relu = nn.ReLU()
        self.leaky_relu = nn.LeakyReLU()
        self.silu = nn.SiLU()
        self.dropout = nn.Dropout(p=droprate)

    def forward(self, x):
        x = self.tmp_conv1(x)
        x = self.tc1_ln(x.permute(0, 2, 3, 1))
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x).permute(0, 3, 1, 2)

        return x


class STGCN(nn.Module):
    """
    Paper: Spatio-Temporal Graph Convolutional Networks: A Deep Learning Framework for Trafﬁc Forecasting
    Official Code: https://github.com/VeritasYin/STGCN_IJCAI-18 (tensorflow)
    Ref Code: https://github.com/hazdzz/STGCN
    Venue: IJCAI 2018
    Task: Spatial-Temporal Forecasting
    Note:
        https://github.com/hazdzz/STGCN/issues/9
    Link: https://arxiv.org/abs/1709.04875
    """

    # STGCNChebGraphConv contains 'TGTND TGTND TNFF' structure
    # ChebGraphConv is the graph convolution from ChebyNet.
    # Using the Chebyshev polynomials of the first kind as a graph filter.

    # T: Gated Temporal Convolution Layer (GLU or GTU)
    # G: Graph Convolution Layer (ChebGraphConv)
    # T: Gated Temporal Convolution Layer (GLU or GTU)
    # N: Layer Normolization
    # D: Dropout

    # T: Gated Temporal Convolution Layer (GLU or GTU)
    # G: Graph Convolution Layer (ChebGraphConv)
    # T: Gated Temporal Convolution Layer (GLU or GTU)
    # N: Layer Normolization
    # D: Dropout

    # T: Gated Temporal Convolution Layer (GLU or GTU)
    # N: Layer Normalization
    # F: Fully-Connected Layer
    # F: Fully-Connected Layer

    def __init__(self, Kt, Ks, blocks, T, n_vertex, act_func, graph_conv_type, gso, bias, droprate):
        super(STGCN, self).__init__()
        modules = []
        for l in range(len(blocks) - 3):
            modules.append(STConvBlock(
                Kt, Ks, n_vertex, blocks[l][-1], blocks[l + 1], act_func, graph_conv_type, gso, bias, droprate))
        self.st_blocks = nn.Sequential(*modules)
        Ko = T - (len(blocks) - 3) * 2 * (Kt - 1)
        self.Ko = Ko
        assert Ko != 0, "Ko = 0."
        self.output = OutputBlock(
            Ko, blocks[-3][-1], blocks[-2], blocks[-1][0], n_vertex, act_func, bias, droprate)

    def forward(self, history_data: torch.Tensor, embed, index):
        """feedforward function of STGCN.

        Args:
            history_data (torch.Tensor): historical data with shape [B, L, N, C]

        Returns:
            torch.Tensor: prediction with shape [B, L, N, C]
        """
        B, L, N, C = history_data.shape
        hids = history_data.permute(0, 1, 3, 2).reshape(B, -1, N).unsqueeze(-1)  # [B, L*C, N, 1]
        x = history_data.permute(0, 3, 1, 2).contiguous()

        x = self.st_blocks(x)
        x = self.output(x)

        x = x.transpose(2, 3)
        return hids, x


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
        X = torch.cat(X_list, dim=-1)  # [B, T, N, l]
        X = X * W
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
        self.gso = args['gso']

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

        self.STIDformer_list = nn.ModuleList([
            STGCN(
                Ks=3,
                Kt=3,
                blocks=[[1], [64, 16, 64], [64, 16, 64], [128, 128], [12 // 2 ** i]],
                T=12,
                n_vertex=self.node_num_list[0],
                act_func="glu",
                graph_conv_type="cheb_graph_conv",
                gso=self.gso,
                bias=True,
                droprate=0.5
            )
            for i in range(self.layer_num)])

        self.time_conv_downsample = TimeConvDownsample()

        if self.is_gate:
            self.fusion = Fusion(self.truncated_time_len, self.layer_num)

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
