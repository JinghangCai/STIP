import torch
import torch.nn as nn
import torch.nn.functional as F


def time_decomp(x, num: int):
    B, T, N, C = x.shape
    if num == 1:
        return [x]
    parts = []
    current = x.clone()
    for _ in range(num - 1):
        current_reshaped = current.permute(0, 2, 3, 1).reshape(B, N * C, T)
        pooled = F.avg_pool1d(current_reshaped, kernel_size=2, stride=2, ceil_mode=True)
        upsampled = torch.repeat_interleave(pooled, 2, dim=-1)[:, :, :T]
        trend = upsampled.reshape(B, N, C, T).permute(0, 3, 1, 2)
        parts.append(trend)
        current = current - trend
    parts.append(current)
    return parts


class MultiLayerPerceptron(nn.Module):
    def __init__(self, input_dim, hidden_dim) -> None:
        super().__init__()
        self.fc1 = nn.Conv2d(in_channels=input_dim, out_channels=hidden_dim, kernel_size=(1, 1), bias=True)
        self.fc2 = nn.Conv2d(in_channels=hidden_dim, out_channels=hidden_dim, kernel_size=(1, 1), bias=True)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(p=0.15)

    def forward(self, input_data: torch.Tensor) -> torch.Tensor:
        hidden = self.fc2(self.drop(self.act(self.fc1(input_data))))  # MLP
        hidden = hidden + input_data  # residual
        return hidden


class STID(nn.Module):
    def __init__(self, num_nodes: int, input_len: int):
        super().__init__()
        self.num_nodes = num_nodes
        self.input_len = input_len
        self.input_dim = 3
        self.output_len = 12
        self.num_layer = 3
        self.node_dim = 32
        self.embed_dim = 32
        self.temp_dim_tid = 32
        self.temp_dim_diw = 32
        self.time_of_day_size = 288
        self.day_of_week_size = 7
        self.if_time_in_day = True
        self.if_day_in_week = True
        self.if_spatial = True

        self.node_emb = nn.Parameter(torch.empty(self.num_nodes, 32))
        self.time_in_day_emb = nn.Parameter(torch.empty(self.time_of_day_size, self.temp_dim_tid))
        self.day_in_week_emb = nn.Parameter(torch.empty(self.day_of_week_size, self.temp_dim_diw))

        nn.init.xavier_uniform_(self.node_emb)
        nn.init.xavier_uniform_(self.time_in_day_emb)
        nn.init.xavier_uniform_(self.day_in_week_emb)

        self.time_series_emb_layer = nn.Conv2d(in_channels=self.input_dim * self.input_len,
                                               out_channels=self.embed_dim,
                                               kernel_size=(1, 1),
                                               bias=True)

        self.hidden_dim = self.embed_dim + \
                          self.node_dim * int(self.if_spatial) + \
                          self.temp_dim_tid * int(self.if_time_in_day) + \
                          self.temp_dim_diw * int(self.if_day_in_week)

        self.encoder = nn.Sequential(
            *[MultiLayerPerceptron(self.hidden_dim, self.hidden_dim) for _ in range(self.num_layer)])

        self.regression_layer = nn.Conv2d(in_channels=self.hidden_dim,
                                          out_channels=self.output_len,
                                          kernel_size=(1, 1),
                                          bias=True)

    def forward(self, history_data: torch.Tensor) -> torch.Tensor:
        input_data = history_data[..., range(self.input_dim)]
        t_i_d_data = history_data[..., 1]
        d_i_w_data = history_data[..., 2]
        batch_size, _, num_nodes, _ = input_data.shape
        time_in_day_emb = self.time_in_day_emb[(t_i_d_data[:, -1, :] * self.time_of_day_size).type(torch.LongTensor)]
        day_in_week_emb = self.day_in_week_emb[(d_i_w_data[:, -1, :] * self.day_of_week_size).type(torch.LongTensor)]
        input_data = input_data.transpose(1, 2).contiguous()
        input_data = input_data.view(batch_size, num_nodes, -1).transpose(1, 2).unsqueeze(-1)
        hidden = torch.cat([
            self.time_series_emb_layer(input_data),
            self.node_emb.unsqueeze(0).expand(batch_size, -1, -1).transpose(1, 2).unsqueeze(-1),
            time_in_day_emb.transpose(1, 2).unsqueeze(-1),
            day_in_week_emb.transpose(1, 2).unsqueeze(-1)], dim=1)
        hidden = self.encoder(hidden)
        prediction = self.regression_layer(hidden)
        return prediction


class FOD(nn.Module):
    def __init__(self, **args: dict):
        super().__init__()
        self.node_num: int = args.get('node_num', 1)
        self.layer_num: int = args.get('layer_num', 4)
        self.window: int = args.get('window', 96)

        self.stid = nn.ModuleList([STID(self.node_num, self.window) for _ in range(self.layer_num)])

    def forward(self, history_data: torch.Tensor, future_data: torch.Tensor, batch_seen: int, epoch: int, train: bool,
                **kwargs) -> torch.Tensor:
        parts = time_decomp(history_data, self.layer_num)
        preds = [self.stid[i](parts[i]) for i in range(self.layer_num)]
        return sum(preds)
