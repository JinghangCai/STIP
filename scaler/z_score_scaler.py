import json
import numpy as np
import torch
from basicts.scaler.base_scaler import BaseScaler


class ZScoreScalerMultiChannels(BaseScaler):
    def __init__(self,
                 dataset_name: str,
                 train_ratio: float,
                 norm_each_channel: bool,
                 rescale: bool,
                 forward_features = None,
                 target_features = None):
        super().__init__(dataset_name, train_ratio, norm_each_channel, rescale)
        self.forward_features = forward_features if forward_features is not None else [0]
        self.target_features = target_features if target_features is not None else [0]
        self.norm_each_channel = norm_each_channel

        desc_path = f'datasets/{dataset_name}/desc.json'
        with open(desc_path, 'r') as f:
            desc = json.load(f)
        shape = tuple(desc['shape'])   # (L, N, C_total)
        data_path = f'datasets/{dataset_name}/data.dat'
        data = np.memmap(data_path, dtype='float32', mode='r', shape=shape)

        train_size = int(len(data) * train_ratio)
        train_data = data[:train_size, :, self.forward_features].copy()

        if norm_each_channel:
            self.mean = np.mean(train_data, axis=0, keepdims=True)
            self.std = np.std(train_data, axis=0, keepdims=True)
            self.std[self.std == 0] = 1.0
        else:
            self.mean = np.mean(train_data)
            self.std = np.std(train_data)
            if self.std == 0:
                self.std = 1.0

        self.mean = torch.tensor(self.mean, dtype=torch.float32)
        self.std = torch.tensor(self.std, dtype=torch.float32)

    def transform(self, input_data: torch.Tensor) -> torch.Tensor:
        mean = self.mean.to(input_data.device)
        std = self.std.to(input_data.device)

        target_data = input_data[..., self.forward_features]
        normalized = (target_data - mean) / std

        output = input_data.clone()
        output[..., self.forward_features] = normalized
        return output

    def inverse_transform(self, input_data: torch.Tensor) -> torch.Tensor:
        mean = self.mean.to(input_data.device)[..., self.target_features]
        std = self.std.to(input_data.device)[..., self.target_features]

        target_data = input_data[..., self.target_features]
        restored = target_data * std + mean

        output = input_data.clone()
        output[..., self.target_features] = restored
        return output
