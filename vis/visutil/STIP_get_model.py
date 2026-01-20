import os

base_dir = os.path.abspath(os.path.abspath('') + "/../..")
# base_dir = r"C:\Users\19041\king\FPN\BasicTS-master"
PROJECT_DIR = os.path.abspath(base_dir)
print(f"Changing directory to {PROJECT_DIR}")
os.chdir(PROJECT_DIR)

import torch
from easytorch.config import init_cfg
from my.util.my_tsf_runner import MyTimeSeriesForecastingRunner
from my.util.my_tsf_dataset import MyTimeSeriesForecastingDataset
from basicts.scaler.base_scaler import BaseScaler
from my.vis.visutil.STIP_config import *
from datetime import datetime, timedelta
import numpy as np
import matplotlib.pyplot as plt

time_interval = 5
pred_times = 24
train_ratio, val_ratio, test_ratio = 0.6, 0.2, 0.2


class Model:
    def __init__(self, ckpt_path, cfg_path, model_name):
        cfg = init_cfg(cfg_path)
        runner: MyTimeSeriesForecastingRunner = cfg['RUNNER'](cfg)
        runner.load_model(ckpt_path=ckpt_path)
        self.model = runner.model
        self.test_dataset: MyTimeSeriesForecastingDataset = runner.build_test_dataset(cfg)
        self.scaler: BaseScaler = runner.scaler

        self.window = cfg['DATASET']['PARAM']['input_len']
        self.horizon = cfg['DATASET']['PARAM']['output_len']
        self.train_ratio = cfg['DATASET']['PARAM']['train_val_test_ratio'][0]
        self.val_ratio = cfg['DATASET']['PARAM']['train_val_test_ratio'][1]
        self.device = torch.device('cuda')

        self.model_name = model_name

    def get_pred(self, pred_begin_index, sample_node_index):
        y_list = []
        pred_list = []
        multi_pred_list = []
        W_list = []
        self.model.eval()
        with torch.no_grad():
            for i in range(pred_times):
                input_begin_index = pred_begin_index - self.window
                time_index = int(
                    self.test_dataset.end_index * (self.train_ratio + self.val_ratio)) + input_begin_index
                time_index = torch.tensor([time_index], device=self.device)
                x = self.test_dataset.data[input_begin_index:pred_begin_index, :, :]
                y = self.test_dataset.data[pred_begin_index:pred_begin_index + self.horizon, :, :]
                x = torch.from_numpy(x).to(self.device).unsqueeze(0)
                y = torch.from_numpy(y).to(self.device).unsqueeze(0)
                x = self.scaler.transform(x)
                index = time_index + self.model.window
                E_S_list_avg, X_S_list, X_ST_list, cluster_ids_list, X_truncate_list = self.model.get_ST_downsampling(x)
                hids, X_pred = self.model.get_multilayer_predict(X_truncate_list, E_S_list_avg, index)
                hids_up, X_pred_up = self.model.get_ST_upsampling(cluster_ids_list, hids, X_pred)
                W, pred = self.model.get_fusion(hids_up, X_pred_up)
                W_list.append(W[0, sample_node_index, :])

                pred = self.scaler.inverse_transform(pred)
                pred = pred.relu()
                y = y[0, :, sample_node_index, 0].cpu()
                pred = pred[0, :, sample_node_index, 0].cpu()
                y_list.append(y)
                pred_list.append(pred)

                pred_m = torch.cat(X_pred_up, dim=0)
                pred_m = self.scaler.inverse_transform(pred_m)
                pred_m = pred_m.relu()
                pred_m = pred_m[:, :, sample_node_index, 0].cpu()
                multi_pred_list.append(pred_m)

                pred_begin_index = pred_begin_index + self.horizon
            y_list = torch.stack(y_list, dim=0).flatten()
            pred_list = torch.stack(pred_list, dim=0).flatten()
            multi_pred_list = torch.cat(multi_pred_list, dim=1)
            W = torch.stack(W_list, dim=0).detach().cpu()
        return y_list, pred_list, multi_pred_list, W


def get_cluster_index_list(cluster_ids):
    cluster_to_indices = {}
    for idx, cluster_id in enumerate(cluster_ids):
        cluster_id = int(cluster_id)
        if cluster_id not in cluster_to_indices:
            cluster_to_indices[cluster_id] = []
        cluster_to_indices[cluster_id].append(idx)

    for indices in cluster_to_indices.values():
        indices.sort()

    return dict(sorted(cluster_to_indices.items(),
                       key=lambda x: len(x[1]),
                       reverse=True))
