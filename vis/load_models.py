import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# base_dir = os.path.abspath(os.path.abspath('') + "/../..")
base_dir = r"C:\Users\19041\home\BasicTS-master"
PROJECT_DIR = os.path.abspath(base_dir)
print(f"Changing directory to {PROJECT_DIR}")
os.chdir(PROJECT_DIR)

import torch
from easytorch.config import init_cfg
from basicts.runners.runner_zoo.simple_tsf_runner import SimpleTimeSeriesForecastingRunner
from basicts.data.simple_tsf_dataset import TimeSeriesForecastingDataset
from basicts.scaler.base_scaler import BaseScaler
from torch.utils.data import Sampler, DataLoader

time_interval = 5
train_ratio, val_ratio, test_ratio = 0.6, 0.2, 0.2


class Model:
    def __init__(self, ckpt_path, cfg_path, model_name):
        self.cfg = init_cfg(cfg_path)
        self.runner: SimpleTimeSeriesForecastingRunner = self.cfg['RUNNER'](self.cfg)
        self.runner.load_model(ckpt_path=ckpt_path)
        self.model = self.runner.model
        self.test_dataset: TimeSeriesForecastingDataset = self.runner.build_test_dataset(self.cfg)
        self.scaler: BaseScaler = self.runner.scaler

        self.window = self.cfg['DATASET']['PARAM']['input_len']
        self.horizon = self.cfg['DATASET']['PARAM']['output_len']
        self.train_ratio = self.cfg['DATASET']['PARAM']['train_val_test_ratio'][0]
        self.val_ratio = self.cfg['DATASET']['PARAM']['train_val_test_ratio'][1]
        self.device = torch.device('cuda')

        self.model_name = model_name

    def get_prediction_target(self, begin, total):
        self.model.eval()
        with torch.no_grad():
            forward_return = self.runner.forward(next(iter(
                DataLoader(self.test_dataset, batch_size=total,
                           sampler=[begin + i * self.horizon for i in range(total)]))),
                epoch=None, iter_num=None, train=False)
            prediction = forward_return['prediction']  # [24, 12, 883, 1]
            target = forward_return['target']  # [24, 12, 883, 1]
            prediction = prediction.reshape(-1, prediction.size(2))  # [24*12, 883]
            target = target.reshape(-1, target.size(2))  # [24*12, 883]
            return prediction, target

    def test_generalization_nodes(self):
        self.runner.init_test(self.cfg)
        from my.util.my_tsf_runner import MyTimeSeriesForecastingRunner
        assert isinstance(self.runner, MyTimeSeriesForecastingRunner)
        selected_nodes = self.cfg['MODEL']['PARAM']['selected_generalize_nodes']
        metrics_results = self.runner.test_generalization_nodes(selected_nodes)
        return metrics_results
