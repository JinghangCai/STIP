from typing import Dict

import torch
from torch import nn

from torch import optim
from basicts.runners.runner_zoo.simple_tsf_runner import SimpleTimeSeriesForecastingRunner
import re
import os


def convert_dot_number_to_bracket(s):
    """
    将字符串中的 '.数字.' 替换为 '[数字].'
    例如: "fpnstid.fpn.models.0.encoder.s_transformer"
          -> "fpnstid.fpn.models[0].encoder.s_transformer"
    """
    return re.sub(r'\.(\d+)\.', r'[\1].', s)


class MyTimeSeriesForecastingRunner(SimpleTimeSeriesForecastingRunner):
    def __init__(self, cfg: Dict):
        super().__init__(cfg)
        self.cfg = cfg

    # def save_embed(self, epoch):
    #     ckpt_dict = {
    #         'epoch': epoch,
    #         'node_emb': [],
    #         'centers': [],
    #         'cluster_ids': [],
    #         'anchors': []
    #     }
    #     for layer_num in range(len(self.cfg['MODEL']['PARAM']['node_num_list'])):
    #         node_emb = self.model.fpnstid.fpn.models[layer_num].node_emb.detach().cpu()
    #
    #         ckpt_dict['node_emb'].append(node_emb)
    #
    #     for layer_num in range(len(self.cfg['MODEL']['PARAM']['node_num_list']) - 1):
    #         centers = self.model.fpnstid.fpn.kmeans_list[layer_num].centers.detach().cpu()
    #         cluster_ids = self.model.fpnstid.fpn.kmeans_list[layer_num].cluster_ids.detach().cpu()
    #         anchors = self.model.fpnstid.fpn.kmeans_list[layer_num].anchors.detach().cpu()
    #
    #         ckpt_dict['centers'].append(centers)
    #         ckpt_dict['cluster_ids'].append(cluster_ids)
    #         ckpt_dict['anchors'].append(anchors)
    #
    #     epoch_str = str(epoch).zfill(len(str(self.num_epochs)))
    #     ckpt_name = '{}_embed_{}.pt'.format(self.model_name, epoch_str)
    #     embed_dir = os.path.join(self.ckpt_save_dir, 'embed')
    #     ckpt_path = os.path.join(embed_dir, ckpt_name)
    #
    #     os.makedirs(embed_dir, exist_ok=True)
    #     torch.save(ckpt_dict, ckpt_path)

    def on_epoch_end(self, epoch: int) -> None:
        super().on_epoch_end(epoch)
        # if isinstance(self.model, STFPformer):
        #     self.save_embed(epoch)

    def build_optim(self, optim_cfg: Dict, model: nn.Module) -> optim.Optimizer:
        if isinstance(optim_cfg['TYPE'], type):
            optim_type = optim_cfg['TYPE']
        else:
            optim_type = getattr(optim, optim_cfg['TYPE'])
        optim_param = optim_cfg['PARAM'].copy()

        if hasattr(optim_cfg, "SPECIFIC"):
            base_lr = optim_cfg['PARAM']['lr']
            base_weight_decay = optim_cfg['PARAM']['weight_decay']
            specific_lr = optim_cfg['SPECIFIC']['lr']
            specific_weight_decay = optim_cfg['SPECIFIC']['weight_decay']
            specific_params_startswith = optim_cfg['SPECIFIC']['params']
            if type(specific_params_startswith) is list:
                specific_params = []
                for s in specific_params_startswith:
                    specific_params += list(eval(f'model.{convert_dot_number_to_bracket(s)}').parameters())
                other_params = [p for name, p in model.named_parameters()
                                if not any([name.startswith(s) for s in specific_params_startswith])]
            else:
                specific_params = list(eval(f'model.{specific_params_startswith}').parameters())
                other_params = [p for name, p in model.named_parameters()
                                if not name.startswith(specific_params_startswith)]
            params_group = [{"params": other_params, "lr": base_lr, "weight_decay": base_weight_decay},
                            {"params": specific_params, "lr": specific_lr, "weight_decay": specific_weight_decay}]
            optimizer = optim_type(params_group, **optim_param)
        else:
            optimizer = optim_type(model.parameters(), **optim_param)
        return optimizer

    def preprocessing(self, input_data: Dict) -> Dict:
        super().preprocessing(input_data)
        if self.scaler is not None:
            input_data['history_data_list'] = self.scaler.transform(input_data['history_data_list'])
        return input_data

    def forward(self, data: Dict, epoch: int = None, iter_num: int = None, train: bool = True, **kwargs) -> Dict:
        data = self.preprocessing(data)

        # Preprocess input data
        future_data, history_data = data['target'], data['inputs']
        index = data['index']
        history_data_list = data['history_data_list']
        history_day_num = data['history_day_num']
        history_data = self.to_running_device(history_data)  # Shape: [B, L, N, C]
        future_data = self.to_running_device(future_data)  # Shape: [B, L, N, C]
        history_data_list = self.to_running_device(history_data_list)
        history_day_num = self.to_running_device(history_day_num)
        batch_size, length, num_nodes, _ = future_data.shape

        # Select input features
        history_data = self.select_input_features(history_data)
        future_data_4_dec = self.select_input_features(future_data)
        history_data_list = self.select_input_features(history_data_list)

        if not train:
            # For non-training phases, use only temporal features
            future_data_4_dec[..., 0] = torch.empty_like(future_data_4_dec[..., 0])

        # Forward pass through the model
        pred, X_pred_up = self.model(history_data=history_data,
                                     history_data_list=history_data_list,
                                     history_day_num=history_day_num,
                                     index=index,
                                     future_data=future_data_4_dec,
                                     batch_seen=iter_num,
                                     epoch=epoch,
                                     train=train)

        model_return = {
            'prediction': pred,
            'multilayer_prediction': X_pred_up,
            "embeddings": self.model.ES,
            'inputs': self.select_target_features(history_data),
            'target': self.select_target_features(future_data),
        }

        model_return = self.postprocessing(model_return)

        return model_return

    def postprocessing(self, input_data: Dict) -> Dict:
        input_data = super().postprocessing(input_data)
        if self.scaler is not None and self.scaler.rescale:
            for i, pred_i in enumerate(input_data['multilayer_prediction']):
                input_data['multilayer_prediction'][i] = self.scaler.inverse_transform(pred_i)
        return input_data
