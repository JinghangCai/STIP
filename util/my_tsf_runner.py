from typing import Dict, Optional

import torch
from torch import nn

from torch import optim
from basicts.runners.runner_zoo.simple_tsf_runner import SimpleTimeSeriesForecastingRunner
import re
import os
import time
from easytorch.utils import TimePredictor, get_local_rank
from tqdm import tqdm
import json
from easytorch.utils import master_only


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
        self.cluster_epoches = self.cfg.get('CLUSTER_EPOCHES', 1)
        self.test_metrics = cfg.get('METRICS', {}).get('TEST_FUNCS',
                                                       cfg.get('METRICS', {}).get('FUNCS'))
        self.is_stream_computing_metrics = False
        for metric_name, metric_func in self.test_metrics.items():
            if isinstance(metric_func, dict):
                self.is_stream_computing_metrics = True
                break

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

    def on_training_end(self, cfg: Dict, train_epoch: Optional[int] = None):
        super().on_training_end(cfg, train_epoch)
        torch.cuda.empty_cache()

    def on_validating_end(self, train_epoch: Optional[int]):
        super().on_validating_end(train_epoch)
        torch.cuda.empty_cache()

    def on_test_end(self) -> None:
        super().on_test_end()
        torch.cuda.empty_cache()

    def on_epoch_end(self, epoch: int) -> None:
        super().on_epoch_end(epoch)
        torch.cuda.empty_cache()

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

        if self.model.is_node_generalization and train:
            future_data = future_data[:, :, self.model.selected_training_nodes, :]
        model_return = {
            'prediction': pred,
            'multilayer_prediction': X_pred_up,
            "embeddings": self.model.ES,
            'inputs': self.select_target_features(history_data),
            'target': self.select_target_features(future_data),
            'selected_training_nodes': self.model.selected_training_nodes if self.model.is_node_generalization else []
        }

        model_return = self.postprocessing(model_return)

        return model_return

    def postprocessing(self, input_data: Dict) -> Dict:
        input_data = super().postprocessing(input_data)
        if self.scaler is not None and self.scaler.rescale:
            for i, pred_i in enumerate(input_data['multilayer_prediction']):
                input_data['multilayer_prediction'][i] = self.scaler.inverse_transform(pred_i)
        return input_data

    def train(self, cfg: Dict) -> None:
        """Train model.
            The start point of training process.

        Train process:
        [init_training]
        for in train_epoch
            [on_epoch_start]
            for in train iters
                [train_iters]
            [on_epoch_end] ------> Epoch Val: val every n epoch
                                    [on_validating_start]
                                    for in val iters
                                        val iter
                                    [on_validating_end]
        [on_training_end]

        Args:
            cfg (Dict): config
        """

        self.init_training(cfg)

        # train time predictor
        train_time_predictor = TimePredictor(self.start_epoch, self.num_epochs)

        epoch_index = 0
        ES_grad_list = []
        # training loop
        for epoch_index in range(self.start_epoch, self.num_epochs):
            epoch = epoch_index + 1
            ES_grad_iter = []

            # early stopping check
            if self.check_early_stopping():
                break

            self.on_epoch_start(epoch)
            epoch_start_time = time.time()
            # start training
            self.model.train()

            # tqdm process bar
            data_loader = tqdm(self.train_data_loader) if get_local_rank() == 0 \
                else self.train_data_loader

            # data loop
            for iter_index, data in enumerate(data_loader):
                loss = self.train_iters(epoch, iter_index, data)
                if loss is not None:
                    self.backward(loss)
                    ES_grad_iter.append(torch.norm(self.model.ES.grad).item())
            ES_grad_avg = sum(ES_grad_iter) / len(ES_grad_iter)
            ES_grad_list.append(round(ES_grad_avg, 3))
            # if ES_grad_avg < 0.5:
            if epoch_index > self.cluster_epoches // 2:
                self.model.is_distance_constraint = False
            if epoch_index > self.cluster_epoches:
                self.model.is_cluster_update = False
            # update lr_scheduler
            if self.scheduler is not None:
                self.scheduler.step()

            epoch_end_time = time.time()
            # epoch time
            self.update_epoch_meter('train/time', epoch_end_time - epoch_start_time)
            self.on_epoch_end(epoch)

            expected_end_time = train_time_predictor.get_expected_end_time(epoch)

            # estimate training finish time
            if epoch < self.num_epochs:
                self.logger.info('The estimated training finish time is {}'.format(
                    time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(expected_end_time))))

        # log training finish time
        self.logger.info('The training finished at {}'.format(
            time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
        ))

        self.logger.info('ES_grad_list: ' + str(ES_grad_list))

        self.on_training_end(cfg=cfg, train_epoch=epoch_index + 1)

    @torch.no_grad()
    @master_only
    def test(self, train_epoch: Optional[int] = None, save_metrics: bool = False, save_results: bool = False):
        if not self.is_stream_computing_metrics:
            return super().test(train_epoch, save_metrics, save_results)
        metrics_results = {}
        stats = {}
        for i in self.evaluation_horizons:
            h_key = f'horizon_{i + 1}'
            stats[h_key] = {}
            for metric_name, metric_func_dict in self.test_metrics.items():
                stats[h_key][f'{metric_name}_sum'] = 0.0
                stats[h_key][f'{metric_name}_count'] = 0
        stats['overall'] = {}
        for metric_name, metric_func_dict in self.test_metrics.items():
            stats['overall'][f'{metric_name}_sum'] = 0.0
            stats['overall'][f'{metric_name}_count'] = 0
        for data in tqdm(self.test_data_loader):
            forward_return = self.forward(data, epoch=None, iter_num=None, train=False)
            loss = self.metric_forward(self.loss, forward_return)
            self.update_epoch_meter('test/loss', loss.item())
            prediction_batch, target_batch, input_batch = \
                forward_return['prediction'], forward_return['target'], forward_return['inputs']
            for metric_name, metric_func_dict in self.test_metrics.items():
                stats['overall'][f'{metric_name}_sum'], stats['overall'][f'{metric_name}_count'] = \
                    metric_func_dict["update_func"](stats['overall'][f'{metric_name}_sum'],
                                                    stats['overall'][f'{metric_name}_count'],
                                                    prediction_batch, target_batch, null_val=self.null_val)
            for i in self.evaluation_horizons:
                h_key = f'horizon_{i + 1}'
                metrics_results[h_key] = {}
                prediction_batch_i = prediction_batch[:, i, :, :]
                target_batch_i = target_batch[:, i, :, :]
                for metric_name, metric_func_dict in self.test_metrics.items():
                    stats[h_key][f'{metric_name}_sum'], stats[h_key][f'{metric_name}_count'] = \
                        metric_func_dict["update_func"](stats[h_key][f'{metric_name}_sum'],
                                                        stats[h_key][f'{metric_name}_count'],
                                                        prediction_batch_i, target_batch_i, null_val=self.null_val)
        metrics_results['overall'] = {}
        for metric_name, metric_func_dict in self.test_metrics.items():
            metric_item = metric_func_dict["compute_func"](stats['overall'][f'{metric_name}_sum'],
                                                           stats['overall'][f'{metric_name}_count'])
            metrics_results['overall'][metric_name] = metric_item
            self.update_epoch_meter(f'test/{metric_name}', metric_item)
        for i in self.evaluation_horizons:
            h_key = f'horizon_{i + 1}'
            metric_repr = ''
            for metric_name, metric_func_dict in self.test_metrics.items():
                metric_item = metric_func_dict["compute_func"](
                    stats[h_key][f'{metric_name}_sum'], stats[h_key][f'{metric_name}_count'])
                metrics_results[h_key][metric_name] = metric_item
                metric_repr += f', Test {metric_name}: {metric_item:.4f}'
                metrics_results[f'horizon_{i + 1}'][metric_name] = metric_item
            self.logger.info(f'Evaluate best model on test data for horizon {i + 1}{metric_repr}')

        if save_metrics:
            # save metrics_results to self.ckpt_save_dir/test_metrics.json
            with open(os.path.join(self.ckpt_save_dir, 'test_metrics.json'), 'w') as f:
                json.dump(metrics_results, f, indent=4)

    @torch.no_grad()
    def test_generalization_nodes(self, generalization_nodes):
        self.model.eval()
        prediction, target, inputs = [], [], []

        for data in tqdm(self.test_data_loader):
            forward_return = self.forward(data, epoch=None, iter_num=None, train=False)
            prediction.append(forward_return['prediction'])
            target.append(forward_return['target'])
            inputs.append(forward_return['inputs'])

        prediction = torch.cat(prediction, dim=0)
        target = torch.cat(target, dim=0)
        inputs = torch.cat(inputs, dim=0)

        returns_all = {'prediction': prediction, 'target': target, 'inputs': inputs}

        metrics_results = {}
        for i in self.evaluation_horizons:
            pred = returns_all['prediction'][:, i, generalization_nodes, :]
            real = returns_all['target'][:, i, generalization_nodes, :]

            metrics_results[f'horizon_{i + 1}'] = {}
            for metric_name, metric_func in self.metrics.items():
                metric_item = self.metric_forward(metric_func, {'prediction': pred, 'target': real})
                metrics_results[f'horizon_{i + 1}'][metric_name] = metric_item.item()

        metrics_results['overall'] = {}
        for metric_name, metric_func in self.metrics.items():
            metric_item = self.metric_forward(metric_func, {'prediction': prediction[:, :, generalization_nodes, :],
                                                            'target': target[:, :, generalization_nodes, :],
                                                            'inputs': inputs})
            metrics_results['overall'][metric_name] = metric_item.item()

        return metrics_results
