import os

import torch
from easydict import EasyDict

# Import dataset class
from my.util.my_tsf_dataset import MyTimeSeriesForecastingDataset
# Import metrics & loss functions
from basicts.metrics import masked_mae, masked_mape, masked_rmse
# Import runner class
from my.util.my_tsf_runner import MyTimeSeriesForecastingRunner

# Import scaler class
# from my.scaler import ZScoreScalerMultiChannels
from basicts.scaler import ZScoreScaler
# Import dataset settings
from basicts.utils import get_regular_settings, load_dataset_desc

# Import model architecture
from my.model.STIP import STIP
from my.util.my_loss_fn import masked_mae_multilayer, get_masked_mae_multilayer_loss_func
from my.util.my_serialization import my_load_adj
from my.util.my_metrics import (stream_masked_mae, stream_masked_mape, stream_masked_rmse, select,
                                select_stream_masked_mae, select_stream_masked_mape, select_stream_masked_rmse)

############################## Hot Parameters ##############################
# Dataset & Metrics configuration
DATA_NAME = 'PEMS04'  # Dataset name
regular_settings = get_regular_settings(DATA_NAME)
desc = load_dataset_desc(DATA_NAME)
INPUT_LEN = regular_settings['INPUT_LEN']  # Length of input sequence
OUTPUT_LEN = regular_settings['OUTPUT_LEN']  # Length of output sequence
TRAIN_VAL_TEST_RATIO = regular_settings['TRAIN_VAL_TEST_RATIO']  # Train/Validation/Test split ratios
NORM_EACH_CHANNEL = regular_settings['NORM_EACH_CHANNEL']  # Whether to normalize each channel of the data
RESCALE = regular_settings['RESCALE']  # Whether to rescale the data
NULL_VAL = regular_settings['NULL_VAL']  # Null value in the data
# Model architecture and parameters
MODEL_ARCH = STIP
adj_mx, _ = my_load_adj("datasets/" + DATA_NAME + "/adj_mx.pkl", "normlap")
adj_mx = torch.Tensor(adj_mx[0])
FORWARD_FEATURES = [0]
TARGET_FEATURES = [0]
weights_list = (1, 1, 0, 0)
MODEL_PARAM = {
    "node_num_list": [307, 250],
    "layer_num": 4,
    "depth": 1,
    "is_residual": True,
    "use_transformer": True,
    "is_gate": True,
    "is_truncate": True,
    "is_smooth": True,
    "is_look_back": True,
    "embedding_dim": 32,
    "window": INPUT_LEN,
    "horizon": OUTPUT_LEN,
    "forward_features": FORWARD_FEATURES,
    "target_features": TARGET_FEATURES,
    "num_features": desc['num_features'],
    "gso": adj_mx,
    # "use_physics": True,
    "is_align_gap": True,
    # "is_spatial_embedding_cluster": False,
    'is_distance_constraint': True,
    # 'is_node_generalization': True,
    # 'selected_generalize_nodes': list(range(0, 307, 6))
}
NUM_EPOCHS = 300

############################## General Configuration ##############################
CFG = EasyDict()
# General settings
CFG.DESCRIPTION = 'STIP 081001'
CFG.CLUSTER_EPOCHES = 20
CFG.GPU_NUM = 1  # Number of GPUs to use (0 for CPU mode)
# Runner
CFG.RUNNER = MyTimeSeriesForecastingRunner

############################## Dataset Configuration ##############################
CFG.DATASET = EasyDict()
# Dataset settings
CFG.DATASET.NAME = DATA_NAME
CFG.DATASET.TYPE = MyTimeSeriesForecastingDataset
CFG.DATASET.PARAM = EasyDict({
    'dataset_name': DATA_NAME,
    'train_val_test_ratio': TRAIN_VAL_TEST_RATIO,
    'input_len': INPUT_LEN,
    'output_len': OUTPUT_LEN,
    # 'mode' is automatically set by the runner
})

############################## Scaler Configuration ##############################
CFG.SCALER = EasyDict()
# Scaler settings
CFG.SCALER.TYPE = ZScoreScaler  # Scaler class
CFG.SCALER.PARAM = EasyDict({
    'dataset_name': DATA_NAME,
    'train_ratio': TRAIN_VAL_TEST_RATIO[0],
    'norm_each_channel': NORM_EACH_CHANNEL,
    'rescale': RESCALE,
    # "forward_features": FORWARD_FEATURES,
    # 'target_features': TARGET_FEATURES
})

############################## Model Configuration ##############################
CFG.MODEL = EasyDict()
# Model settings
CFG.MODEL.NAME = MODEL_ARCH.__name__
CFG.MODEL.ARCH = MODEL_ARCH
CFG.MODEL.PARAM = MODEL_PARAM
CFG.MODEL.FORWARD_FEATURES = FORWARD_FEATURES
CFG.MODEL.TARGET_FEATURES = TARGET_FEATURES

############################## Metrics Configuration ##############################

CFG.METRICS = EasyDict()
# Metrics settings
CFG.METRICS.FUNCS = EasyDict({
    'MAE': masked_mae,
    'MAPE': masked_mape,
    'RMSE': masked_rmse,
})
# CFG.METRICS.FUNCS = EasyDict({
#     'MAE': select(masked_mae),
#     'MAPE': select(masked_mape),
#     'RMSE': select(masked_rmse),
# })
CFG.METRICS.TEST_FUNCS = EasyDict({
    'MAE': stream_masked_mae,
    'MAPE': stream_masked_mape,
    'RMSE': stream_masked_rmse,
})
# CFG.METRICS.TEST_FUNCS = EasyDict({
#     'MAE': select_stream_masked_mae,
#     'MAPE': select_stream_masked_mape,
#     'RMSE': select_stream_masked_rmse,
# })
CFG.METRICS.TARGET = 'MAE'
CFG.METRICS.NULL_VAL = NULL_VAL

############################## Training Configuration ##############################
CFG.TRAIN = EasyDict()
CFG.TRAIN.NUM_EPOCHS = NUM_EPOCHS
CFG.TRAIN.CKPT_SAVE_DIR = os.path.join(
    'checkpoints',
    MODEL_ARCH.__name__,
    '_'.join([DATA_NAME, str(CFG.TRAIN.NUM_EPOCHS), str(INPUT_LEN), str(OUTPUT_LEN)])
)
CFG.TRAIN.LOSS_WEIGHTS = weights_list
CFG.TRAIN.LOSS = get_masked_mae_multilayer_loss_func(weights_list)  # (1, 1, 0, 0)
# Optimizer settings
CFG.TRAIN.OPTIM = EasyDict()
CFG.TRAIN.OPTIM.TYPE = 'Adam'
CFG.TRAIN.OPTIM.PARAM = {
    'lr': 0.002,
    'weight_decay': 0.0001,
}
# 学习率调度器设置
CFG.TRAIN.LR_SCHEDULER = EasyDict()  # 学习率调度器设置。默认值：None。如果未指定，训练期间不会调整学习率。
CFG.TRAIN.LR_SCHEDULER.TYPE = 'MultiStepLR'  # 'ExponentialLR', 'MultiStepLR'
# 学习率调度器类型。
CFG.TRAIN.LR_SCHEDULER.PARAM = {
    'milestones': [25, 50, 75, 100, 125, 150, 175, 200, 225, 250],
    'gamma': 0.7
}  # 学习率调度器参数
# CFG.TRAIN.OPTIM.SPECIFIC = {
#     'params': ['fpnstid.fpn.models.0.encoder.s_transformer',
#                'fpnstid.fpn.models.1.encoder.s_transformer',
#                'fpnstid.fpn.models.2.encoder.s_transformer',
#                'fpnstid.fpn.models.3.encoder.s_transformer'],
#     'lr': 0.0001,
#     'weight_decay': 0.0001
# }
BATCH_SIZE = 32

# Train data loader settings
CFG.TRAIN.DATA = EasyDict()
CFG.TRAIN.DATA.BATCH_SIZE = BATCH_SIZE
CFG.TRAIN.DATA.SHUFFLE = True
CFG.TRAIN.EARLY_STOPPING_PATIENCE = 50

############################## Validation Configuration ##############################
CFG.VAL = EasyDict()
CFG.VAL.INTERVAL = 1
CFG.VAL.DATA = EasyDict()
CFG.VAL.DATA.BATCH_SIZE = BATCH_SIZE

############################## Test Configuration ##############################
CFG.TEST = EasyDict()
CFG.TEST.INTERVAL = 1
CFG.TEST.DATA = EasyDict()
CFG.TEST.DATA.BATCH_SIZE = BATCH_SIZE

############################## 评估配置 ##############################

CFG.EVAL = EasyDict()

# 评估参数
# 评估时的预测时间范围。默认值为 []。注意：HORIZONS[i] 指的是在 ”第 i 个时间片“ 上进行测试，表示该时间片的损失（Loss）。
# 这是时空预测中的常见配置。对于长序列预测，建议将 HORIZONS 保持为默认值 []，以避免引发误解。
CFG.EVAL.HORIZONS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
CFG.EVAL.USE_GPU = True  # 是否在评估时使用 GPU。默认值：True
