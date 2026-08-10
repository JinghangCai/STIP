import torch
import numpy as np
import functools
import inspect


def update_masked_mae(sum_abs, count, prediction, target, null_val=np.nan):
    if np.isnan(null_val):
        valid_mask = ~torch.isnan(target)
    else:
        eps = 5e-5
        valid_mask = ~torch.isclose(target, torch.tensor(null_val, device=target.device).expand_as(target),
                                    atol=eps, rtol=0.0)
    n_valid = valid_mask.sum().item()
    if n_valid == 0:
        return sum_abs, count

    abs_error = torch.abs(prediction[valid_mask] - target[valid_mask]).sum().item()
    return sum_abs + abs_error, count + n_valid


def compute_masked_mae(sum_abs, count):
    return sum_abs / count if count > 0 else 0.0


def update_masked_rmse(sum_sq, count, prediction, target, null_val=np.nan):
    if np.isnan(null_val):
        valid_mask = ~torch.isnan(target)
    else:
        eps = 5e-5
        valid_mask = ~torch.isclose(target, torch.tensor(null_val, device=target.device).expand_as(target),
                                    atol=eps, rtol=0.0)
    n_valid = valid_mask.sum().item()
    if n_valid == 0:
        return sum_sq, count

    sq_error = ((prediction[valid_mask] - target[valid_mask]) ** 2).sum().item()
    return sum_sq + sq_error, count + n_valid


def compute_masked_rmse(sum_sq, count):
    if count > 0:
        return (sum_sq / count) ** 0.5
    else:
        return 0.0


def update_masked_mape(sum_loss, count, prediction, target, null_val=np.nan):
    zero_mask = ~torch.isclose(target, torch.tensor(0.0, device=target.device), atol=5e-5)
    if np.isnan(null_val):
        null_mask = ~torch.isnan(target)
    else:
        eps = 5e-5
        null_mask = ~torch.isclose(target, torch.tensor(null_val, device=target.device).expand_as(target),
                                   atol=eps, rtol=0.0)

    valid_mask = (zero_mask & null_mask)
    n_valid = valid_mask.sum().item()
    if n_valid == 0:
        return sum_loss, count

    valid_pred = prediction[valid_mask]
    valid_target = target[valid_mask]
    loss = torch.abs(valid_pred - valid_target) / torch.abs(valid_target)
    batch_sum = loss.sum().item()

    return sum_loss + batch_sum, count + n_valid


def compute_masked_mape(sum_loss, count):
    return sum_loss / count if count > 0 else 0.0


def get_stream_metrics_dict(update_func, compute_func):
    return {"update_func": update_func, "compute_func": compute_func}


stream_masked_mae = get_stream_metrics_dict(update_masked_mae, compute_masked_mae)
stream_masked_rmse = get_stream_metrics_dict(update_masked_rmse, compute_masked_rmse)
stream_masked_mape = get_stream_metrics_dict(update_masked_mape, compute_masked_mape)


def select(func, features=(0,), pred_name='prediction', targ_name='target'):
    """
    返回一个新函数，该函数会在调用 func 之前对 prediction 和 target 进行通道选择。
    支持 prediction 和 target 参数在任意位置（包括关键字参数）。

    Args:
        func: 原函数，需包含名为 pred_name 和 targ_name 的参数。
        features: 整数或整数元组，用于索引最后维度的通道。若为 None 则不切片。
        pred_name: prediction 参数的名字，默认 'prediction'。
        targ_name: target 参数的名字，默认 'target'。

    Returns:
        wrapper: 包装后的函数，签名与原函数完全一致。
    """
    sig = inspect.signature(func)  # 获取原函数签名

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        # 绑定所有参数
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()

        # 找到并修改 prediction 和 target
        if pred_name in bound.arguments and features is not None:
            bound.arguments[pred_name] = bound.arguments[pred_name][..., features]
        if targ_name in bound.arguments and features is not None:
            bound.arguments[targ_name] = bound.arguments[targ_name][..., features]

        # 用修改后的参数调用原函数
        return func(*bound.args, **bound.kwargs)

    # 使新函数的签名显示与原函数一致（对 IDE 友好）
    wrapper.__signature__ = sig
    return wrapper


select_stream_masked_mae = get_stream_metrics_dict(select(update_masked_mae), compute_masked_mae)
select_stream_masked_rmse = get_stream_metrics_dict(select(update_masked_rmse), compute_masked_rmse)
select_stream_masked_mape = get_stream_metrics_dict(select(update_masked_mape), compute_masked_mape)
