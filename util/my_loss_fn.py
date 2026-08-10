import numpy as np
import torch
import math
from basicts.metrics.mae import masked_mae
from basicts.metrics.rmse import masked_rmse
from basicts.metrics.mape import masked_mape


def kl_loss(embeddings):
    mu = embeddings.mean(dim=0)
    sigma = embeddings.std(dim=0)
    kl = 0.5 * (sigma ** 2 + mu ** 2 - 1 - torch.log(sigma ** 2 + 1e-8)).sum()
    return kl


def masked_mae_multilayer(prediction: torch.Tensor, multilayer_prediction: list,
                          embeddings: torch.Tensor,
                          target: torch.Tensor, null_val: float = np.nan,
                          weights_list=(1, 1, 0, 0)) -> torch.Tensor:
    loss = masked_mae(prediction, target, null_val)
    loss_multilayer_list = [weights_list[i] * masked_rmse(mp, target, null_val) + \
                            (1 - weights_list[i]) * masked_mae(mp, target, null_val)
                            for i, mp in enumerate(multilayer_prediction)]
    if len(loss_multilayer_list) > 0:
        loss_multilayer = torch.stack(loss_multilayer_list).mean()
    else:
        loss_multilayer = 0
    return loss + 0.1 * loss_multilayer  # + 0.01 * kl_loss(embeddings)


def get_masked_mae_multilayer_loss_func(weights_list=(1, 1, 0, 0)):
    def func(prediction: torch.Tensor, multilayer_prediction: list,
             embeddings: torch.Tensor,
             target: torch.Tensor, null_val: float = np.nan) -> torch.Tensor:
        return masked_mae_multilayer(prediction, multilayer_prediction, embeddings, target, null_val, weights_list)

    return func


def masked_huber_loss(prediction: torch.Tensor, target: torch.Tensor, null_val: float = np.nan,
                      delta: float = 1.0) -> torch.Tensor:
    """
    Calculate the Masked Huber Loss between the predicted and target values,
    while ignoring the entries in the target tensor that match the specified null value.

    Huber loss is less sensitive to outliers than MSE and provides a smooth transition
    between L1 and L2 loss based on the delta parameter.

    Args:
        prediction (torch.Tensor): The predicted values as a tensor.
        target (torch.Tensor): The ground truth values as a tensor with the same shape as `prediction`.
        null_val (float, optional): The value considered as null or missing in the `target` tensor.
            Default is `np.nan`. The function will mask all `NaN` values in the target.
        delta (float, optional): The threshold parameter that determines the transition point
            between linear and quadratic behavior. Default is 1.0.

    Returns:
        torch.Tensor: A scalar tensor representing the masked Huber loss.
    """
    # Create mask for valid (non-null) values
    if np.isnan(null_val):
        mask = ~torch.isnan(target)
    else:
        eps = 5e-5
        mask = ~torch.isclose(target, torch.tensor(null_val).expand_as(target).to(target.device), atol=eps, rtol=0.0)

    mask = mask.float()
    mask /= torch.mean(mask)  # Normalize mask to avoid bias in the loss due to the number of valid entries
    mask = torch.nan_to_num(mask)  # Replace any NaNs in the mask with zero

    # Calculate absolute error
    abs_error = torch.abs(prediction - target)

    # Calculate Huber loss
    # For small errors (<= delta): 0.5 * error^2
    # For large errors (> delta): delta * (|error| - 0.5 * delta)
    quadratic = torch.min(abs_error, torch.tensor(delta, device=abs_error.device))
    linear = abs_error - quadratic
    loss = 0.5 * quadratic ** 2 + delta * linear

    # Apply the mask to the loss
    loss = loss * mask
    loss = torch.nan_to_num(loss)  # Replace any NaNs in the loss with zero

    return torch.mean(loss)
