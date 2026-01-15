import numpy as np
import torch
import piq


def RSE(pred, true):
    return np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum((true - true.mean()) ** 2))


def CORR(pred, true):
    u = ((true - true.mean(0)) * (pred - pred.mean(0))).sum(0)
    d = np.sqrt(((true - true.mean(0)) ** 2 * (pred - pred.mean(0)) ** 2).sum(0))
    return (u / d).mean(-1)


def MAE(pred, true):
    return np.mean(np.abs(pred - true))


def MSE(pred, true):
    return np.mean((pred - true) ** 2)


def RMSE(pred, true):
    return np.sqrt(MSE(pred, true))


def MAPE(pred, true):
    return np.mean(np.abs((pred - true) / true))


def MSPE(pred, true):
    return np.mean(np.square((pred - true) / true))


def gaussian(window_size, sigma):
    gauss = torch.Tensor([
        torch.exp(-(x - window_size // 2)**2 / float(2 * sigma**2))
        for x in range(window_size)
    ])
    return gauss / gauss.sum()


def SSIM(pred, true):
    pred_max = pred.max()
    pred_min = pred.min()
    pred_scale = (pred - pred_min) / (pred_max - pred_min + 1e-8)
    print(type(pred_scale), pred_scale.shape)
    pred_scale = pred_scale.reshape(-1, 1, pred_scale.shape[2], pred_scale.shape[3])

    true_max = true.max()
    true_min = true.min()
    true_scale = (true - true_min) / (true_max - true_min + 1e-8)
    print(type(true_scale), true_scale.shape)
    true_scale = true_scale.reshape(-1, 1, true_scale.shape[2], true_scale.shape[3])

    # print(type(pred_scale), pred_scale.shape)
    # print(type(true_scale), true_scale.shape)

    pred_tensor = torch.from_numpy(pred_scale).float()
    true_tensor = torch.from_numpy(true_scale).float()
    result = piq.ssim(pred_tensor, true_tensor, data_range=1.0).item()

    return result


def SSIM1(pred, true):
    pred_max = pred.max()
    pred_min = pred.min()
    pred_scale = (pred - pred_min) / (pred_max - pred_min + 1e-8)
    pred_scale = pred_scale.reshape(1, pred_scale.shape[0], pred_scale.shape[1], pred_scale.shape[2])

    true_max = true.max()
    true_min = true.min()
    true_scale = (true - true_min) / (true_max - true_min + 1e-8)
    true_scale = true_scale.reshape(1, true_scale.shape[0], true_scale.shape[1], true_scale.shape[2])

    # print(type(pred_scale), pred_scale.shape)
    # print(type(true_scale), true_scale.shape)

    pred_tensor = torch.from_numpy(pred_scale).float()
    true_tensor = torch.from_numpy(true_scale).float()
    result = piq.ssim(pred_tensor, true_tensor, data_range=1.0).item()

    return result


def metric(pred, true):
    mae = MAE(pred, true)
    mse = MSE(pred, true)
    rmse = RMSE(pred, true)
    mape = MAPE(pred, true)
    mspe = MSPE(pred, true)
    ssim = SSIM(pred, true)

    return mae, mse, ssim# , rmse, mape, mspe

def metric1(pred, true):
    ssim = SSIM1(pred, true)

    return ssim# , rmse, mape, mspe
