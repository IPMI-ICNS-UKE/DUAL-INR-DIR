import torch

def lncc(x1, x2, mask=None, eps=1e-6):
    B, N = x1.shape

    x1_mean = x1.mean(dim=1, keepdim=True)
    x2_mean = x2.mean(dim=1, keepdim=True)

    x1_centered = x1 - x1_mean
    x2_centered = x2 - x2_mean

    cc = (x1_centered * x2_centered).mean(dim=1)

    std1 = torch.sqrt((x1_centered**2).mean(dim=1) + eps)
    std2 = torch.sqrt((x2_centered**2).mean(dim=1) + eps)

    ncc = cc / (std1 * std2)
    return 1.0 - ncc.mean()

