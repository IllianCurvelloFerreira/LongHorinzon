"""DLinear e NLinear de Zeng et al. https://arxiv.org/abs/2205.13504

Entrada [lote, L, canais], saída [lote, H, canais]. Cada projeção temporal
usa os mesmos pesos em todos os canais, sem combinar canais na inferência.
"""
import torch
from torch import nn
from torch.nn import functional as F


def _temporal(x, length):
    if x.ndim != 3 or x.size(1) != length or x.size(2) == 0:
        raise ValueError(f"Esperado [lote, {length}, canais], recebido {tuple(x.shape)}")
    return x.transpose(1, 2)


class DLinear(nn.Module):
    def __init__(self, lookback: int, horizon: int, kernel_size: int = 25):
        super().__init__()
        if min(lookback, horizon, kernel_size) < 1 or kernel_size % 2 == 0:
            raise ValueError("L e H positivos e janela de média móvel ímpar positiva.")
        self.lookback = lookback
        self.kernel_size = kernel_size
        self.residual = nn.Linear(lookback, horizon)
        self.trend = nn.Linear(lookback, horizon)

    def decompose(self, x):
        pad = self.kernel_size // 2
        padded = F.pad(x, (pad, pad), mode="replicate")
        trend = F.avg_pool1d(padded, self.kernel_size, stride=1)
        return x - trend, trend

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual, trend = self.decompose(_temporal(x, self.lookback))
        return (self.residual(residual) + self.trend(trend)).transpose(1, 2)


class NLinear(nn.Module):
    def __init__(self, lookback: int, horizon: int):
        super().__init__()
        if min(lookback, horizon) < 1:
            raise ValueError("L e H devem ser positivos.")
        self.lookback = lookback
        self.projection = nn.Linear(lookback, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq = _temporal(x, self.lookback)
        last = seq[..., -1:].detach()
        return (self.projection(seq - last) + last).transpose(1, 2)
