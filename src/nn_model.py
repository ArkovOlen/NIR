"""
Архитектура нейросетевой модели для регрессии времени вычисления базиса Грёбнера.

Используется простой MLP. Цель — log10(elapsed_sec):
время варьируется на несколько порядков, поэтому работа в логарифмическом
масштабе даёт стабильное обучение и одинаковую важность относительной ошибки
на разных диапазонах.

Архитектура: вход FEATURE_NAMES (20 признаков) → [128 → 64 → 32 → 1] с ReLU и
BatchNorm; выход — скалярное предсказание log10(time).

Скрипт также:
    * выводит сводку через torchinfo
    * экспортирует обученную модель в ONNX для визуализации в Netron
"""
from __future__ import annotations

from typing import List, Optional
import torch
import torch.nn as nn


class GroebnerMLP(nn.Module):
    """MLP-регрессор log10(elapsed_sec)."""

    def __init__(
        self,
        n_features: int,
        hidden_sizes: Optional[List[int]] = None,
        dropout: float = 0.10,
    ):
        super().__init__()
        if hidden_sizes is None:
            hidden_sizes = [128, 64, 32]

        layers: List[nn.Module] = []
        prev = n_features
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def build_model(n_features: int) -> GroebnerMLP:
    return GroebnerMLP(n_features=n_features)


def export_onnx(
    model: nn.Module,
    n_features: int,
    out_path: str,
) -> None:
    """Экспорт в ONNX для визуализации в Netron."""
    model.eval()
    dummy = torch.zeros(1, n_features, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        out_path,
        input_names=["features"],
        output_names=["log10_time"],
        dynamic_axes={"features": {0: "batch"}, "log10_time": {0: "batch"}},
        opset_version=17,
    )
