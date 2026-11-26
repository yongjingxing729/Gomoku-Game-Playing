"""网络后端工厂：numpy（默认，CPU）/ torch（GPU 云端）。"""

from __future__ import annotations

from typing import Optional

from .config import Config
from .net import PolicyValueNet


def make_net(cfg: Config, backend: Optional[str] = None, seed: Optional[int] = None):
    backend = backend or cfg.backend
    if backend == "torch":
        from .net_torch import TorchPolicyValueNet
        return TorchPolicyValueNet(cfg.board_size, cfg.filters, cfg.res_blocks, seed=seed)
    return PolicyValueNet(cfg.board_size, cfg.filters, cfg.res_blocks, seed=seed)


def load_net(path: str, cfg: Config, backend: Optional[str] = None):
    """加载模型；网络规模从权重形状自动推断，避免 filters/blocks 配置不一致。"""
    backend = backend or cfg.backend
    if backend == "torch":
        from .net_torch import TorchPolicyValueNet
        return TorchPolicyValueNet.load(path, cfg.board_size)
    return PolicyValueNet.load(path, cfg.board_size)
