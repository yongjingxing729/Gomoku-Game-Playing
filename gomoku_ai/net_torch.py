"""PyTorch 后端（GPU 云端训练用）。

与 `net.py` 的 NumPy 实现**同架构、同接口**，并且权重以相同的 NumPy 风格
`.npz` 键名保存，因此云端 GPU 训练出的 `models/current.npz` 可以直接被本地
NumPy 客户端加载，反之亦然。

本地（无 PyTorch）环境不会导入本模块；只有 `--backend torch` 时才导入。
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover - 仅在没有 torch 时触发
    raise ImportError(
        "使用 --backend torch 需要安装 PyTorch：pip install torch"
    ) from exc


class _TorchNet(nn.Module):
    def __init__(self, n: int, filters: int, blocks: int) -> None:
        super().__init__()
        self.n = n
        self.filters = filters
        self.blocks = blocks
        self.conv1 = nn.Conv2d(4, filters, 3, padding=1)
        self.res = nn.ModuleList()
        for _ in range(blocks):
            self.res.append(nn.ModuleDict({
                "a": nn.Conv2d(filters, filters, 3, padding=1),
                "b": nn.Conv2d(filters, filters, 3, padding=1),
            }))
        self.pol_conv = nn.Conv2d(filters, 2, 1)
        self.pol_fc = nn.Linear(2 * n * n, n * n)
        self.val_conv = nn.Conv2d(filters, 1, 1)
        self.val_fc1 = nn.Linear(n * n, 64)
        self.val_fc2 = nn.Linear(64, 1)

    def forward(self, x):
        t = F.relu(self.conv1(x))
        for blk in self.res:
            a = F.relu(blk["a"](t))
            b = blk["b"](a)
            t = F.relu(t + b)
        p = F.relu(self.pol_conv(t)).flatten(1)
        logits = self.pol_fc(p)
        v = F.relu(self.val_conv(t)).flatten(1)
        v = F.relu(self.val_fc1(v))
        value = torch.tanh(self.val_fc2(v))
        return logits, value


class TorchPolicyValueNet:
    def __init__(self, n: int = 15, filters: int = 32, blocks: int = 3,
                 device: Optional[str] = None, seed: Optional[int] = None) -> None:
        self.n = n
        self.filters = filters
        self.blocks = blocks
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if seed is not None:
            torch.manual_seed(seed)
        self.model = _TorchNet(n, filters, blocks).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)

    # ------------------------------------------------------------------ 接口
    def forward(self, x) -> Tuple[np.ndarray, np.ndarray, None]:
        single = np.ndim(x) == 3
        arr = np.asarray(x, dtype=np.float32)
        if single:
            arr = arr[None]
        with torch.no_grad():
            logits, value = self.model(torch.from_numpy(arr).to(self.device))
        return logits.detach().cpu().numpy(), value.detach().cpu().numpy(), None

    def policy_value(self, x):
        single = np.ndim(x) == 3
        arr = np.asarray(x, dtype=np.float32)
        if single:
            arr = arr[None]
        with torch.no_grad():
            logits, value = self.model(torch.from_numpy(arr).to(self.device))
            probs = torch.softmax(logits, dim=1)
        probs = probs.detach().cpu().numpy()
        value = value.detach().cpu().numpy()
        if single:
            return probs[0], float(value[0, 0])
        return probs, value[:, 0]

    def train_step(self, states, mcts_probs, winners, lr: float, l2: float,
                   ref_probs=None, kl_beta: float = 0.0):
        self.model.train()
        s = torch.from_numpy(np.asarray(states, dtype=np.float32)).to(self.device)
        p = torch.from_numpy(np.asarray(mcts_probs, dtype=np.float32)).to(self.device)
        z = torch.from_numpy(np.asarray(winners, dtype=np.float32)).to(self.device)
        logits, value = self.model(s)
        logp = F.log_softmax(logits, dim=1)
        loss_policy = -(p * logp).sum(dim=1).mean()
        loss_value = ((value - z) ** 2).mean()
        loss = loss_policy + loss_value
        if l2 > 0:
            loss = loss + l2 * sum((w * w).sum() for w in self.model.parameters())
        if ref_probs is not None and kl_beta > 0:
            q = torch.from_numpy(np.asarray(ref_probs, dtype=np.float32)).to(self.device)
            prob = torch.exp(logp)
            kl = (prob * (logp - torch.log(q + 1e-12))).sum(dim=1).mean()
            loss = loss + kl_beta * kl
        self.optimizer.param_groups[0]["lr"] = lr
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        with torch.no_grad():
            entropy = -(torch.exp(logp) * logp).sum(dim=1).mean()
        return float(loss.detach().cpu()), float(entropy.detach().cpu())

    # ------------------------------------------------------------------ 权重（NumPy 风格 <-> torch）
    def _to_np_state(self) -> Dict[str, np.ndarray]:
        sd = self.model.state_dict()
        out: Dict[str, np.ndarray] = {
            "conv1_w": sd["conv1.weight"].detach().cpu().numpy().reshape(self.filters, -1),
            "conv1_b": sd["conv1.bias"].detach().cpu().numpy(),
            "pol_conv_w": sd["pol_conv.weight"].detach().cpu().numpy().reshape(2, -1),
            "pol_conv_b": sd["pol_conv.bias"].detach().cpu().numpy(),
            "pol_fc_w": sd["pol_fc.weight"].detach().cpu().numpy().T,
            "pol_fc_b": sd["pol_fc.bias"].detach().cpu().numpy(),
            "val_conv_w": sd["val_conv.weight"].detach().cpu().numpy().reshape(1, -1),
            "val_conv_b": sd["val_conv.bias"].detach().cpu().numpy(),
            "val_fc1_w": sd["val_fc1.weight"].detach().cpu().numpy().T,
            "val_fc1_b": sd["val_fc1.bias"].detach().cpu().numpy(),
            "val_fc2_w": sd["val_fc2.weight"].detach().cpu().numpy().T,
            "val_fc2_b": sd["val_fc2.bias"].detach().cpu().numpy(),
        }
        for i in range(self.blocks):
            out[f"res{i}_a_w"] = sd[f"res.{i}.a.weight"].detach().cpu().numpy().reshape(self.filters, -1)
            out[f"res{i}_a_b"] = sd[f"res.{i}.a.bias"].detach().cpu().numpy()
            out[f"res{i}_b_w"] = sd[f"res.{i}.b.weight"].detach().cpu().numpy().reshape(self.filters, -1)
            out[f"res{i}_b_b"] = sd[f"res.{i}.b.bias"].detach().cpu().numpy()
        return {k: np.asarray(v, dtype=np.float32) for k, v in out.items()}

    def _from_np_state(self, state: Dict[str, np.ndarray]) -> None:
        sd = self.model.state_dict()
        mapping = {
            "conv1.weight": state["conv1_w"].reshape(self.filters, 4, 3, 3),
            "conv1.bias": state["conv1_b"],
            "pol_conv.weight": state["pol_conv_w"].reshape(2, self.filters, 1, 1),
            "pol_conv.bias": state["pol_conv_b"],
            "pol_fc.weight": state["pol_fc_w"].T,
            "pol_fc.bias": state["pol_fc_b"],
            "val_conv.weight": state["val_conv_w"].reshape(1, self.filters, 1, 1),
            "val_conv.bias": state["val_conv_b"],
            "val_fc1.weight": state["val_fc1_w"].T,
            "val_fc1.bias": state["val_fc1_b"],
            "val_fc2.weight": state["val_fc2_w"].T,
            "val_fc2.bias": state["val_fc2_b"],
        }
        for i in range(self.blocks):
            mapping[f"res.{i}.a.weight"] = state[f"res{i}_a_w"].reshape(self.filters, self.filters, 3, 3)
            mapping[f"res.{i}.a.bias"] = state[f"res{i}_a_b"]
            mapping[f"res.{i}.b.weight"] = state[f"res{i}_b_w"].reshape(self.filters, self.filters, 3, 3)
            mapping[f"res.{i}.b.bias"] = state[f"res{i}_b_b"]
        for k, v in mapping.items():
            sd[k] = torch.from_numpy(np.asarray(v, dtype=np.float32)).to(self.device)
        self.model.load_state_dict(sd)

    def save(self, path: str) -> None:
        np.savez_compressed(path, **self._to_np_state())

    @classmethod
    def load(cls, path: str, n: int = 15, filters: Optional[int] = None,
             blocks: Optional[int] = None, device: Optional[str] = None) -> "TorchPolicyValueNet":
        data = np.load(path)
        if filters is None and "conv1_w" in data:
            filters = int(data["conv1_w"].shape[0])
        if blocks is None:
            blocks = sum(1 for k in data.keys() if k.startswith("res") and k.endswith("_a_w"))
        filters = filters or 32
        blocks = blocks or 3
        net = cls(n, filters, blocks, device=device)
        net._from_np_state({k: data[k] for k in data.keys()})
        return net

    def get_state(self) -> Dict[str, np.ndarray]:
        return self._to_np_state()

    def set_state(self, state: Dict[str, np.ndarray]) -> None:
        self._from_np_state(state)

    def clone(self) -> "TorchPolicyValueNet":
        c = TorchPolicyValueNet(self.n, self.filters, self.blocks, device=str(self.device))
        c.set_state(self.get_state())
        return c

    def param_count(self) -> int:
        return sum(p.numel() for p in self.model.parameters())
