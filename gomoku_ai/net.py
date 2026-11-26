"""策略-价值残差卷积网络（纯 NumPy 实现，含前向 / 反向 / Adam 训练）。

网络结构（输入 N×4×n×n）：
  3×3 conv(F) → [残差块 × blocks] → { 策略头 → 225 维 logits
                                     { 价值头 → 1 维 tanh ∈ [-1,1]

残差块：conv3x3 → ReLU → conv3x3 → 残差相加 → ReLU。
无 BatchNorm（为简化反向、降低依赖），配 He 初始化与较小学习率。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np


# --------------------------------------------------------------------------- im2col / col2im
def _im2col(x: np.ndarray, kh: int, kw: int, stride: int, pad: int) -> Tuple[np.ndarray, Tuple]:
    N, C, H, W = x.shape
    H2 = (H + 2 * pad - kh) // stride + 1
    W2 = (W + 2 * pad - kw) // stride + 1
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="constant")
    cols = np.zeros((N, C, kh, kw, H2, W2), dtype=x.dtype)
    for i in range(kh):
        for j in range(kw):
            cols[:, :, i, j, :, :] = xp[:, :, i:i + H2 * stride:stride, j:j + W2 * stride:stride]
    col = cols.transpose(0, 4, 5, 1, 2, 3).reshape(N * H2 * W2, C * kh * kw)
    return col, (N, C, H, W, H2, W2, kh, kw, stride, pad)


def _col2im(col: np.ndarray, meta: Tuple) -> np.ndarray:
    N, C, H, W, H2, W2, kh, kw, stride, pad = meta
    cols = col.reshape(N, H2, W2, C, kh, kw).transpose(0, 3, 4, 5, 1, 2)
    dxp = np.zeros((N, C, H + 2 * pad, W + 2 * pad), dtype=col.dtype)
    for i in range(kh):
        for j in range(kw):
            dxp[:, :, i:i + H2 * stride:stride, j:j + W2 * stride:stride] += cols[:, :, i, j, :, :]
    if pad == 0:
        return dxp
    return dxp[:, :, pad:-pad, pad:-pad]


def _conv_forward(x, w, b, kh, kw, stride, pad):
    col, meta = _im2col(x, kh, kw, stride, pad)
    out = col @ w.T + b  # (N*H2*W2, F_out)
    out = out.reshape(meta[0], meta[4], meta[5], w.shape[0]).transpose(0, 3, 1, 2)
    return out, col, meta


def _conv_backward(col, meta, w, dout):
    N, C, H, W, H2, W2, kh, kw, stride, pad = meta
    F_out = w.shape[0]
    dout_flat = dout.transpose(0, 2, 3, 1).reshape(-1, F_out)  # (M, F_out)
    dW = (col.T @ dout_flat).T  # (F_out, C*kh*kw)
    db = dout_flat.sum(axis=0)  # (F_out,)
    dcol = dout_flat @ w  # (M, C*kh*kw)
    dx = _col2im(dcol, meta)
    return dx, dW, db


def _relu(x):
    return np.maximum(x, 0.0)


def _relu_back(dout, x):
    return dout * (x > 0.0)


def _tanh_back(dout, out):
    return dout * (1.0 - out * out)


class PolicyValueNet:
    """策略-价值网络。所有可训练参数保存在 self.params（扁平字典）。"""

    def __init__(self, n: int = 15, filters: int = 32, blocks: int = 3,
                 dtype: np.dtype = np.float32, seed: Optional[int] = None) -> None:
        self.n = n
        self.filters = filters
        self.blocks = blocks
        self.dtype = np.dtype(dtype)
        self.n_actions = n * n
        self._rng = np.random.default_rng(seed)
        self.params: Dict[str, np.ndarray] = {}
        self._shapes: Dict[str, Tuple] = {}
        self._init_params()
        # Adam 状态
        self._m: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._v: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._t = 0  # Adam 步数

    # ------------------------------------------------------------------ 初始化
    def _add(self, name: str, shape: Tuple, fan_in: int) -> None:
        std = np.sqrt(2.0 / fan_in)
        w = (self._rng.standard_normal(shape) * std).astype(self.dtype)
        self.params[name] = w
        self._shapes[name] = shape

    def _init_params(self) -> None:
        n = self.n
        F = self.filters
        dt = self.dtype
        # 首层 conv 4->F
        self._add("conv1_w", (F, 4 * 3 * 3), 4 * 3 * 3)
        self.params["conv1_b"] = np.zeros((F,), dtype=dt)
        self._shapes["conv1_b"] = (F,)
        # 残差块
        for i in range(self.blocks):
            self._add(f"res{i}_a_w", (F, F * 3 * 3), F * 3 * 3)
            self.params[f"res{i}_a_b"] = np.zeros((F,), dtype=dt)
            self._shapes[f"res{i}_a_b"] = (F,)
            self._add(f"res{i}_b_w", (F, F * 3 * 3), F * 3 * 3)
            self.params[f"res{i}_b_b"] = np.zeros((F,), dtype=dt)
            self._shapes[f"res{i}_b_b"] = (F,)
        # 策略头
        self._add("pol_conv_w", (2, F * 1 * 1), F)
        self.params["pol_conv_b"] = np.zeros((2,), dtype=dt)
        self._shapes["pol_conv_b"] = (2,)
        self._add("pol_fc_w", (2 * n * n, n * n), 2 * n * n)
        self.params["pol_fc_b"] = np.zeros((n * n,), dtype=dt)
        self._shapes["pol_fc_b"] = (n * n,)
        # 价值头
        self._add("val_conv_w", (1, F * 1 * 1), F)
        self.params["val_conv_b"] = np.zeros((1,), dtype=dt)
        self._shapes["val_conv_b"] = (1,)
        self._add("val_fc1_w", (n * n, 64), n * n)
        self.params["val_fc1_b"] = np.zeros((64,), dtype=dt)
        self._shapes["val_fc1_b"] = (64,)
        self._add("val_fc2_w", (64, 1), 64)
        self.params["val_fc2_b"] = np.zeros((1,), dtype=dt)
        self._shapes["val_fc2_b"] = (1,)

    # ------------------------------------------------------------------ 前向
    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """返回 (logits, value, cache)。x 形状 (N,4,n,n)。"""
        c: Dict = {}
        # 首层
        out, col, meta = _conv_forward(x, self.params["conv1_w"], self.params["conv1_b"], 3, 3, 1, 1)
        c["conv1"] = (x, col, meta)
        x1 = _relu(out)
        c["conv1_out"] = out
        trunk = x1
        # 残差块
        c["res"] = []
        for i in range(self.blocks):
            wa = self.params[f"res{i}_a_w"]
            ba = self.params[f"res{i}_a_b"]
            wb = self.params[f"res{i}_b_w"]
            bb = self.params[f"res{i}_b_b"]
            a_out, a_col, a_meta = _conv_forward(trunk, wa, ba, 3, 3, 1, 1)
            a = _relu(a_out)
            b_out, b_col, b_meta = _conv_forward(a, wb, bb, 3, 3, 1, 1)
            trunk_new = _relu(trunk + b_out)
            c["res"].append((trunk, a_out, a_col, a_meta, b_col, b_meta, b_out))
            trunk = trunk_new
        c["trunk"] = trunk
        # 策略头
        p_out, p_col, p_meta = _conv_forward(trunk, self.params["pol_conv_w"], self.params["pol_conv_b"], 1, 1, 1, 0)
        p_act = _relu(p_out)
        c["pol_conv"] = (trunk, p_col, p_meta, p_out)
        p_flat = p_act.reshape(x.shape[0], -1)
        logits = p_flat @ self.params["pol_fc_w"] + self.params["pol_fc_b"]
        c["pol_fc"] = p_flat
        # 价值头
        v_out, v_col, v_meta = _conv_forward(trunk, self.params["val_conv_w"], self.params["val_conv_b"], 1, 1, 1, 0)
        v_act = _relu(v_out)
        c["val_conv"] = (trunk, v_col, v_meta, v_out)
        v_flat = v_act.reshape(x.shape[0], -1)
        v_pre1 = v_flat @ self.params["val_fc1_w"] + self.params["val_fc1_b"]
        h1 = _relu(v_pre1)
        v_pre = h1 @ self.params["val_fc2_w"] + self.params["val_fc2_b"]
        value = np.tanh(v_pre)
        c["val_fc1"] = (v_flat, v_pre1, h1)
        c["val_fc2"] = (h1, v_pre, value)
        return logits, value, c

    def policy_value(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """单样本/批量预测：返回 (概率分布, 价值)。"""
        single = x.ndim == 3
        if single:
            x = x[None, ...]
        logits, value, _ = self.forward(x)
        # 稳定 softmax
        logits = logits.astype(np.float64)
        logits = logits - logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        probs = e / e.sum(axis=1, keepdims=True)
        if single:
            return probs[0].astype(self.dtype), float(value[0, 0])
        return probs.astype(self.dtype), value[:, 0]

    # ------------------------------------------------------------------ 反向 + 训练
    def _backward(self, c: Dict, g_logits: np.ndarray, g_value: np.ndarray) -> Dict[str, np.ndarray]:
        grads: Dict[str, np.ndarray] = {}
        B = g_logits.shape[0]
        n = self.n
        F = self.filters

        # ---- 价值头反向 ----
        h1, v_pre, value = c["val_fc2"]
        d_tanh = _tanh_back(g_value, value)  # (B,1)
        grads["val_fc2_w"] = h1.T @ d_tanh
        grads["val_fc2_b"] = d_tanh.sum(axis=0)
        d_h1 = d_tanh @ self.params["val_fc2_w"].T  # (B,64)
        v_flat, v_pre1, _h1 = c["val_fc1"]
        d_relu1 = d_h1 * (v_pre1 > 0)
        grads["val_fc1_w"] = v_flat.T @ d_relu1
        grads["val_fc1_b"] = d_relu1.sum(axis=0)
        d_vflat = d_relu1 @ self.params["val_fc1_w"].T  # (B, n*n)
        d_vact = d_vflat.reshape(B, 1, n, n)
        trunk, v_col, v_meta, v_out = c["val_conv"]
        d_vact = _relu_back(d_vact, v_out)
        d_val_conv, grads["val_conv_w"], grads["val_conv_b"] = _conv_backward(
            v_col, v_meta, self.params["val_conv_w"], d_vact)

        # ---- 策略头反向 ----
        p_flat = c["pol_fc"]
        grads["pol_fc_w"] = p_flat.T @ g_logits
        grads["pol_fc_b"] = g_logits.sum(axis=0)
        d_pflat = g_logits @ self.params["pol_fc_w"].T  # (B, 2*n*n)
        d_pact = d_pflat.reshape(B, 2, n, n)
        _trunk, p_col, p_meta, p_out = c["pol_conv"]
        d_pact = _relu_back(d_pact, p_out)
        d_pol_conv, grads["pol_conv_w"], grads["pol_conv_b"] = _conv_backward(
            p_col, p_meta, self.params["pol_conv_w"], d_pact)

        d_trunk = d_val_conv + d_pol_conv  # (B,F,n,n)

        # ---- 残差块反向（逆序）----
        for i in reversed(range(self.blocks)):
            trunk_in, a_out, a_col, a_meta, b_col, b_meta, b_out = c["res"][i]
            wb = self.params[f"res{i}_b_w"]
            # d(relu(trunk + b_out))
            d_bout = _relu_back(d_trunk, trunk_in + b_out)
            d_a, grads[f"res{i}_b_w"], grads[f"res{i}_b_b"] = _conv_backward(
                b_col, b_meta, wb, d_bout)
            d_a = _relu_back(d_a, a_out)
            d_in, grads[f"res{i}_a_w"], grads[f"res{i}_a_b"] = _conv_backward(
                a_col, a_meta, self.params[f"res{i}_a_w"], d_a)
            d_trunk = d_in + d_bout

        # ---- 首层反向 ----
        x0, col0, meta0 = c["conv1"]
        d_trunk = _relu_back(d_trunk, c["conv1_out"])
        _, grads["conv1_w"], grads["conv1_b"] = _conv_backward(
            col0, meta0, self.params["conv1_w"], d_trunk)

        return grads

    def loss_and_grads(self, states, mcts_probs, winners, l2: float = 0.0,
                       ref_probs: Optional[np.ndarray] = None,
                       kl_beta: float = 0.0):
        """前向 + 反向，返回 (loss, grads, entropy)，不做参数更新。

        ref_probs/kl_beta：可选的 KL 锚定（把当前策略拉向参考策略，如预训练策略），
        用于 SFT 与 RL 融合时防止遗忘。
        """
        B = states.shape[0]
        logits, value, c = self.forward(states)
        logits64 = logits.astype(np.float64)
        mx = logits64.max(axis=1, keepdims=True)
        e = np.exp(logits64 - mx)
        softmax = e / e.sum(axis=1, keepdims=True)
        log_softmax = logits64 - mx - np.log(e.sum(axis=1, keepdims=True))
        loss_policy = -np.mean(np.sum(mcts_probs * log_softmax, axis=1))
        g_logits = ((softmax - mcts_probs) / B).astype(self.dtype)
        loss_value = np.mean((value - winners) ** 2)
        g_value = (2.0 * (value - winners) / B).astype(self.dtype)
        loss_l2 = float(sum(np.sum(w * w) for w in self.params.values()))
        loss = loss_policy + loss_value + l2 * loss_l2

        if ref_probs is not None and kl_beta > 0.0:
            log_q = np.log(ref_probs.astype(np.float64) + 1e-12)
            kl_per = np.sum(softmax * (log_softmax - log_q), axis=1)  # (B,)
            kl_mean = float(np.mean(kl_per))
            loss += kl_beta * kl_mean
            # ∂KL/∂logits = p * (log p - log q - KL)
            g_kl = softmax * (log_softmax - log_q - kl_per[:, None])
            g_logits = g_logits + (kl_beta * g_kl / B).astype(self.dtype)

        grads = self._backward(c, g_logits, g_value)
        for k in self.params:
            grads[k] = grads[k] + l2 * 2.0 * self.params[k]
        entropy = -float(np.mean(np.sum(softmax * log_softmax, axis=1)))
        return float(loss), grads, entropy

    def train_step(self, states, mcts_probs, winners, lr: float, l2: float,
                   ref_probs: Optional[np.ndarray] = None,
                   kl_beta: float = 0.0) -> Tuple[float, float]:
        """一批样本上做一次前向+反向+Adam 更新。返回 (loss, entropy)。"""
        loss, grads, entropy = self.loss_and_grads(
            states, mcts_probs, winners, l2, ref_probs=ref_probs, kl_beta=kl_beta
        )
        self._adam_update(grads, lr)
        return loss, entropy

    def _adam_update(self, grads: Dict[str, np.ndarray], lr: float) -> None:
        self._t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for k, w in self.params.items():
            g = grads[k].astype(np.float64)
            self._m[k] = beta1 * self._m[k] + (1 - beta1) * g
            self._v[k] = beta2 * self._v[k] + (1 - beta2) * g * g
            m_hat = self._m[k] / (1 - beta1 ** self._t)
            v_hat = self._v[k] / (1 - beta2 ** self._t)
            self.params[k] = (w - lr * m_hat / (np.sqrt(v_hat) + eps)).astype(self.dtype)

    def ppo_step(self, states, actions, old_logp, advantages, returns, legal_mask,
                 clip: float = 0.2, vf_coef: float = 0.5, ent_coef: float = 0.01,
                 lr: float = 3e-4, l2: float = 1e-4, max_grad_norm: float = 0.5):
        """一次 PPO 更新（裁剪 surrogate + 价值损失 + 熵奖励）。

        states (B,4,n,n)、actions (B,)、old_logp (B,)、advantages/returns (B,)、
        legal_mask (B,n*n)（1=合法）。
        返回 (loss, entropy)。
        """
        B = states.shape[0]
        logits, value, c = self.forward(states)
        logits = logits.astype(np.float64)
        masked = logits + (1.0 - legal_mask.astype(np.float64)) * (-1e9)
        mx = masked.max(axis=1, keepdims=True)
        e = np.exp(masked - mx)
        logp = masked - mx - np.log(e.sum(axis=1, keepdims=True))
        p = np.exp(logp)

        idx = np.arange(B)
        logp_a = logp[idx, actions]
        ratio = np.exp(logp_a - old_logp)
        adv = advantages.reshape(-1)
        surr1 = ratio * adv
        surr2 = np.clip(ratio, 1.0 - clip, 1.0 + clip) * adv
        policy_loss = -float(np.mean(np.minimum(surr1, surr2)))

        v = value.reshape(-1)
        value_loss = 0.5 * float(np.mean((v - returns.reshape(-1)) ** 2))
        entropy_per = -np.sum(p * logp, axis=1)
        entropy = float(np.mean(entropy_per))
        loss = policy_loss + vf_coef * value_loss - ent_coef * entropy

        # 梯度：策略项
        active = (surr1 <= surr2).astype(np.float64)
        dlogp_a = (-adv * ratio * active) / B
        g_logits = -dlogp_a[:, None] * p
        g_logits[idx, actions] += dlogp_a
        # 熵项：loss 含 -ent_coef * mean(S)
        g_logits += ent_coef * p * (logp + entropy_per[:, None]) / B
        g_value = (vf_coef * (v - returns.reshape(-1)) / B).reshape(-1, 1)

        grads = self._backward(c, g_logits.astype(self.dtype), g_value.astype(self.dtype))
        for k in self.params:
            grads[k] = grads[k] + l2 * 2.0 * self.params[k]
        if max_grad_norm and max_grad_norm > 0:
            total = np.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
            if total > max_grad_norm:
                scale = max_grad_norm / (total + 1e-6)
                for k in grads:
                    grads[k] = grads[k] * scale
        self._adam_update(grads, lr)
        return loss, entropy


    # ------------------------------------------------------------------ 持久化
    def save(self, path: str) -> None:
        arrays = {k: v for k, v in self.params.items()}
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: str, n: int = 15, filters: Optional[int] = None,
             blocks: Optional[int] = None, dtype: np.dtype = np.float32) -> "PolicyValueNet":
        data = np.load(path)
        if filters is None and "conv1_w" in data:
            filters = int(data["conv1_w"].shape[0])
        if blocks is None:
            blocks = sum(1 for k in data.keys() if k.startswith("res") and k.endswith("_a_w"))
        filters = filters or 32
        blocks = blocks or 3
        net = cls(n, filters, blocks, dtype)
        for k in net.params:
            if k in data:
                net.params[k] = data[k].astype(dtype)
        return net

    def param_count(self) -> int:
        return sum(v.size for v in self.params.values())

    def get_state(self) -> Dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self.params.items()}

    def set_state(self, state: Dict[str, np.ndarray]) -> None:
        for k in self.params:
            if k in state:
                self.params[k] = np.asarray(state[k], dtype=self.dtype).copy()

    def clone(self) -> "PolicyValueNet":
        c = PolicyValueNet(self.n, self.filters, self.blocks, dtype=self.dtype)
        for k in c.params:
            c.params[k] = self.params[k].copy()
        return c
