"""过程奖励（process reward）：用势函数做稠密奖励塑形。

采用 **potential-based reward shaping**（Ng, Harada & Russell, 1999）：

    r_t = γ·Φ(s_{t+1}, player_t) − Φ(s_t, player_t)

其中 Φ 以“该步行棋方”的视角评估局面威胁差（己方活四/冲四/活三… 减对方），
用 tanh 压到 [-1,1]。势函数塑形不改变最优策略，只加速学习。
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

from .game import GameState

N = 15


def _build_lines() -> List[List[int]]:
    lines: List[List[int]] = []
    for r in range(N):
        lines.append([r * N + c for c in range(N)])
    for c in range(N):
        lines.append([r * N + c for r in range(N)])
    for c in range(-N + 1, N):
        lines.append([r * N + (r + c) for r in range(N) if 0 <= r + c < N])
    for s in range(0, 2 * N - 1):
        lines.append([r * N + (s - r) for r in range(N) if 0 <= s - r < N])
    return lines


LINES = _build_lines()


def _run_value(length: int, open_ends: int) -> float:
    if length >= 5:
        return 1e7
    if length == 4:
        return 1e6 if open_ends == 2 else (1e4 if open_ends == 1 else 0.0)
    if length == 3:
        return 1e5 if open_ends == 2 else (1e2 if open_ends == 1 else 0.0)
    if length == 2:
        return 1e3 if open_ends == 2 else (10.0 if open_ends == 1 else 0.0)
    return 1.0


def board_threat(state: GameState, color: int) -> float:
    """某一方的全盘威胁分（连续子 + 开放端，简化版棋型评估）。"""
    board = state.board
    total = 0.0
    for line in LINES:
        vals = [int(board[i // N, i % N]) for i in line]
        L = len(vals)
        i = 0
        while i < L:
            if vals[i] != color:
                i += 1
                continue
            j = i
            while j < L and vals[j] == color:
                j += 1
            length = j - i
            left_open = 1 if (i > 0 and vals[i - 1] == 0) else 0
            right_open = 1 if (j < L and vals[j] == 0) else 0
            total += _run_value(length, left_open + right_open)
            i = j
    return total


def potential(state: GameState, player: int) -> float:
    """势函数 Φ(s, player) ∈ [-1, 1]。"""
    diff = board_threat(state, player) - board_threat(state, -player)
    return math.tanh(diff / 20000.0)


class _BoardShim:
    """给 board_threat 用的轻量棋盘视图（只需 board 与 n）。"""

    __slots__ = ("board", "n")

    def __init__(self, board, n: int = 15) -> None:
        self.board = board
        self.n = n


def potential_from_features(feats) -> float:
    """由 4 通道输入反推棋盘并计算势函数（用于价值蒸馏）。"""
    import numpy as np

    player = 1 if float(feats[3, 0, 0]) > 0.5 else -1
    board = np.zeros((N, N), dtype=np.int8)
    f = np.asarray(feats)
    board[f[0] > 0.5] = player
    board[f[1] > 0.5] = -player
    return potential(_BoardShim(board, N), player)


def shaped_reward(phi_before: float, phi_after: float, gamma: float, eta: float) -> float:
    return eta * (gamma * phi_after - phi_before)
