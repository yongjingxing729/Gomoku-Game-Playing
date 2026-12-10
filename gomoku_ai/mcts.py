"""PUCT 蒙特卡洛树搜索（AlphaZero 风格）。

价值约定：
- 网络价值 / 终局判定都先换算成“当前待走一方”的视角（胜 +1、负 -1、和 0）。
- 回传时逐层取反，使节点的 Q 表示为“该节点父节点的行棋方”视角（即“走这步
  对行棋者的价值”），因此父节点选择子节点时直接取 `child.Q + U` 最大即可。
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from .game import GameState
from .net import PolicyValueNet


class _Node:
    __slots__ = ("parent", "move", "P", "N", "W", "Q", "children")

    def __init__(self, parent: Optional["_Node"], move: Optional[int], P: float) -> None:
        self.parent = parent
        self.move = move
        self.P = P
        self.N = 0
        self.W = 0.0
        self.Q = 0.0
        self.children: Dict[int, "_Node"] = {}


class MCTS:
    def __init__(self, net: PolicyValueNet, c_puct: float = 5.0, n_playout: int = 30,
                 value_fn=None) -> None:
        self.net = net
        self.c_puct = c_puct
        self.n_playout = n_playout
        self.root = _Node(None, None, 1.0)
        # 可选：自定义叶节点价值函数 value_fn(state)（如过程奖励势函数），
        # 用于“网络策略先验 + 启发式价值”的混合搜索。
        self.value_fn = value_fn

    # ------------------------------------------------------------------ 选择
    def _select(self, node: _Node) -> Tuple[int, "_Node"]:
        parent_N_sqrt = math.sqrt(node.N + 1)
        best_move = -1
        best_val = -float("inf")
        best_child = None
        for move, child in node.children.items():
            u = self.c_puct * child.P * parent_N_sqrt / (1.0 + child.N)
            val = child.Q + u
            if val > best_val:
                best_val = val
                best_move = move
                best_child = child
        return best_move, best_child

    # ------------------------------------------------------------------ 模拟
    def _simulate(self, state: GameState, root: _Node) -> None:
        node = root
        while node.children:
            move, node = self._select(node)
            state.move(move)

        # 终局
        end = state.game_end()
        if end != 0:
            # end ∈ {1 黑胜, -1 白胜, 2 和}；此时待走方 = 负方
            leaf_value = 0.0 if end == 2 else float(-end)
            self._backprop(node, -leaf_value)
            return

        # 扩展：网络评估
        probs, value = self.net.policy_value(state.current_state())
        if self.value_fn is not None:
            value = self.value_fn(state)
        avail = state.availables
        for m in avail:
            node.children[m] = _Node(node, m, float(probs[m]))
        self._backprop(node, -float(value))

    def _backprop(self, node: _Node, value: float) -> None:
        v = value
        while node is not None:
            node.N += 1
            node.W += v
            node.Q = node.W / node.N
            v = -v
            node = node.parent

    # ------------------------------------------------------------------ 出招
    def _probs_from_root(self, temperature: float, return_probs: bool):
        moves = list(self.root.children.keys())
        visits = np.array([self.root.children[m].N for m in moves], dtype=np.float64)
        n2 = self.n_actions
        act_probs = np.zeros(n2, dtype=np.float64)
        if not moves:
            return -1, None
        if temperature < 1e-2:
            # 低温 → 近似贪心：取访问次数最多者
            best = moves[int(np.argmax(visits))]
            act_probs[best] = 1.0
            return best, act_probs if return_probs else None
        # 温度采样：用 log-softmax 避免溢出
        logits = np.log(visits + 1e-10) / temperature
        logits -= logits.max()
        e = np.exp(logits)
        v = e / e.sum()
        act_probs[moves] = v
        chosen = moves[int(np.random.choice(len(moves), p=v))]
        return chosen, act_probs if return_probs else None

    def get_action(self, state: GameState, temperature: float = 1e-3,
                   return_probs: bool = False) -> Tuple[int, Optional[np.ndarray]]:
        """返回 (move, act_probs)。act_probs 为 225 维概率（可选）。"""
        n2 = state.n * state.n
        self.n_actions = n2
        if state.game_end() != 0:
            return -1, None
        for _ in range(self.n_playout):
            st = state.copy()
            self._simulate(st, self.root)
        return self._probs_from_root(temperature, return_probs)

    def get_action_budget(self, state: GameState, temperature: float, time_ms: float,
                          return_probs: bool = False) -> Tuple[int, Optional[np.ndarray]]:
        """在 time_ms 毫秒预算内尽量多模拟，并限制在 n_playout 以内。"""
        import time as _time
        n2 = state.n * state.n
        self.n_actions = n2
        if state.game_end() != 0:
            return -1, None
        deadline = _time.monotonic() + time_ms / 1000.0
        sims = 0
        while True:
            st = state.copy()
            self._simulate(st, self.root)
            sims += 1
            if sims >= self.n_playout:
                break
            if _time.monotonic() >= deadline and sims >= 2:
                break
        return self._probs_from_root(temperature, return_probs)

    def get_action_info(self, state: GameState, temperature: float = 1e-3
                        ) -> Tuple[int, Optional[np.ndarray], Optional[np.ndarray]]:
        """返回 (move, visit_probs, q_values)。

        供“过程监督 / 质量奖励”使用：visit_probs 是 MCTS 访问分布（强策略目标），
        q_values 是每个动作的期望价值（从当前行棋方视角，可直接度量“这步棋好不好”）。
        """
        n2 = state.n * state.n
        self.n_actions = n2
        if state.game_end() != 0:
            return -1, None, None
        for _ in range(self.n_playout):
            st = state.copy()
            self._simulate(st, self.root)

        moves = list(self.root.children.keys())
        visits = np.array([self.root.children[m].N for m in moves], dtype=np.float64)
        qs = np.array([self.root.children[m].Q for m in moves], dtype=np.float64)
        act_probs = np.zeros(n2, dtype=np.float64)
        q_values = np.zeros(n2, dtype=np.float64)
        q_values[moves] = qs

        if not moves:
            return -1, None, None
        if temperature < 1e-2:
            best = moves[int(np.argmax(visits))]
            act_probs[best] = 1.0
            return best, act_probs, q_values
        logits = np.log(visits + 1e-10) / temperature
        logits -= logits.max()
        e = np.exp(logits)
        v = e / e.sum()
        act_probs[moves] = v
        chosen = moves[int(np.random.choice(len(moves), p=v))]
        return chosen, act_probs, q_values


class MCTSPlayer:
    """包装 MCTS 供对弈/自对弈使用；每次 get_action 重建树（简单可靠）。"""

    def __init__(self, net: PolicyValueNet, c_puct: float = 5.0, n_playout: int = 30,
                 value_fn=None) -> None:
        self.net = net
        self.c_puct = c_puct
        self.n_playout = n_playout
        self.value_fn = value_fn

    def get_action(self, state: GameState, temperature: float = 1e-3,
                   return_probs: bool = False) -> Tuple[int, Optional[np.ndarray]]:
        mcts = MCTS(self.net, self.c_puct, self.n_playout, value_fn=self.value_fn)
        return mcts.get_action(state, temperature, return_probs)

    def get_action_budget(self, state: GameState, temperature: float, time_ms: float,
                          return_probs: bool = False) -> Tuple[int, Optional[np.ndarray]]:
        mcts = MCTS(self.net, self.c_puct, self.n_playout, value_fn=self.value_fn)
        return mcts.get_action_budget(state, temperature, time_ms, return_probs)

    def get_action_info(self, state: GameState, temperature: float = 1e-3
                        ) -> Tuple[int, Optional[np.ndarray], Optional[np.ndarray]]:
        mcts = MCTS(self.net, self.c_puct, self.n_playout, value_fn=self.value_fn)
        return mcts.get_action_info(state, temperature)
