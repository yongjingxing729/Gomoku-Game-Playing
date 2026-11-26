"""象棋钟：主时（main time）+ 每步上限 + 读秒（byo-yomi）。

语义（与 docs/PROTOCOL.md「时限与读秒」一致）：

- 每位选手各有一份**主时**；每步最多可用
  `allowed_ms = min(max_move_time_ms, 剩余主时)`。
- 主时被扣到 0 后进入**读秒**：此后每步最多 `byo_yomi_ms`（默认 20s）。
- 主时或用读秒内仍超时 → 判负（由裁判处理）。

线程安全：GUI/裁判可能在不同线程读取，内部用 `threading.RLock` 保护。
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Any, Dict

# 网络/测量宽限：裁判 recv 等待 `allowed + GRACE_MS`，以便超时后仍能收到
# 迟到的应答并给双方发送规范的 `end`；是否判超时仍以 elapsed 与 allowed 比较为准。
GRACE_MS = 250

# 计时容差：吸收浮点误差、收发与测量抖动（避免“恰好用满 allowed”被误判超时）。
TOLERANCE_MS = 20.0


@dataclass
class _PlayerClock:
    """单个选手的时钟状态。"""

    main_ms: float
    byo_yomi: bool


class ChessClock:
    """主时 + 读秒计时器。"""

    def __init__(self, main_time_ms: int, max_move_time_ms: int, byo_yomi_ms: int) -> None:
        if main_time_ms < 0:
            raise ValueError("main_time_ms 不能为负")
        if max_move_time_ms <= 0:
            raise ValueError("max_move_time_ms 必须为正")
        if byo_yomi_ms <= 0:
            raise ValueError("byo_yomi_ms 必须为正")
        self.main_time_ms = int(main_time_ms)
        self.max_move_time_ms = int(max_move_time_ms)
        self.byo_yomi_ms = int(byo_yomi_ms)
        self._lock = threading.RLock()
        self._players: Dict[str, _PlayerClock] = {}

    # ------------------------------------------------------------------ 基础
    def add_player(self, player_id: str) -> None:
        """显式初始化选手时钟（幂等）。"""
        with self._lock:
            self._ensure(player_id)

    def _ensure(self, player_id: str) -> _PlayerClock:
        state = self._players.get(player_id)
        if state is None:
            state = _PlayerClock(
                main_ms=float(self.main_time_ms),
                byo_yomi=self.main_time_ms <= 0,
            )
            self._players[player_id] = state
        return state

    def _allowed_locked(self, state: _PlayerClock) -> int:
        if state.byo_yomi or state.main_ms <= 0:
            return self.byo_yomi_ms
        return max(1, min(self.max_move_time_ms, int(math.ceil(state.main_ms))))

    # ------------------------------------------------------------------ 查询
    def allowed_ms(self, player_id: str) -> int:
        """本步最多可用毫秒。"""
        with self._lock:
            return self._allowed_locked(self._ensure(player_id))

    def remaining_main_ms(self, player_id: str) -> int:
        """剩余主时毫秒（读秒中为 0）。"""
        with self._lock:
            state = self._ensure(player_id)
            return max(0, int(round(state.main_ms)))

    def in_byo_yomi(self, player_id: str) -> bool:
        with self._lock:
            return self._ensure(player_id).byo_yomi

    def snapshot(self, player_id: str) -> Dict[str, Any]:
        """返回可直接放进协议/事件的快照。"""
        with self._lock:
            state = self._ensure(player_id)
            return {
                "main_remaining_ms": max(0, int(round(state.main_ms))),
                "byo_yomi": state.byo_yomi,
                "allowed_ms": self._allowed_locked(state),
            }

    # ------------------------------------------------------------------ 扣时
    def charge(self, player_id: str, elapsed_ms: float) -> str:
        """扣除本步耗时并判定。

        返回：
        - ``"ok"``：正常；
        - ``"byo_yomi"``：本步把主时耗到 0，进入读秒（本步仍合法）；
        - ``"timeout"``：本步超过允许时间，判负。

        比较时允许 ``TOLERANCE_MS`` 的测量容差，避免“恰好用满 allowed”被误判。
        """
        elapsed = max(0.0, float(elapsed_ms))
        with self._lock:
            state = self._ensure(player_id)

            # 读秒阶段：每步上限固定为 byo_yomi_ms
            if state.byo_yomi or state.main_ms <= 0:
                if elapsed > self.byo_yomi_ms + TOLERANCE_MS:
                    return "timeout"
                return "ok"

            allowed = self._allowed_locked(state)
            if elapsed > allowed + TOLERANCE_MS:
                return "timeout"

            state.main_ms -= elapsed
            if state.main_ms <= 0:
                state.main_ms = 0.0
                state.byo_yomi = True
                return "byo_yomi"
            return "ok"
