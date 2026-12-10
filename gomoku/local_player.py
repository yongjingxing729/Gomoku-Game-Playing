"""主控内置 AI 选手：不经过真实 Socket，但仍走同一套 `send/recv` 协议接口。

`GomokuServer.send(pid, msg)` 遇到本地选手时直接调用 `LocalAIPlayer.send`；
`turn` 到达时就地计算并往收件箱放一个 `move`，裁判随后 `recv` 取到。
这样内置 AI 与外部 Socket 选手在裁判眼里完全一样，可一起参加循环赛。
"""

from __future__ import annotations

import queue
from typing import Any, Dict, Optional


class LocalAIPlayer:
    def __init__(self, player_id: str, name: str, ai, think_ms: int = 2000) -> None:
        self.player_id = player_id
        self.name = name
        self.ai = ai
        self.think_ms = int(think_ms)
        self.color: Optional[str] = None
        self.connected = True
        self.inbox: "queue.Queue[Dict[str, Any]]" = queue.Queue()

    # ------------------------------------------------------------------ 协议
    def send(self, msg: Dict[str, Any]) -> None:
        mtype = msg.get("type")
        if mtype == "start":
            self.color = msg.get("your_color")
            self._drain()
        elif mtype == "turn":
            try:
                budget = msg.get("your_budget_ms")
                allowed = float(self.think_ms)
                if budget:
                    allowed = min(allowed, max(200.0, float(budget) - 300.0))
                x, y = self.ai.choose(msg["board"], self.color or "black", time_ms=allowed)
                self.inbox.put({"type": "move", "x": int(x), "y": int(y)})
            except Exception:
                # AI 异常：按认输处理，裁判会判对手胜，整场循环赛不受影响。
                self.inbox.put({"type": "resign"})
        elif mtype == "end":
            self.color = None
            self._drain()
        # welcome/ping/error 对本地选手无需处理

    def recv(self, timeout: Optional[float] = None) -> Optional[Dict[str, Any]]:
        try:
            return self.inbox.get(timeout=timeout)
        except queue.Empty:
            return None

    def is_connected(self) -> bool:
        return self.connected

    def close(self) -> None:
        self.connected = False

    def _drain(self) -> None:
        while True:
            try:
                self.inbox.get_nowait()
            except queue.Empty:
                return
