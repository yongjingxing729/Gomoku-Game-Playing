"""测试用的假服务器与脚本化选手策略。

避免真实 Socket 与长等待：`StubServer` 实现 `MatchReferee` / `TournamentManager`
所需的 `send` / `recv` / `is_connected` / `player_name` 接口，`recv` 通过可注入的
`policy` 返回下一条 `move`。
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional

from gomoku.board import Board
from gomoku.constants import EMPTY

# policy(pid, board_str, color_name) -> dict | None
Policy = Callable[[str, str, str], Optional[Dict[str, Any]]]


class StubServer:
    """脚本化选手的假服务器。"""

    def __init__(self, policy: Optional[Policy] = None) -> None:
        self.policy = policy
        self.sent: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.connected: set[str] = set()
        self.colors: Dict[str, str] = {}

    def add_player(self, pid: str) -> None:
        self.connected.add(pid)

    def send(self, pid: str, msg: Dict[str, Any]) -> None:
        self.sent[pid].append(msg)
        if msg.get("type") == "start":
            self.colors[pid] = msg["your_color"]

    def recv(self, pid: str, timeout: Optional[float] = None) -> Optional[Dict[str, Any]]:
        # 取最近一次发给该选手的 turn，据此生成应答。
        for m in reversed(self.sent[pid]):
            if m.get("type") == "turn":
                if self.policy is not None:
                    return self.policy(pid, m["board"], self.colors.get(pid))
                return None
        return None

    def is_connected(self, pid: str) -> bool:
        return pid in self.connected

    def player_name(self, pid: str) -> str:
        return pid

    def disconnect(self, pid: str) -> None:
        self.connected.discard(pid)


def black_wins_policy(pid: str, board_str: str, color: str) -> Optional[Dict[str, Any]]:
    """黑方在第 0 行连五，白方在第 1 行落子（不阻挡），保证黑胜。"""
    b = Board.from_string(board_str)
    row = 0 if color == "black" else 1
    for col in range(15):
        if b.get(row, col) == EMPTY:
            return {"type": "move", "x": col, "y": row}
    return None
