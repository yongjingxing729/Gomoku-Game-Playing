"""本地对局模型：人机 / 真人共用，不依赖 Tkinter，便于单元测试。

- ``mode="pvp"``：两名真人轮流落子。
- ``mode="pve"``：人类执 ``human_color``（默认黑），另一方由 ``ai`` 提供走子。
"""

from __future__ import annotations

from typing import Optional, Tuple

from .board import Board
from .constants import BLACK, BLACK_NAME, BOARD_SIZE, WHITE, WHITE_NAME


class LocalGame:
    def __init__(self, mode: str = "pvp", human_color: int = BLACK,
                 ai=None, player1_color: int = BLACK) -> None:
        if mode not in ("pvp", "pve"):
            raise ValueError("mode 只能是 'pvp' 或 'pve'")
        self.mode = mode
        self.human_color = human_color
        self.ai = ai
        self.player1_color = player1_color
        self.reset()

    # ------------------------------------------------------------------ 状态
    def reset(self) -> None:
        self.board = Board()
        self.winner: Optional[int] = None   # None=进行中，1/-1=胜方，0=和棋
        self.win_line = None
        self.last_move = None

    @property
    def current_player(self) -> int:
        return self.board.side_to_move

    @property
    def is_over(self) -> bool:
        return self.winner is not None

    @property
    def human_turn(self) -> bool:
        return self.mode == "pvp" or self.current_player == self.human_color

    @property
    def move_count(self) -> int:
        return self.board.move_count

    # ------------------------------------------------------------------ 落子
    def place(self, row: int, col: int) -> bool:
        if self.is_over:
            return False
        if not (0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE):
            return False
        if self.board.get(row, col) != 0:
            return False
        color = self.current_player
        self.board.place(row, col, color)
        self.last_move = (row, col)
        line = self.board.winning_line(row, col)
        if line:
            self.winner = color
            self.win_line = line
        elif self.board.is_full():
            self.winner = 0
        return True

    def undo(self) -> bool:
        """悔棋：人机模式撤销「AI + 人类」两手，真人模式撤销一手。"""
        if self.is_over or self.board.move_count == 0:
            return False
        steps = 1
        if self.mode == "pve" and self.board.move_count >= 2:
            steps = 2
        for _ in range(min(steps, self.board.move_count)):
            self.board.undo()
        self.winner = None
        self.win_line = None
        hist = self.board.history
        self.last_move = (hist[-1][0], hist[-1][1]) if hist else None
        return True

    # ------------------------------------------------------------------ AI
    def ai_move(self) -> Optional[Tuple[int, int]]:
        """轮到 AI 时走一步，返回 (row, col)；否则返回 None。"""
        if self.mode != "pve" or self.is_over or self.ai is None:
            return None
        if self.current_player == self.human_color:
            return None
        color_name = BLACK_NAME if self.current_player == BLACK else WHITE_NAME
        x, y = self.ai.choose(self.board.to_string(), color_name, time_ms=2000)
        if not self.place(y, x):
            return None
        return (y, x)

    # ------------------------------------------------------------------ 文案
    def roles_text(self) -> str:
        if self.mode == "pve":
            you = "黑" if self.human_color == BLACK else "白"
            ai = "白" if self.human_color == BLACK else "黑"
            return f"你：{you}　·　AI：{ai}"
        p1 = "黑" if self.player1_color == BLACK else "白"
        p2 = "白" if self.player1_color == BLACK else "黑"
        return f"玩家1：{p1}　·　玩家2：{p2}"

    def status_text(self) -> str:
        if self.winner == 0:
            return "和棋"
        if self.winner is not None:
            return "黑方获胜" if self.winner == BLACK else "白方获胜"
        if self.mode == "pve":
            mine = "黑" if self.human_color == BLACK else "白"
            if self.current_player == self.human_color:
                return f"轮到你落子（{mine}）"
            return "AI 思考中…"
        who = "玩家1" if self.current_player == self.player1_color else "玩家2"
        color = "黑" if self.current_player == BLACK else "白"
        return f"{who} 落子（{color}）"

    def winner_text(self) -> str:
        if self.winner is None:
            return ""
        if self.winner == 0:
            return "和棋"
        if self.mode == "pve":
            return "你赢了！" if self.winner == self.human_color else "AI 赢了"
        return "玩家1 获胜！" if self.winner == self.player1_color else "玩家2 获胜！"
