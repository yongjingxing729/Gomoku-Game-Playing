"""快速棋盘状态（供 MCTS 与自对弈使用）。

内部约定：
- 棋子：0 空、1 黑（先手）、-1 白。
- 位置：一维索引 loc = row * n + col（row 0..n-1 上→下，col 0..n-1 左→右）。
- 与主控协议坐标一致：x=col，y=row。
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

BLACK = 1
WHITE = -1

# 四个方向 (dr, dc)
_DIRS = ((0, 1), (1, 0), (1, 1), (1, -1))


class GameState:
    def __init__(self, n: int = 15, n_in_row: int = 5) -> None:
        self.n = n
        self.n_in_row = n_in_row
        self.board = np.zeros((n, n), dtype=np.int8)
        self.current_player = BLACK
        self.last_move: Optional[int] = None
        self.availables: List[int] = list(range(n * n))

    # ------------------------------------------------------------------ 基础
    def loc_of(self, row: int, col: int) -> int:
        return row * self.n + col

    def row_col(self, loc: int) -> Tuple[int, int]:
        return divmod(loc, self.n)

    def in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.n and 0 <= col < self.n

    def copy(self) -> "GameState":
        g = GameState(self.n, self.n_in_row)
        g.board = self.board.copy()
        g.current_player = self.current_player
        g.last_move = self.last_move
        g.availables = list(self.availables)
        return g

    # ------------------------------------------------------------------ 落子
    def move(self, loc: int) -> None:
        row, col = divmod(loc, self.n)
        assert self.board[row, col] == 0, "该位置已有棋子"
        self.board[row, col] = self.current_player
        self.last_move = loc
        self.availables.remove(loc)
        self.current_player = -self.current_player

    # ------------------------------------------------------------------ 判胜
    def is_win_at(self, loc: int, player: int) -> bool:
        row, col = divmod(loc, self.n)
        for dr, dc in _DIRS:
            cnt = 1
            r, c = row + dr, col + dc
            while self.in_bounds(r, c) and self.board[r, c] == player:
                cnt += 1
                r += dr
                c += dc
            r, c = row - dr, col - dc
            while self.in_bounds(r, c) and self.board[r, c] == player:
                cnt += 1
                r -= dr
                c -= dc
            if cnt >= self.n_in_row:
                return True
        return False

    def game_end(self) -> int:
        """返回 0=未结束，1=黑胜，-1=白胜，2=和棋（满盘）。"""
        if self.last_move is not None:
            last_player = -self.current_player  # 上一步走的一方
            if self.is_win_at(self.last_move, last_player):
                return last_player
        if not self.availables:
            return 2  # 和棋
        return 0

    # ------------------------------------------------------------------ 特征
    def current_state(self) -> np.ndarray:
        """构造 4 通道输入（当前玩家视角）。

        通道 0：己方棋子；通道 1：对方棋子；通道 2：最后一手位置；
        通道 3：当前玩家指示（黑=全 1，白=全 0）。
        """
        f = np.zeros((4, self.n, self.n), dtype=np.float32)
        cp = self.current_player
        f[0] = (self.board == cp)
        f[1] = (self.board == -cp)
        if self.last_move is not None:
            r, c = divmod(self.last_move, self.n)
            f[2, r, c] = 1.0
        if cp == BLACK:
            f[3] = 1.0
        return f

    # ------------------------------------------------------------------ 协议
    def board_string(self) -> str:
        """转成主控协议 board 字符串（'B' 黑 / 'W' 白）。"""
        rows = []
        for r in range(self.n):
            row = []
            for c in range(self.n):
                v = self.board[r, c]
                row.append("B" if v == BLACK else ("W" if v == WHITE else "."))
            rows.append("".join(row))
        return "/".join(rows)

    @classmethod
    def from_board_string(cls, s: str, n: int = 15) -> "GameState":
        g = cls(n)
        segs = s.split("/")
        for r in range(n):
            for c in range(n):
                ch = segs[r][c]
                if ch == "B":
                    g.board[r, c] = BLACK
                elif ch == "W":
                    g.board[r, c] = WHITE
        g.availables = [i for i in range(n * n) if g.board[i // n, i % n] == 0]
        blacks = int((g.board == BLACK).sum())
        whites = int((g.board == WHITE).sum())
        g.current_player = BLACK if blacks == whites else WHITE
        return g
