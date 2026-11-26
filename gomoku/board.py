"""棋盘与规则的核心数据结构（权威实现，供裁判/协议/测试共用）。

坐标约定：`(row, col)`，row 0..14 自上而下，col 0..14 自左向右。
协议坐标 `x`=col，`y`=row。
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Tuple

from .constants import (
    BLACK,
    BOARD_SIZE,
    CELL_COUNT,
    CHAR_EMPTY,
    CHAR_TO_COLOR,
    COLOR_TO_CHAR,
    DIRECTIONS,
    EMPTY,
    WHITE,
    WIN_LENGTH,
)

Cell = Tuple[int, int]  # (row, col)


def in_bounds(row: int, col: int) -> bool:
    return 0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE


def idx_of(row: int, col: int) -> int:
    return row * BOARD_SIZE + col


class Board:
    """15×15 棋盘状态 + 落子历史 + 五连判定。"""

    def __init__(self, cells: Optional[List[int]] = None) -> None:
        if cells is None:
            self._cells: List[int] = [EMPTY] * CELL_COUNT
        else:
            assert len(cells) == CELL_COUNT
            self._cells = list(cells)
        self._history: List[Tuple[int, int, int]] = []  # (row, col, color)

    # ------------------------------------------------------------------ 基础
    @property
    def cells(self) -> List[int]:
        return self._cells

    @property
    def history(self) -> List[Tuple[int, int, int]]:
        return list(self._history)

    @property
    def move_count(self) -> int:
        return len(self._history)

    @property
    def side_to_move(self) -> int:
        """下一步该谁走：黑先。"""
        return BLACK if len(self._history) % 2 == 0 else WHITE

    def get(self, row: int, col: int) -> int:
        return self._cells[idx_of(row, col)]

    def is_empty(self, row: int, col: int) -> bool:
        return in_bounds(row, col) and self._cells[idx_of(row, col)] == EMPTY

    def is_full(self) -> bool:
        return EMPTY not in self._cells

    def legal_moves(self) -> List[Cell]:
        return [
            (i // BOARD_SIZE, i % BOARD_SIZE)
            for i, v in enumerate(self._cells)
            if v == EMPTY
        ]

    # ------------------------------------------------------------------ 落子
    def place(self, row: int, col: int, color: Optional[int] = None) -> None:
        if not in_bounds(row, col):
            raise ValueError(f"坐标越界: ({row}, {col})")
        if self._cells[idx_of(row, col)] != EMPTY:
            raise ValueError(f"该位置已有棋子: ({row}, {col})")
        if color is None:
            color = self.side_to_move
        if color not in (BLACK, WHITE):
            raise ValueError(f"非法棋子颜色: {color}")
        self._cells[idx_of(row, col)] = color
        self._history.append((row, col, color))

    def undo(self) -> None:
        row, col, _ = self._history.pop()
        self._cells[idx_of(row, col)] = EMPTY

    # ------------------------------------------------------------------ 五连
    def winning_line(self, row: int, col: int) -> Optional[List[Cell]]:
        """若 (row,col) 处的棋子构成五连，返回该五连的 5 个坐标；否则 None。"""
        color = self._cells[idx_of(row, col)]
        if color == EMPTY:
            return None
        for dr, dc in DIRECTIONS:
            line = [(row, col)]
            # 正方向延伸
            r, c = row + dr, col + dc
            while in_bounds(r, c) and self._cells[idx_of(r, c)] == color:
                line.append((r, c))
                r += dr
                c += dc
            # 反方向延伸
            r, c = row - dr, col - dc
            while in_bounds(r, c) and self._cells[idx_of(r, c)] == color:
                line.insert(0, (r, c))
                r -= dr
                c -= dc
            if len(line) >= WIN_LENGTH:
                return line
        return None

    def has_winner(self) -> Optional[int]:
        """返回胜方颜色（黑/白），无则 None。"""
        if not self._history:
            return None
        row, col, color = self._history[-1]
        return color if self.winning_line(row, col) else None

    # ------------------------------------------------------------------ 序列化
    def to_string(self) -> str:
        rows = []
        for r in range(BOARD_SIZE):
            rows.append(
                "".join(COLOR_TO_CHAR[self._cells[r * BOARD_SIZE + c]] for c in range(BOARD_SIZE))
            )
        return "/".join(rows)

    @classmethod
    def from_string(cls, s: str) -> "Board":
        segs = s.split("/")
        if len(segs) != BOARD_SIZE:
            raise ValueError(f"board 字符串应为 15 段，实际 {len(segs)} 段")
        cells: List[int] = []
        for seg in segs:
            if len(seg) != BOARD_SIZE:
                raise ValueError(f"每段应为 15 字符，实际 {len(seg)}")
            for ch in seg:
                if ch not in CHAR_TO_COLOR:
                    raise ValueError(f"非法棋盘字符: {ch!r}")
                cells.append(CHAR_TO_COLOR[ch])
        board = cls(cells)
        # 黑先白后交替。盘面字符串未编码落子顺序，故按扫描序重建一条
        # 合法的交替历史，使 move_count / side_to_move 与子数一致。
        black = [(i // BOARD_SIZE, i % BOARD_SIZE) for i, v in enumerate(cells) if v == BLACK]
        white = [(i // BOARD_SIZE, i % BOARD_SIZE) for i, v in enumerate(cells) if v == WHITE]
        history: List[Tuple[int, int, int]] = []
        bi = wi = 0
        turn = BLACK
        while bi < len(black) or wi < len(white):
            if turn == BLACK and bi < len(black):
                history.append((black[bi][0], black[bi][1], BLACK))
                bi += 1
            elif turn == WHITE and wi < len(white):
                history.append((white[wi][0], white[wi][1], WHITE))
                wi += 1
            else:
                # 子数不平衡（黑-白应为 0 或 1），补一条空历史仅保证长度
                history.append((0, 0, turn))
            turn = WHITE if turn == BLACK else BLACK
        board._history = history
        return board

    # ------------------------------------------------------------------ 其它
    def clone(self) -> "Board":
        b = Board(self._cells)
        b._history = list(self._history)
        return b

    def __repr__(self) -> str:
        return f"<Board moves={self.move_count} side={self.side_to_move}>"
