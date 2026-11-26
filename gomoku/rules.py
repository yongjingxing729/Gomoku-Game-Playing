"""裁判语义：结果与原因枚举，以及纯函数式判定逻辑。

本模块不涉及任何网络/线程，仅描述“一盘棋从落子到结束”的规则，
便于主控裁判与单元测试共用。
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from .board import Board, in_bounds
from .constants import BLACK, EMPTY, WHITE


class Result(str, Enum):
    WIN = "win"
    DRAW = "draw"
    LOSE = "lose"


class Reason(str, Enum):
    FIVE = "five"               # 五连
    BOARD_FULL = "board_full"   # 满盘和棋
    TIMEOUT = "timeout"         # 超时
    ILLEGAL = "illegal"         # 非法落子
    DISCONNECT = "disconnect"   # 断线
    RESIGN = "resign"           # 认输
    ERROR = "error"             # 协议错误


def opponent(color: int) -> int:
    return WHITE if color == BLACK else BLACK


def is_legal_move(board: Board, row: int, col: int, color: int) -> bool:
    """判断 (row,col) 是否为 color 的合法落子。"""
    if color not in (BLACK, WHITE):
        return False
    if not in_bounds(row, col):
        return False
    if board.get(row, col) != EMPTY:
        return False
    if board.side_to_move != color:
        return False
    return True


def result_after_move(board: Board) -> Optional[tuple[Result, Reason, Optional[int]]]:
    """落子后判定。返回 (result, reason, winner) 或 None（继续）。

    result 从“刚下完的一方”视角给出：五连则 win；满盘则 draw。
    """
    if board.has_winner():
        return Result.WIN, Reason.FIVE, board.history[-1][2]  # 刚下完的一方
    if board.is_full():
        return Result.DRAW, Reason.BOARD_FULL, None
    return None


def color_char(color: int) -> str:
    return "B" if color == BLACK else "W"
