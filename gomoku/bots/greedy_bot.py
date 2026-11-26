"""贪心基准机器人：简单启发式。

优先级：能五连就走 → 堵对方四/活四 → 按（进攻 + 防守 + 中心距 + 相邻度）打分选点。

用法：
    python -m gomoku.bots.greedy_bot --name G1 --port 9527
"""

from __future__ import annotations

import argparse
from typing import Any, Optional

from ..board import Board, in_bounds
from ..constants import BOARD_SIZE, DIRECTIONS, EMPTY, NAME_TO_COLOR
from ..rules import opponent
from . import run_agent


def _count_dir(board: Board, r: int, c: int, dr: int, dc: int, color: int) -> int:
    n = 0
    rr, cc = r + dr, c + dc
    while in_bounds(rr, cc) and board.get(rr, cc) == color:
        n += 1
        rr += dr
        cc += dc
    return n


def _line_strength(board: Board, r: int, c: int, color: int) -> int:
    """以 (r,c) 为中心，评估四方向连子强度（简单分值）。"""
    total = 0
    for dr, dc in DIRECTIONS:
        n = 1 + _count_dir(board, r, c, dr, dc, color) + _count_dir(board, r, c, -dr, -dc, color)
        if n >= 5:
            total += 100000
        elif n == 4:
            total += 5000
        elif n == 3:
            total += 500
        elif n == 2:
            total += 50
        else:
            total += 5
    return total


def _evaluate(board: Board, r: int, c: int, my: int, opp: int) -> int:
    """在 (r,c) 落子的启发式打分。"""
    bm = board.clone()
    bm.place(r, c, my)
    attack = _line_strength(bm, r, c, my)

    bo = board.clone()
    bo.place(r, c, opp)
    defend = _line_strength(bo, r, c, opp)

    center = BOARD_SIZE // 2
    center_bonus = (2 * center - (abs(r - center) + abs(c - center))) * 20

    adjacency = 0
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            rr, cc = r + dr, c + dc
            if in_bounds(rr, cc) and board.get(rr, cc) != EMPTY:
                adjacency += 10

    return attack + defend + center_bonus + adjacency


def _winning_move(board: Board, color: int) -> Optional[tuple[int, int]]:
    """返回 color 一步五连的落子；无则 None。"""
    for r, c in board.legal_moves():
        b = board.clone()
        b.place(r, c, color)
        if b.winning_line(r, c):
            return (r, c)
    return None


def choose_move(board: Board, color: str) -> Optional[tuple[int, int]]:
    """给定棋盘与己方颜色，返回 (x, y)；无合法点返回 None。

    这是贪心机器人的核心启发式，独立成函数以便对弈评估复用。
    """
    my = NAME_TO_COLOR[color] if color in NAME_TO_COLOR else NAME_TO_COLOR["black"]
    opp = opponent(my)
    legal = board.legal_moves()
    if not legal:
        return None

    # 1. 自己能赢就赢
    w = _winning_move(board, my)
    if w is not None:
        return (w[1], w[0])
    # 2. 堵对方一步五连
    block = _winning_move(board, opp)
    if block is not None:
        return (block[1], block[0])

    # 3. 打分选点
    best: Optional[tuple[int, int]] = None
    best_score = -1
    for r, c in legal:
        s = _evaluate(board, r, c, my, opp)
        if s > best_score:
            best_score = s
            best = (r, c)
    if best is None:
        return None
    return (best[1], best[0])


def run(host: str, port: int, name: str, seed: Optional[int] = None) -> None:
    """连接主控并按启发式落子。"""

    def on_turn(board: Board, color: str, move_number: int, last_move: Any) -> Optional[tuple[int, int]]:
        return choose_move(board, color)

    run_agent(host, port, name, on_turn)


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="贪心基准机器人")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9527)
    parser.add_argument("--name", default="GreedyBot")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)
    run(args.host, args.port, args.name, args.seed)


if __name__ == "__main__":
    main()
