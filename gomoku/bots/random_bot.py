"""随机基准机器人：合法空位中随机落子。

用法：
    python -m gomoku.bots.random_bot --name R1 --port 9527
"""

from __future__ import annotations

import argparse
import random
from typing import Any, Optional

from ..board import Board
from . import run_agent


def run(host: str, port: int, name: str, seed: Optional[int] = None) -> None:
    """连接主控并随机落子。"""
    rng = random.Random(seed)

    def on_turn(board: Board, color: str, move_number: int, last_move: Any) -> Optional[tuple[int, int]]:
        legal = board.legal_moves()
        if not legal:
            return None  # 认输
        row, col = rng.choice(legal)
        return (col, row)  # x=列, y=行

    run_agent(host, port, name, on_turn)


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="随机基准机器人")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9527)
    parser.add_argument("--name", default="RandomBot")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)
    run(args.host, args.port, args.name, args.seed)


if __name__ == "__main__":
    main()
