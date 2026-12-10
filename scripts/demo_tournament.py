"""一键演示：主控 + 强化学习 AI + 基准机器人 循环赛。

用法：
    python scripts/demo_tournament.py [--model models/current.npz]
        [--ai 1 --greedy 1 --random 0] [--games-per-pair 2]
        [--main-time-ms 1800000 --max-move-time-ms 180000 --byo-yomi-ms 20000]

会启动一个 GomokuServer，spawn 指定的本地选手（含 gomoku_ai 客户端），
跑完整循环赛并打印积分榜。可用作端到端联调。
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

# 使 `python scripts/demo_tournament.py` 也能从仓库根目录导入 gomoku 包。
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gomoku.cli import print_standings
from gomoku.constants import (
    DEFAULT_BYO_YOMI_MS,
    DEFAULT_GAMES_PER_PAIR,
    DEFAULT_HOST,
    DEFAULT_MAIN_TIME_MS,
    DEFAULT_MAX_MOVE_TIME_MS,
    DEFAULT_PORT,
)
from gomoku.game_store import GameStore
from gomoku.server import GomokuServer
from gomoku.tournament import TournamentManager


def spawn_ai(name: str, host: str, port: int, model: str, playouts: int, think_ms: int,
             filters: int, blocks: int) -> subprocess.Popen:
    cmd = [
        sys.executable, "-m", "gomoku_ai.client",
        "--name", name, "--host", host, "--port", str(port),
        "--model", model, "--playouts", str(playouts),
        "--think-time-ms", str(think_ms),
        "--filters", str(filters), "--blocks", str(blocks),
    ]
    return subprocess.Popen(cmd)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="五子棋演示循环赛")
    p.add_argument("--host", default=DEFAULT_HOST)
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--model", default="models/current.npz")
    p.add_argument("--ai", type=int, default=1)
    p.add_argument("--greedy", type=int, default=1)
    p.add_argument("--random", type=int, default=0)
    p.add_argument("--playouts", type=int, default=300)
    p.add_argument("--think-time-ms", type=int, default=2000)
    p.add_argument("--filters", type=int, default=32)
    p.add_argument("--blocks", type=int, default=3)
    p.add_argument("--games-per-pair", type=int, default=DEFAULT_GAMES_PER_PAIR)
    p.add_argument("--main-time-ms", type=int, default=None,
                   help=f"每方主时（毫秒，默认 {DEFAULT_MAIN_TIME_MS} = 30 分钟）")
    p.add_argument("--max-move-time-ms", type=int, default=None,
                   help=f"每步上限（毫秒，默认 {DEFAULT_MAX_MOVE_TIME_MS} = 3 分钟）")
    p.add_argument("--byo-yomi-ms", type=int, default=None,
                   help=f"读秒（毫秒，默认 {DEFAULT_BYO_YOMI_MS} = 20 秒）")
    p.add_argument("--move-time-ms", type=int, default=None,
                   help="[已弃用] 等价于 --max-move-time-ms")
    p.add_argument("--total-time-ms", type=int, default=None,
                   help="[已弃用] 等价于 --main-time-ms")
    p.add_argument("--wait-secs", type=float, default=30.0)
    args = p.parse_args(argv)

    max_move_ms = args.max_move_time_ms
    if max_move_ms is None:
        max_move_ms = (
            args.move_time_ms if args.move_time_ms is not None else DEFAULT_MAX_MOVE_TIME_MS
        )
    main_from_legacy = args.main_time_ms is None and args.total_time_ms is not None
    main_ms = args.main_time_ms
    if main_ms is None:
        main_ms = (
            args.total_time_ms if args.total_time_ms is not None else DEFAULT_MAIN_TIME_MS
        )
    byo_ms = args.byo_yomi_ms if args.byo_yomi_ms is not None else DEFAULT_BYO_YOMI_MS
    if main_from_legacy and main_ms <= 0 and args.byo_yomi_ms is None:
        byo_ms = max_move_ms
    # 参数兜底
    if main_ms < 0:
        main_ms = 0
    if max_move_ms <= 0:
        max_move_ms = DEFAULT_MAX_MOVE_TIME_MS
    if byo_ms <= 0:
        byo_ms = DEFAULT_BYO_YOMI_MS

    server = GomokuServer(args.host, args.port)
    server.start()
    port = server.port
    print(f"[demo] 监听 {args.host}:{port}", flush=True)

    procs = []
    try:
        from gomoku.cli import spawn_bot
        for i in range(args.ai):
            procs.append(spawn_ai(f"AlphaGomoku-{i+1}", args.host, port, args.model,
                                  args.playouts, args.think_time_ms, args.filters, args.blocks))
        for i in range(args.greedy):
            procs.append(spawn_bot("greedy", f"Greedy-{i+1}", args.host, port))
        for i in range(args.random):
            procs.append(spawn_bot("random", f"Random-{i+1}", args.host, port))

        expected = args.ai + args.greedy + args.random
        deadline = time.monotonic() + args.wait_secs
        players = server.get_players()
        while len(players) < expected and time.monotonic() < deadline:
            server.next_event(timeout=0)
            time.sleep(0.1)
            players = server.get_players()

        if len(players) < 2:
            print("[demo] 选手不足 2 名，无法开始")
            return 2

        print(f"[demo] 已连接 {len(players)} 名选手: {[x['name'] for x in players]}", flush=True)
        print(f"[demo] 时限：主时 {main_ms}ms / 每步上限 {max_move_ms}ms / 读秒 {byo_ms}ms", flush=True)
        manager = TournamentManager(
            server,
            players=[x["player_id"] for x in players],
            games_per_pair=args.games_per_pair,
            main_time_ms=main_ms,
            max_move_time_ms=max_move_ms,
            byo_yomi_ms=byo_ms,
            record_store=GameStore(),
        )
        manager.run()

        print("\n===== 最终积分榜 =====")
        print_standings(manager.standings_snapshot())
    finally:
        for proc in procs:
            try:
                proc.terminate()
            except OSError:
                pass
        server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
