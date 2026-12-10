"""无界面循环赛入口。

启动 server，可选 spawn 本机随机/贪心 bot，等待选手接入，跑循环赛并打印积分榜。

示例：
    python run_tournament.py --spawn-random 1 --spawn-greedy 1 --games-per-pair 2 \
        --main-time-ms 1800000 --max-move-time-ms 180000 --byo-yomi-ms 20000
"""

from __future__ import annotations

import argparse
import time

from gomoku.cli import print_standings, spawn_bot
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="五子棋无界面循环赛")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument(
        "--main-time-ms", type=int, default=None,
        help=f"每方主时（毫秒，默认 {DEFAULT_MAIN_TIME_MS} = 30 分钟）",
    )
    parser.add_argument(
        "--max-move-time-ms", type=int, default=None,
        help=f"每步上限（毫秒，默认 {DEFAULT_MAX_MOVE_TIME_MS} = 3 分钟）",
    )
    parser.add_argument(
        "--byo-yomi-ms", type=int, default=None,
        help=f"读秒（毫秒，默认 {DEFAULT_BYO_YOMI_MS} = 20 秒）",
    )
    parser.add_argument(
        "--move-time-ms", type=int, default=None,
        help="[已弃用] 等价于 --max-move-time-ms",
    )
    parser.add_argument(
        "--total-time-ms", type=int, default=None,
        help="[已弃用] 等价于 --main-time-ms",
    )
    parser.add_argument("--games-per-pair", type=int, default=DEFAULT_GAMES_PER_PAIR)
    parser.add_argument("--spawn-random", type=int, default=0, metavar="N")
    parser.add_argument("--spawn-greedy", type=int, default=0, metavar="N")
    parser.add_argument("--no-builtin-ai", action="store_true",
                        help="不加入主控内置 AI（默认会加入）")
    parser.add_argument("--wait-secs", type=float, default=30.0)
    args = parser.parse_args(argv)

    # 新旧参数兼容：新参数优先，旧参数兜底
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
    # 旧 --total-time-ms 0 表示“不限总时”：用“读秒=每步上限”复现旧语义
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
    print(f"[server] 监听 {args.host}:{port}")

    procs = []
    try:
        builtin_added = False
        if not args.no_builtin_ai:
            try:
                from gomoku_ai.config import Config
                from gomoku_ai.player import GomokuAI

                cfg = Config()
                cfg.play_engine = "search"
                ai = GomokuAI("models/current.npz", cfg)
                server.add_local_player("内置AI", ai, think_ms=2000)
                builtin_added = True
                print("[server] 已加入主控内置 AI")
            except Exception as exc:
                print(f"[warn] 内置 AI 加载失败（{exc}），仅使用外部选手")

        for i in range(args.spawn_random):
            procs.append(spawn_bot("random", f"Random-{i + 1}", args.host, port))
        for i in range(args.spawn_greedy):
            procs.append(spawn_bot("greedy", f"Greedy-{i + 1}", args.host, port))

        expected = args.spawn_random + args.spawn_greedy + (1 if builtin_added else 0)
        deadline = time.monotonic() + args.wait_secs
        players = server.get_players()
        while len(players) < expected and time.monotonic() < deadline:
            # 同时收取事件，保证 player_connected 及时更新（get_players 直接读表即可）。
            server.next_event(timeout=0)
            time.sleep(0.1)
            players = server.get_players()

        if len(players) < 2:
            print("[warn] 选手不足 2 名，无法进行循环赛")
            return 2

        print(f"[server] 已连接 {len(players)} 名选手: {[p['name'] for p in players]}")
        print(f"[server] 时限：主时 {main_ms}ms / 每步上限 {max_move_ms}ms / 读秒 {byo_ms}ms")
        player_ids = [p["player_id"] for p in players]

        manager = TournamentManager(
            server,
            players=player_ids,
            games_per_pair=args.games_per_pair,
            main_time_ms=main_ms,
            max_move_time_ms=max_move_ms,
            byo_yomi_ms=byo_ms,
            record_store=GameStore(),
        )
        manager.run()

        final = manager.standings_snapshot()
        print("\n===== 最终积分榜 =====")
        print_standings(final)
    finally:
        for p in procs:
            try:
                p.terminate()
            except OSError:
                pass
        server.stop()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
