"""循环赛测试：3 个脚本化选手的积分正确、赛程与排序合理。"""

from __future__ import annotations

from gomoku.tournament import RoundRobin, TournamentManager
from _stubs import StubServer, black_wins_policy


def test_round_robin_schedule_complete():
    rr = RoundRobin(["A", "B", "C"], games_per_pair=2)
    schedule = rr.schedule()
    # 3 人 2 局/对 = 6 局，且每对恰好 2 局、先后手各一次
    assert len(schedule) == 6
    pairs = {}
    for black, white in schedule:
        key = frozenset((black, white))
        pairs[key] = pairs.get(key, 0) + 1
    assert set(pairs.values()) == {2}
    # 每对交换先后手
    for black, white in schedule:
        assert (white, black) in schedule


def test_odd_players_round_robin():
    rr = RoundRobin(["A", "B", "C"], games_per_pair=1)
    schedule = rr.schedule()
    assert len(schedule) == 3  # 3 对，每对 1 局


def test_tournament_scores_correct():
    server = StubServer(black_wins_policy)
    for p in ("A", "B", "C"):
        server.add_player(p)

    # 黑胜策略：每局黑方得 1 分。用同一赛程计算期望积分。
    schedule = RoundRobin(["A", "B", "C"], games_per_pair=1).schedule()
    expected = {"A": 0.0, "B": 0.0, "C": 0.0}
    for black, _ in schedule:
        expected[black] += 1.0

    manager = TournamentManager(server, players=["A", "B", "C"], games_per_pair=1, move_time_ms=1000, total_time_ms=0)
    manager.run()

    for p in ("A", "B", "C"):
        assert manager.standings[p]["score"] == expected[p], p

    # 每局 1 分，总积分 = 总局数 = 3
    assert sum(s["score"] for s in manager.standings.values()) == 3.0

    # 积分榜按积分降序
    snap = manager.standings_snapshot()
    scores = [row["score"] for row in snap]
    assert scores == sorted(scores, reverse=True)
    # 每人都打了 2 局
    assert all(manager.standings[p]["games"] == 2 for p in ("A", "B", "C"))


def test_tournament_emits_clock_events():
    server = StubServer(black_wins_policy)
    for p in ("A", "B"):
        server.add_player(p)

    manager = TournamentManager(
        server,
        players=["A", "B"],
        games_per_pair=1,
        main_time_ms=60_000,
        max_move_time_ms=5_000,
        byo_yomi_ms=1_000,
    )
    manager.run()

    events = []
    while True:
        ev = manager.next_event(timeout=0)
        if ev is None:
            break
        events.append(ev)

    clock_events = [data for kind, data in events if kind == "clock"]
    assert clock_events, "循环赛应发出 clock 事件"
    first = clock_events[0]
    assert set(first["black"]) == {"main_remaining_ms", "byo_yomi", "allowed_ms"}
    assert first["turn"] in ("black", "white")
    assert first["black"]["main_remaining_ms"] == 60_000
    assert first["black"]["allowed_ms"] == 5_000
