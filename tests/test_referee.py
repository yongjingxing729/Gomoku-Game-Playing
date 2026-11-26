"""MatchReferee 的单元测试：用脚本化选手跑完整一局，验证五连/非法/超时/断线/读秒。"""

from __future__ import annotations

from gomoku.board import Board
from gomoku.constants import EMPTY
from gomoku.referee import MatchReferee
from _stubs import StubServer, black_wins_policy


def _server_with(policy, players=("B", "W")):
    server = StubServer(policy)
    for p in players:
        server.add_player(p)
    return server


def first_empty_policy(pid, board_str, color):
    """按行优先落第一个空位，保证对局不会过早结束。"""
    b = Board.from_string(board_str)
    for r in range(15):
        for c in range(15):
            if b.get(r, c) == EMPTY:
                return {"type": "move", "x": c, "y": r}
    return None


class _FakeMonotonic:
    """可控单调时钟：每两步调用代表一个 turn 的 t0 / t1。"""

    def __init__(self, elapseds_ms):
        self._t = 0.0
        self._i = 0
        self._move = 0
        self._elapseds = list(elapseds_ms)

    def __call__(self):
        if self._i % 2 == 0:
            self._i += 1
            return self._t
        dt = self._elapseds[self._move] / 1000.0
        self._move += 1
        self._i += 1
        self._t += dt
        return self._t


def test_five_in_a_row_black_wins():
    server = _server_with(black_wins_policy)
    referee = MatchReferee(server)
    result = referee.run("g-1", "B", "W", move_time_ms=1000, total_time_ms=0)

    assert result.winner_id == "B"
    assert result.reason == "five"
    assert result.move_count == 9
    assert result.winner_color == "black"
    # 棋谱：x=列, y=行；黑最后落在 (0,4)
    assert result.moves[-1] == [4, 0, "B"]
    # 双方都收到了 end
    sent = server.sent
    assert sent["B"][-1]["type"] == "end"
    assert sent["W"][-1]["type"] == "end"
    assert sent["B"][-1]["result"] == "win"
    assert sent["W"][-1]["result"] == "lose"


def test_illegal_move_loses():
    # 黑先手落 (7,7)，白跟着落 (7,7) 已占用 → 白非法判负。
    def illegal_policy(pid, board_str, color):
        return {"type": "move", "x": 7, "y": 7}

    server = _server_with(illegal_policy)
    referee = MatchReferee(server)
    result = referee.run("g-2", "B", "W", move_time_ms=1000, total_time_ms=0)

    assert result.winner_id == "B"
    assert result.reason == "illegal"
    assert result.move_count == 1  # 只有黑那手合法


def test_timeout_loses():
    server = _server_with(None)  # 无策略 → recv 返回 None
    referee = MatchReferee(server)
    result = referee.run("g-3", "B", "W", move_time_ms=50, total_time_ms=0)

    assert result.winner_id == "W"
    assert result.reason == "timeout"
    assert result.move_count == 0


def test_disconnect_loses():
    def drop_policy(pid, board_str, color):
        if pid == "B":
            server.disconnect("B")
        return None

    server = _server_with(drop_policy)
    referee = MatchReferee(server)
    result = referee.run("g-4", "B", "W", move_time_ms=1000, total_time_ms=0)

    assert result.winner_id == "W"
    assert result.reason == "disconnect"


def test_start_and_turn_time_control_fields():
    server = _server_with(black_wins_policy)
    referee = MatchReferee(server)
    result = referee.run(
        "g-t",
        "B",
        "W",
        main_time_ms=60_000,
        max_move_time_ms=5_000,
        byo_yomi_ms=1_000,
    )

    assert result.reason == "five"
    start = server.sent["B"][0]
    assert start["type"] == "start"
    assert start["time_control"] == {
        "main_time_ms": 60_000,
        "max_move_time_ms": 5_000,
        "byo_yomi_ms": 1_000,
    }
    # 旧字段仍保留
    assert start["move_time_ms"] == 5_000
    assert start["total_time_ms"] == 60_000

    first_turn = server.sent["B"][1]
    assert first_turn["type"] == "turn"
    assert first_turn["your_time_ms"] == 60_000
    assert first_turn["your_budget_ms"] == 5_000
    assert first_turn["byo_yomi"] is False


def test_byo_yomi_transition_then_timeout(monkeypatch):
    import gomoku.referee as referee_mod

    # 7 手耗时：黑/白前几手各 90ms，第 5/6 手各 20ms 用尽主时，第 7 手 150ms 读秒超时。
    fake = _FakeMonotonic([90, 90, 90, 90, 20, 20, 150])
    monkeypatch.setattr(referee_mod.time, "monotonic", fake)

    server = _server_with(first_empty_policy)
    referee = MatchReferee(server)
    result = referee.run(
        "g-b",
        "B",
        "W",
        main_time_ms=200,
        max_move_time_ms=100,
        byo_yomi_ms=100,
    )

    assert result.winner_id == "W"
    assert result.reason == "timeout"
    assert result.move_count == 6  # 第 7 手超时，未落子

    black_turns = [m for m in server.sent["B"] if m["type"] == "turn"]
    assert len(black_turns) == 4
    # 第 5 手（black_turns[2]）仍在主时；第 7 手（black_turns[3]）已读秒
    assert black_turns[2]["byo_yomi"] is False
    assert black_turns[3]["byo_yomi"] is True
    assert black_turns[3]["your_time_ms"] == 0
    assert black_turns[3]["your_budget_ms"] == 100
