"""ChessClock（主时 + 读秒）单元测试。"""

from __future__ import annotations

import pytest

from gomoku.clock import TOLERANCE_MS, ChessClock


def test_allowed_capped_by_max_move():
    clock = ChessClock(1_800_000, 180_000, 20_000)
    assert clock.allowed_ms("B") == 180_000


def test_allowed_limited_by_remaining_main():
    clock = ChessClock(10_000, 180_000, 20_000)
    assert clock.allowed_ms("B") == 10_000


def test_charge_reduces_main():
    clock = ChessClock(100_000, 180_000, 20_000)
    assert clock.charge("B", 30_000) == "ok"
    assert clock.remaining_main_ms("B") == 70_000
    assert not clock.in_byo_yomi("B")


def test_main_exhausted_enters_byo_yomi():
    clock = ChessClock(5_000, 180_000, 20_000)
    assert clock.charge("B", 5_000) == "byo_yomi"
    assert clock.remaining_main_ms("B") == 0
    assert clock.in_byo_yomi("B")
    assert clock.allowed_ms("B") == 20_000


def test_byo_yomi_within_limit_ok():
    clock = ChessClock(0, 180_000, 20_000)  # 主时 0：直接读秒
    assert clock.in_byo_yomi("B")
    assert clock.charge("B", 20_000) == "ok"


def test_byo_yomi_timeout():
    clock = ChessClock(0, 180_000, 20_000)
    assert clock.charge("B", 20_001) == "ok"  # 容差内
    assert clock.charge("B", 20_000 + TOLERANCE_MS + 1) == "timeout"


def test_elapsed_over_allowed_times_out():
    clock = ChessClock(100_000, 10_000, 20_000)
    assert clock.allowed_ms("B") == 10_000
    assert clock.charge("B", 10_000 + TOLERANCE_MS + 1) == "timeout"


def test_players_have_independent_clocks():
    clock = ChessClock(100_000, 180_000, 20_000)
    clock.charge("B", 40_000)
    assert clock.remaining_main_ms("B") == 60_000
    assert clock.remaining_main_ms("W") == 100_000


def test_snapshot_fields():
    clock = ChessClock(100_000, 180_000, 20_000)
    clock.add_player("B")
    assert clock.snapshot("B") == {
        "main_remaining_ms": 100_000,
        "byo_yomi": False,
        "allowed_ms": 100_000,
    }


def test_invalid_parameters():
    with pytest.raises(ValueError):
        ChessClock(-1, 180_000, 20_000)
    with pytest.raises(ValueError):
        ChessClock(1_000, 0, 20_000)
    with pytest.raises(ValueError):
        ChessClock(1_000, 180_000, 0)
