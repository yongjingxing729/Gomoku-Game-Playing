import os
import shutil

from gomoku.game_store import GameStore
from gomoku.referee import MatchResult
from gomoku_ai.human_data import load_jsonl


def _dir():
    return os.path.join(os.path.dirname(__file__), "_tmp_gamestore")


def test_add_and_read():
    d = _dir()
    path = os.path.join(d, "g.jsonl")
    try:
        store = GameStore(path)
        store.add([[7, 7], [7, 8]], "B", black="A", white="B",
                  reason="five", source="test")
        recs = load_jsonl(path, 15)
        assert len(recs) == 1
        assert recs[0].moves == [7 * 15 + 7, 8 * 15 + 7]
        assert recs[0].winner == 1
        assert recs[0].source == "test"
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_add_match_maps_winner():
    d = _dir()
    path = os.path.join(d, "g.jsonl")
    try:
        store = GameStore(path)
        result = MatchResult(
            winner_id="p2",
            reason="five",
            move_count=2,
            moves=[[7, 7, "B"], [7, 8, "W"]],
            black_id="p1",
            white_id="p2",
            winner_color="white",
        )
        store.add_match(result, black_name="A", white_name="B", source="tournament")
        recs = load_jsonl(path, 15)
        assert len(recs) == 1
        assert recs[0].winner == -1  # 白胜
        assert recs[0].moves == [7 * 15 + 7, 8 * 15 + 7]
    finally:
        shutil.rmtree(d, ignore_errors=True)
