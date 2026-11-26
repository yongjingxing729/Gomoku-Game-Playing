import os
import shutil

from gomoku_ai.human_data import GameRecord
from gomoku_ai.replay import ReplayStore, quality_of


def _long_game(moves: int = 20) -> GameRecord:
    # 构造一局长 20 手、互不相连的合法棋谱
    coords = [
        (0, 0), (0, 1), (2, 2), (2, 3), (4, 4), (4, 5), (6, 6), (6, 7),
        (8, 8), (8, 9), (10, 10), (10, 11), (12, 12), (12, 13), (14, 14), (14, 13),
        (1, 0), (3, 2), (5, 4), (7, 6),
    ]
    locs = [y * 15 + x for x, y in coords[:moves]]
    return GameRecord(locs, 1)


def test_quality():
    assert quality_of([0] * 30, 1) > quality_of([0] * 10, 1)
    assert quality_of([0] * 30, 1) > quality_of([0] * 30, 0)


def test_add_save_load():
    d = os.path.join(os.path.dirname(__file__), "_tmp_replay")
    path = os.path.join(d, "best.jsonl")
    try:
        store = ReplayStore(path, top_k=10, min_length=10)
        rec = _long_game(20)
        assert store.add(rec) is True
        assert len(store) == 1
        store.save()

        store2 = ReplayStore(path, top_k=10, min_length=10)
        assert len(store2) == 1
        assert store2.records()[0].moves == rec.moves
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_min_length_rejected():
    d = os.path.join(os.path.dirname(__file__), "_tmp_replay2")
    try:
        store = ReplayStore(os.path.join(d, "b.jsonl"), top_k=10, min_length=10)
        short = GameRecord([7 * 15 + 7], 1)
        assert store.add(short) is False
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_top_k_trim():
    d = os.path.join(os.path.dirname(__file__), "_tmp_replay3")
    try:
        store = ReplayStore(os.path.join(d, "b.jsonl"), top_k=2, min_length=5)
        store.add(_long_game(20))
        store.add(_long_game(18))
        store.add(_long_game(16))
        assert len(store) == 2
        # 质量更高（更长）的保留
        assert sorted(len(g.moves) for g in store.games) == [18, 20]
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_dataset():
    d = os.path.join(os.path.dirname(__file__), "_tmp_replay4")
    try:
        store = ReplayStore(os.path.join(d, "b.jsonl"), top_k=10, min_length=10)
        store.add(_long_game(20))
        ds = store.dataset(augment=False)
        assert len(ds) == 20
        assert ds.states.shape == (20, 4, 15, 15)
    finally:
        shutil.rmtree(d, ignore_errors=True)
