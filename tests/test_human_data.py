import numpy as np

from gomoku_ai.game import BLACK, WHITE, GameState
from gomoku_ai.human_data import (
    GameRecord,
    HumanDataset,
    parse_sgf,
    record_to_samples,
    records_to_dataset,
    transform_rc,
    transform_state,
    validate_record,
)


def test_parse_sgf_and_infer_winner():
    sgf = "(;GM[1]FF[4]SZ[15];B[hh];W[hi];B[gh];W[ii];B[fh];W[ji];B[eh];W[ki];B[dh])"
    recs = parse_sgf(sgf, n=15)
    assert len(recs) == 1
    rec = recs[0]
    assert len(rec.moves) == 9
    assert rec.winner == BLACK  # 黑 (7,3..7) 五连
    validate_record(rec, 15)


def test_record_json_roundtrip():
    rec = GameRecord([7 * 15 + 7, 7 * 15 + 8, 8 * 15 + 8], BLACK)
    d = rec.to_dict(15)
    assert d["moves"][0] == [7, 7]
    assert d["winner"] == "B"
    rec2 = GameRecord.from_dict(d, 15)
    assert rec2.moves == rec.moves and rec2.winner == rec.winner


def test_record_to_samples():
    rec = GameRecord([7 * 15 + 7, 7 * 15 + 8, 8 * 15 + 8], BLACK)
    samples = record_to_samples(rec, 15, 5, augment=False)
    assert len(samples) == 3
    for feats, pol, z in samples:
        assert feats.shape == (4, 15, 15)
        assert pol.shape == (225,)
        assert abs(float(pol.sum()) - 1.0) < 1e-6
        assert z in (-1.0, 1.0)


def test_augmentation_and_symmetry():
    # 直接用状态变换验证 8 重对称的一致性
    state = np.zeros((4, 15, 15), np.float32)
    state[0, 2, 3] = 1.0  # 行 2 列 3
    for k in range(8):
        out = transform_state(state, 15, k)
        r, c = transform_rc(2, 3, 15, k)
        assert out[0, r, c] == 1.0
        assert int(out[0].sum()) == 1

    # 一局两手的棋谱，增广后样本数 = 手数 × 8，且状态与策略按同一对称变换
    rec = GameRecord([7 * 15 + 7, 7 * 15 + 8], BLACK)
    samples = record_to_samples(rec, 15, 5, augment=True)
    assert len(samples) == 2 * 8
    second = samples[8:]
    for k in range(8):
        feats, pol, _ = second[k]
        sr, sc = transform_rc(7, 7, 15, k)
        pr, pc = transform_rc(7, 8, 15, k)
        assert feats[0, sr, sc] + feats[1, sr, sc] == 1.0
        assert int(np.argmax(pol)) == pr * 15 + pc


def test_transform_rc_bijection():
    seen = set()
    for k in range(8):
        seen.add(transform_rc(2, 3, 15, k))
    assert len(seen) == 8
    assert transform_rc(2, 3, 15, 0) == (2, 3)


def test_validate_rejects_duplicate():
    import pytest
    rec = GameRecord([0, 0], BLACK)
    with pytest.raises(ValueError):
        validate_record(rec, 15)


def test_dataset_save_load(tmp_path=None):
    import os
    states = np.zeros((2, 4, 15, 15), np.float32)
    pols = np.zeros((2, 225), np.float32)
    vals = np.zeros((2, 1), np.float32)
    ds = HumanDataset(states, pols, vals)
    path = os.path.join(os.path.dirname(__file__), "_tmp_hd.npz")
    try:
        ds.save(path)
        ds2 = HumanDataset.load(path)
        assert len(ds2) == 2
    finally:
        if os.path.exists(path):
            os.remove(path)


def test_records_to_dataset():
    rec1 = GameRecord([7 * 15 + 7, 7 * 15 + 8], BLACK)
    rec2 = GameRecord([6 * 15 + 6, 6 * 15 + 7], WHITE)
    ds = records_to_dataset([rec1, rec2], 15, 5, augment=False)
    assert len(ds) == 4
    assert ds.states.shape == (4, 4, 15, 15)
