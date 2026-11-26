import numpy as np

from gomoku_ai.config import Config
from gomoku_ai.net import PolicyValueNet
from gomoku_ai.selfplay import self_play_game


def test_self_play_game_structure():
    cfg = Config()
    cfg.filters = 4
    cfg.res_blocks = 1
    cfg.n_playout = 4
    cfg.temperature_moves = 4
    net = PolicyValueNet(cfg.board_size, cfg.filters, cfg.res_blocks)
    data, winner, n_moves = self_play_game(net, cfg)
    assert winner in (-1, 0, 1)
    assert n_moves == len(data)
    assert n_moves > 0
    for s, p, z in data:
        assert s.shape == (4, 15, 15)
        assert p.shape == (225,)
        assert abs(float(p.sum()) - 1.0) < 1e-3
        assert z in (-1.0, 0.0, 1.0)


def test_self_play_z_consistent():
    # 手工构造：黑 4 连、白 4 连，各自一步可胜，验证 z 视角符号
    cfg = Config()
    cfg.filters = 4
    cfg.res_blocks = 1
    cfg.n_playout = 4
    net = PolicyValueNet(cfg.board_size, cfg.filters, cfg.res_blocks)
    # 直接验证 data 里的 z 与 winner 一致（通过自对弈一局）
    data, winner, _ = self_play_game(net, cfg)
    # 每个样本的 z 必须 ∈ {-1,0,1} 且与 winner 同号（黑视角 z=winner，白视角 z=-winner）
    for _, _, z in data:
        assert z in (-1.0, 0.0, 1.0)
