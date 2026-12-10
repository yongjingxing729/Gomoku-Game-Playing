import os
import shutil

import numpy as np

from gomoku.game_store import GameStore
from gomoku_ai.config import Config
from gomoku_ai.net_factory import make_net
from gomoku_ai.posttrain import PostTrainer, rollout
from gomoku_ai.reward import RewardConfig


def _cfg(games_dir):
    cfg = Config()
    cfg.board_size = 15
    cfg.n_in_row = 5
    cfg.filters = 4
    cfg.res_blocks = 1
    cfg.c_puct = 5.0
    cfg.temperature = 1.0
    cfg.temperature_moves = 8
    cfg.games_dir = games_dir
    return cfg


def test_rollout_shapes_and_finite_rewards():
    cfg = _cfg(os.path.join(os.path.dirname(__file__), "_tmp_posttrain"))
    net = make_net(cfg, backend="numpy", seed=0)
    r = rollout(net, cfg, RewardConfig(), np.random.default_rng(0), playouts=4)
    assert r["states"].ndim == 4
    assert r["probs"].shape[1] == cfg.board_size ** 2
    assert len(r["rewards"]) == len(r["moves"]) == len(r["states"])
    assert np.isfinite(r["rewards"]).all()
    assert np.allclose(r["probs"].sum(axis=1), 1.0, atol=1e-3)


def test_train_epochs_and_selfplay_archive():
    d = os.path.join(os.path.dirname(__file__), "_tmp_posttrain2")
    cfg = _cfg(d)
    net = make_net(cfg, backend="numpy", seed=0)
    r = rollout(net, cfg, RewardConfig(), np.random.default_rng(1), playouts=4)
    t = PostTrainer(cfg, net, time_budget_sec=10)
    loss, ent = t._train_epochs([r], seed=0)
    assert np.isfinite(loss) and np.isfinite(ent)

    # 自学习棋谱入库
    cfg.replay_min_length = 0
    r["winner"] = 1
    t.store = GameStore(os.path.join(d, "selfplay.jsonl"))
    saved = t._save_selfplay([r])
    assert saved == 1
    assert os.path.exists(os.path.join(d, "selfplay.jsonl"))
    shutil.rmtree(d, ignore_errors=True)
