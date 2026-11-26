import numpy as np

from gomoku_ai.config import Config
from gomoku_ai.net import PolicyValueNet
from gomoku_ai.ppo import (
    compute_gae,
    evaluate_vs_greedy,
    legal_mask_of_states,
    rollout,
)


def _cfg():
    cfg = Config()
    cfg.filters = 4
    cfg.res_blocks = 1
    cfg.ppo_process_eta = 0.05
    cfg.play_engine = "mcts"
    return cfg


def test_rollout_structure():
    cfg = _cfg()
    net = PolicyValueNet(15, 4, 1, seed=0)
    b = rollout(net, cfg, np.random.default_rng(0), max_moves=12)
    n = len(b["actions"])
    assert n > 0
    assert b["states"].shape == (n, 4, 15, 15)
    assert b["actions"].shape == (n,)
    assert b["logp"].shape == (n,)
    assert b["values"].shape == (n,)
    assert b["rewards"].shape == (n,)
    assert np.isfinite(b["states"]).all()
    assert np.isfinite(b["logp"]).all()


def test_gae_shapes():
    cfg = _cfg()
    net = PolicyValueNet(15, 4, 1, seed=0)
    b = rollout(net, cfg, np.random.default_rng(1), max_moves=10)
    adv, ret = compute_gae(b, 0.99, 0.95)
    assert adv.shape == b["rewards"].shape
    assert ret.shape == b["rewards"].shape
    assert np.isfinite(adv).all()


def test_ppo_step_runs():
    cfg = _cfg()
    net = PolicyValueNet(15, 4, 1, seed=0)
    b = rollout(net, cfg, np.random.default_rng(2), max_moves=8)
    adv, ret = compute_gae(b, 0.99, 0.95)
    mask = legal_mask_of_states(b["states"])
    loss, ent = net.ppo_step(
        b["states"], b["actions"], b["logp"], adv, ret, mask,
        clip=0.2, vf_coef=0.5, ent_coef=0.01, lr=1e-4,
    )
    assert np.isfinite(loss) and np.isfinite(ent)


def test_evaluate_vs_greedy_smoke():
    cfg = _cfg()
    net = PolicyValueNet(15, 4, 1, seed=0)
    wr = evaluate_vs_greedy(net, cfg, games=2, playouts=1, workers=1)
    assert 0.0 <= wr <= 1.0
