import json
import os

import numpy as np

from gomoku_ai.config import Config
from gomoku_ai.human_data import GameRecord, records_to_dataset
from gomoku_ai.net import PolicyValueNet
from gomoku_ai.sft import build_pretrain_dataset, pretrain


def _tiny_cfg() -> Config:
    cfg = Config()
    cfg.filters = 4
    cfg.res_blocks = 1
    cfg.pretrain_epochs = 5
    cfg.pretrain_batch = 8
    cfg.pretrain_lr = 0.01
    cfg.label_smoothing = 0.05
    cfg.knowledge_games = 0
    cfg.human_data_dir = os.path.join(os.path.dirname(__file__), "_tmp_human")
    cfg.games_dir = os.path.join(os.path.dirname(__file__), "_tmp_games")
    cfg.data_dir = os.path.join(os.path.dirname(__file__), "_tmp_data")
    return cfg


def test_pretrain_reduces_loss():
    cfg = _tiny_cfg()
    net = PolicyValueNet(cfg.board_size, cfg.filters, cfg.res_blocks, seed=0)
    # 用两局短棋谱构造数据
    recs = [
        GameRecord([7 * 15 + 7, 7 * 15 + 8, 8 * 15 + 8, 8 * 15 + 7], 1),
        GameRecord([6 * 15 + 6, 6 * 15 + 7, 7 * 15 + 7], -1),
    ]
    ds = records_to_dataset(recs, 15, 5, augment=True)
    history = pretrain(net, cfg, dataset=ds, epochs=5, verbose=False)
    assert len(history) >= 2
    assert history[-1]["train_loss"] < history[0]["train_loss"]


def test_build_pretrain_dataset_from_jsonl():
    cfg = _tiny_cfg()
    os.makedirs(cfg.human_data_dir, exist_ok=True)
    path = os.path.join(cfg.human_data_dir, "sample.jsonl")
    rec = GameRecord([7 * 15 + 7, 7 * 15 + 8], 1)
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps(rec.to_dict(15), ensure_ascii=False) + "\n")
    try:
        ds = build_pretrain_dataset(cfg)
        assert len(ds) > 0
        assert ds.states.shape[1:] == (4, 15, 15)
    finally:
        for p in [path]:
            if os.path.exists(p):
                os.remove(p)
        if os.path.isdir(cfg.human_data_dir) and not os.listdir(cfg.human_data_dir):
            os.rmdir(cfg.human_data_dir)
        if os.path.isdir(cfg.data_dir) and not os.listdir(cfg.data_dir):
            os.rmdir(cfg.data_dir)


def test_build_pretrain_dataset_includes_games_dir():
    cfg = _tiny_cfg()
    os.makedirs(cfg.games_dir, exist_ok=True)
    path = os.path.join(cfg.games_dir, "game.jsonl")
    rec = GameRecord([7 * 15 + 7, 7 * 15 + 8], 1)
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps(rec.to_dict(15), ensure_ascii=False) + "\n")
    try:
        ds = build_pretrain_dataset(cfg)
        assert len(ds) > 0
    finally:
        import shutil
        shutil.rmtree(cfg.games_dir, ignore_errors=True)
        if os.path.isdir(cfg.data_dir) and not os.listdir(cfg.data_dir):
            os.rmdir(cfg.data_dir)


def test_train_pipeline_smoke():
    from gomoku_ai.train import TrainPipeline
    cfg = Config()
    cfg.filters = 2
    cfg.res_blocks = 1
    cfg.n_playout = 2
    cfg.games_per_iter = 1
    cfg.iters = 1
    cfg.batch_size = 8
    cfg.epochs = 1
    cfg.knowledge_games = 0
    cfg.pretrain_epochs = 0
    cfg.self_imitation_every = 0
    cfg.replay_min_length = 1
    cfg.replay_top_k = 10
    cfg.model_dir = os.path.join(os.path.dirname(__file__), "_tmp_models")
    cfg.replay_dir = os.path.join(os.path.dirname(__file__), "_tmp_replay")
    cfg.human_data_dir = os.path.join(os.path.dirname(__file__), "_tmp_human2")
    cfg.data_dir = os.path.join(os.path.dirname(__file__), "_tmp_data2")
    net = PolicyValueNet(cfg.board_size, cfg.filters, cfg.res_blocks, seed=0)
    pipe = TrainPipeline(cfg, net)
    try:
        pipe.run()
        assert os.path.exists(os.path.join(cfg.model_dir, "current.npz"))
        assert len(pipe.replay) >= 0
    finally:
        import shutil
        for d in [cfg.model_dir, cfg.replay_dir, cfg.human_data_dir, cfg.data_dir]:
            shutil.rmtree(d, ignore_errors=True)
