"""监督预训练（SFT）：用人类棋谱 + 人类知识种子训练策略-价值网络。

流程：
1. `build_pretrain_dataset` 合并 data/human 下的 SGF/JSONL 棋谱与规则教师生成的
   「下棋思路」种子，回放成 (状态, 人类落子, 胜负) 样本；
2. `pretrain` 用交叉熵（带 label smoothing）+ 价值 MSE 训练网络；
3. 保存 `models/pretrained.npz`，供后续 RL 微调 / KL 锚定使用。

参考（SFT 与 RL 的结合）：
- Chu et al., "SFT Memorizes, RL Generalizes", arXiv:2501.17161 (ICML 2025)
- Silver et al., "Mastering the game of Go with deep neural networks and tree search",
  Nature 2016（人类棋谱监督预训练 + 自对弈强化学习）
"""

from __future__ import annotations

import glob
import os
from typing import Dict, List, Optional, Sequence

import numpy as np

from .config import Config
from .human_data import (
    GameRecord,
    HumanDataset,
    load_jsonl,
    parse_sgf,
    records_to_dataset,
)
from .knowledge import generate_knowledge_records


def build_pretrain_dataset(cfg: Config, extra_records: Optional[Sequence[GameRecord]] = None,
                           augment: bool = True) -> HumanDataset:
    """构建预训练数据集（人类棋谱 + 知识种子）。"""
    records: List[GameRecord] = []
    seen = set()
    for base in (cfg.human_data_dir, getattr(cfg, "games_dir", "data/games")):
        if not os.path.isdir(base):
            continue
        for path in sorted(glob.glob(os.path.join(base, "**", "*"), recursive=True)):
            if path in seen:
                continue
            seen.add(path)
            low = path.lower()
            try:
                if low.endswith(".jsonl") or low.endswith(".json"):
                    records.extend(load_jsonl(path, cfg.board_size))
                elif low.endswith(".sgf"):
                    with open(path, "r", encoding="utf-8", errors="ignore") as f:
                        records.extend(parse_sgf(f.read(), cfg.board_size, cfg.n_in_row))
            except Exception:
                continue

    if cfg.knowledge_games > 0:
        records.extend(generate_knowledge_records(
            n_games=cfg.knowledge_games, n=cfg.board_size,
            n_in_row=cfg.n_in_row, seed=0,
        ))

    # 浅层搜索教师生成的强棋谱（深度 2，能稳定压制贪心），带磁盘缓存。
    teacher_games = getattr(cfg, "search_teacher_games", 0)
    if teacher_games > 0:
        cache = os.path.join(cfg.data_dir, "search_teacher.jsonl")
        if os.path.exists(cache):
            records.extend(load_jsonl(cache, cfg.board_size))
        else:
            from .human_data import save_jsonl
            from .search_teacher import generate_search_records
            teacher_records = generate_search_records(
                n_games=teacher_games, n=cfg.board_size, n_in_row=cfg.n_in_row,
                depth=2, width=8, seed=0,
            )
            os.makedirs(cfg.data_dir, exist_ok=True)
            save_jsonl(teacher_records, cache, cfg.board_size)
            records.extend(teacher_records)
    if extra_records:
        records.extend(extra_records)

    return records_to_dataset(records, cfg.board_size, cfg.n_in_row, augment=augment)


def _smooth_targets(policies: np.ndarray, eps: float) -> np.ndarray:
    n = policies.shape[1]
    return (1.0 - eps) * policies + eps / n


def _dataset_loss(net, ds: HumanDataset, targets: np.ndarray, values: np.ndarray,
                  batch: int = 256) -> float:
    if len(ds) == 0:
        return 0.0
    total = 0.0
    count = 0
    for i in range(0, len(ds), batch):
        states = ds.states[i:i + batch]
        logits, value, _ = net.forward(states)
        logits = logits.astype(np.float64)
        mx = logits.max(axis=1, keepdims=True)
        e = np.exp(logits - mx)
        logsum = np.log(e.sum(axis=1, keepdims=True))
        logp = logits - mx - logsum
        ce = -np.mean(np.sum(targets[i:i + batch] * logp, axis=1))
        mse = float(np.mean((value - values[i:i + batch]) ** 2))
        total += float(ce + mse) * states.shape[0]
        count += states.shape[0]
    return total / max(count, 1)


def _value_targets(ds: HumanDataset, mix: float) -> np.ndarray:
    """价值目标：mix=0 用胜负 z；mix=1 用过程奖励势函数 Φ；中间为线性混合。"""
    if mix <= 0.0:
        return ds.values
    from .process_reward import potential_from_features
    pot = np.array([potential_from_features(s) for s in ds.states],
                   dtype=np.float32).reshape(-1, 1)
    return ((1.0 - mix) * ds.values + mix * pot).astype(np.float32)


def pretrain(net, cfg: Config, dataset: Optional[HumanDataset] = None,
             epochs: Optional[int] = None, verbose: bool = True,
             value_mix: Optional[float] = None) -> List[Dict[str, float]]:
    """在人类/教师数据上做监督预训练，返回逐轮 loss 记录。

    value_mix：价值目标中过程奖励势函数 Φ 的占比（0=胜负 z，1=纯 Φ）。
    """
    ds = dataset if dataset is not None else build_pretrain_dataset(cfg)
    if len(ds) == 0:
        if verbose:
            print("[pretrain] 没有可用的人类/知识数据，跳过预训练", flush=True)
        return []

    mix = cfg.pretrain_value_mix if value_mix is None else value_mix
    epochs = cfg.pretrain_epochs if epochs is None else epochs
    train, val = ds.split(val_ratio=0.1, seed=0)
    targets_all = _smooth_targets(train.policies, cfg.label_smoothing)
    train_values = _value_targets(train, mix)
    val_values = _value_targets(val, mix)
    rng = np.random.default_rng(0)
    history: List[Dict[str, float]] = []
    best_val = float("inf")
    best_state = net.get_state()
    patience = max(3, epochs // 4)
    bad = 0

    for epoch in range(1, epochs + 1):
        idx = rng.permutation(len(train))
        total_loss = 0.0
        total_ent = 0.0
        steps = 0
        for start in range(0, len(train), cfg.pretrain_batch):
            ids = idx[start:start + cfg.pretrain_batch]
            if len(ids) < 2:
                continue
            loss, ent = net.train_step(
                train.states[ids], targets_all[ids], train_values[ids],
                cfg.pretrain_lr, cfg.l2,
            )
            total_loss += loss
            total_ent += ent
            steps += 1
        train_loss = total_loss / max(steps, 1)
        val_loss = _dataset_loss(net, val, val.policies, val_values)
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val_loss": val_loss, "entropy": total_ent / max(steps, 1)})
        if verbose:
            print(f"[pretrain] epoch {epoch}/{epochs} train_loss={train_loss:.4f} "
                  f"val_loss={val_loss:.4f}", flush=True)
        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_state = net.get_state()
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                if verbose:
                    print(f"[pretrain] 早停于 epoch {epoch}（val 不再下降）", flush=True)
                break

    net.set_state(best_state)
    return history
