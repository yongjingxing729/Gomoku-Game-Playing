"""训练主循环：SFT 预训练 + 强化学习自对弈 + 优质博弈复盘（SFT/RL 融合）。

流程（可在 Config 中开关）：
1. `prepare`：用人类棋谱 + 人类知识种子做 SFT 预训练（`pretrain`），得到
   `models/pretrained.npz`；若开启 KL 锚定，保存一份参考网络。
2. 每轮：
   - 自对弈收集数据，并把「有胜负、长度足够」的优质对局写入复盘库；
   - 训练 batch 按 `sft_ratio` 混合「自对弈数据」与「人类/复盘 SFT 数据」，
     这就是 SFT 与 RL 的融合（SFT 辅助损失 + 可选的 KL 锚定）；
   - 每隔 `self_imitation_every` 轮，用复盘库再做若干轮 SFT（自模仿/复盘学习）。
3. 保存 `models/current.npz` 与逐轮快照。

参考：
- Chu et al., "SFT Memorizes, RL Generalizes", arXiv:2501.17161 (ICML 2025)
- Silver et al., "Mastering the game of Go ...", Nature 2016（人类棋谱 SL + 自对弈 RL）
"""

from __future__ import annotations

import os
import random
import time
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from .config import Config
from .human_data import GameRecord, HumanDataset
from .net import PolicyValueNet
from .replay import ReplayStore
from .selfplay import self_play_record
from .sft import build_pretrain_dataset, pretrain

Sample = Tuple[np.ndarray, np.ndarray, float]


def _concat_datasets(parts: List[HumanDataset]) -> Optional[HumanDataset]:
    parts = [p for p in parts if len(p) > 0]
    if not parts:
        return None
    if len(parts) == 1:
        return parts[0]
    return HumanDataset(
        np.concatenate([p.states for p in parts], axis=0),
        np.concatenate([p.policies for p in parts], axis=0),
        np.concatenate([p.values for p in parts], axis=0),
    )


class TrainPipeline:
    def __init__(self, cfg: Config, net: PolicyValueNet) -> None:
        self.cfg = cfg
        self.net = net
        self.buffer: Deque[Sample] = deque(maxlen=cfg.buffer_size)
        self.replay = ReplayStore(
            os.path.join(cfg.replay_dir, "best_games.jsonl"),
            n=cfg.board_size, n_in_row=cfg.n_in_row,
            top_k=cfg.replay_top_k, min_length=cfg.replay_min_length,
        )
        self.human_ds: Optional[HumanDataset] = None
        self._sft_pool: Optional[HumanDataset] = None
        self.ref_net: Optional[PolicyValueNet] = None
        self.global_games = 0

    # ------------------------------------------------------------------ 准备
    def prepare(self) -> None:
        cfg = self.cfg
        self.human_ds = build_pretrain_dataset(cfg)
        self._log(f"人类/知识数据：{len(self.human_ds)} 条监督样本", 0)
        if cfg.pretrain_epochs > 0 and len(self.human_ds) > 0:
            self._log("开始 SFT 预训练（人类棋谱 + 下棋思路）", 0)
            history = pretrain(self.net, cfg, self.human_ds, verbose=True)
            if history:
                self.save(cfg.pretrained_model)
                self._log(f"预训练完成，已保存 {cfg.pretrained_model}", 0)
        if cfg.kl_beta > 0.0:
            self.ref_net = self.net.clone()
            self._log(f"KL 锚定已启用（beta={cfg.kl_beta}）", 0)
        self._log(f"复盘库已有 {len(self.replay)} 局优质对局", 0)

    # ------------------------------------------------------------------ 自对弈
    def collect(self, games: int) -> Tuple[int, int]:
        bw = 0
        ww = 0
        new_replay = 0
        for _ in range(games):
            data, winner, moves = self_play_record(self.net, self.cfg)
            self.buffer.extend(data)
            self.global_games += 1
            if winner == 1:
                bw += 1
            elif winner == -1:
                ww += 1
            if self.replay.add(GameRecord(list(moves), winner, "selfplay"), source="selfplay"):
                new_replay += 1
            self._log(f"  局#{self.global_games}: {len(moves)} 手, 胜者={winner}", 0)
        self.replay.save()
        if new_replay:
            self._log(f"  复盘库新增 {new_replay} 局（当前 {len(self.replay)} 局）", 0)
        return bw, ww

    # ------------------------------------------------------------------ 采样
    def _build_sft_pool(self) -> Optional[HumanDataset]:
        parts: List[HumanDataset] = []
        if self.human_ds is not None and len(self.human_ds) > 0:
            parts.append(self.human_ds)
        rep = self.replay.dataset(augment=False)
        if len(rep) > 0:
            parts.append(rep)
        return _concat_datasets(parts)

    def _sample_batch(self, batch_size: int):
        cfg = self.cfg
        buf = list(self.buffer)
        pool = self._sft_pool
        n_sft = int(batch_size * cfg.sft_ratio) if pool is not None else 0
        n_sft = min(n_sft, len(pool) if pool is not None else 0)
        n_rl = batch_size - n_sft
        n_rl = min(n_rl, len(buf))

        states: List[np.ndarray] = []
        probs: List[np.ndarray] = []
        winners: List[float] = []

        if n_rl > 0:
            batch = random.sample(buf, n_rl)
            states.extend([s for s, _, _ in batch])
            probs.extend([p for _, p, _ in batch])
            winners.extend([z for _, _, z in batch])
        if n_sft > 0 and pool is not None:
            idx = np.random.randint(0, len(pool), size=n_sft)
            states.extend(list(pool.states[idx]))
            # SFT 目标做 label smoothing
            eps = cfg.label_smoothing
            probs.extend(list((1 - eps) * pool.policies[idx] + eps / pool.policies.shape[1]))
            winners.extend(list(pool.values[idx].reshape(-1)))

        if not states:
            return None
        return (
            np.stack(states).astype(np.float32),
            np.stack(probs).astype(np.float32),
            np.array(winners, dtype=np.float32).reshape(-1, 1),
        )

    def _train_epochs(self) -> Tuple[float, float]:
        cfg = self.cfg
        buf_len = len(self.buffer)
        if buf_len < 2:
            return 0.0, 0.0
        steps = max(1, buf_len // cfg.batch_size) * cfg.epochs
        total_loss = 0.0
        total_ent = 0.0
        done = 0

        for _ in range(steps):
            batch = self._sample_batch(cfg.batch_size)
            if batch is None:
                break
            states, probs, winners = batch
            ref_probs = None
            if self.ref_net is not None and cfg.kl_beta > 0.0:
                ref_probs, _ = self.ref_net.policy_value(states)
            loss, ent = self.net.train_step(
                states, probs, winners, cfg.learn_rate, cfg.l2,
                ref_probs=ref_probs, kl_beta=cfg.kl_beta,
            )
            total_loss += loss
            total_ent += ent
            done += 1
        return total_loss / max(done, 1), total_ent / max(done, 1)

    # ------------------------------------------------------------------ 复盘
    def self_imitation(self) -> None:
        ds = self.replay.dataset(augment=False)
        if len(ds) == 0:
            return
        self._log(f"复盘学习：用 {len(ds)} 条优质对局样本做 {self.cfg.self_imitation_epochs} 轮 SFT", 0)
        pretrain(self.net, self.cfg, dataset=ds,
                 epochs=self.cfg.self_imitation_epochs, verbose=True)

    # ------------------------------------------------------------------ 主循环
    def run(self) -> None:
        cfg = self.cfg
        os.makedirs(cfg.model_dir, exist_ok=True)
        self._log(f"训练启动：{cfg.board_size}x{cfg.board_size}，网络 filters={cfg.filters} "
                  f"blocks={cfg.res_blocks}，参数 {self.net.param_count()}", 0)
        self.prepare()

        for it in range(1, cfg.iters + 1):
            t0 = time.time()
            bw, ww = self.collect(cfg.games_per_iter)
            self._sft_pool = self._build_sft_pool()
            self._log(f"迭代 {it}/{cfg.iters} 自对弈完成：黑胜 {bw} 白胜 {ww}，"
                      f"经验池 {len(self.buffer)} 条，SFT 池 {len(self._sft_pool) if self._sft_pool else 0} 条，"
                      f"耗时 {time.time()-t0:.1f}s", 0)
            t1 = time.time()
            loss, ent = self._train_epochs()
            self._log(f"  训练完成：loss={loss:.4f} entropy={ent:.4f}，耗时 {time.time()-t1:.1f}s", 0)

            if cfg.self_imitation_every > 0 and it % cfg.self_imitation_every == 0:
                t2 = time.time()
                self.self_imitation()
                self._log(f"  复盘完成，耗时 {time.time()-t2:.1f}s", 0)

            self.save(f"{cfg.model_dir}/current.npz")
            self.save(f"{cfg.model_dir}/iter_{it}.npz")
            self._log(f"  已保存模型 {cfg.model_dir}/current.npz", 0)

        self._log("训练结束。", 0)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.net.save(path)

    def _log(self, msg: str, level: int = 0) -> None:
        print(msg, flush=True)
