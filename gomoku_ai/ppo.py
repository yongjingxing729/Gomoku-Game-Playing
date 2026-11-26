"""PPO + 过程奖励（potential-based shaping）训练。

- Rollout：从策略网络按合法着法采样对局，记录 (状态, 动作, 旧 logp, 价值, 奖励)。
- 过程奖励：r_t = η·(γΦ(s_{t+1}) − Φ(s_t))，Φ 为攻防威胁势函数（process_reward.py）。
- 优势：GAE(λ)；损失：PPO-Clip + 价值 MSE + 熵奖励。
- 训练循环带时间预算、对贪心机器人周期评估、以及「稳赢后加练 20 轮」自动停止。
"""

from __future__ import annotations

import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from gomoku.board import Board
from gomoku.bots import greedy_bot
from gomoku.constants import BLACK_NAME, WHITE_NAME

from .config import Config
from .game import BLACK, GameState
from .player import play_move
from .process_reward import potential, shaped_reward
from .sft import build_pretrain_dataset, pretrain


# --------------------------------------------------------------------------- 工具
def masked_log_softmax(logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64) + (1.0 - mask) * (-1e9)
    z = z - z.max()
    return z - math.log(float(np.exp(z).sum()))


def legal_mask_of_state(state: GameState) -> np.ndarray:
    return (state.board.reshape(-1) == 0).astype(np.float32)


def legal_mask_of_states(states: np.ndarray) -> np.ndarray:
    occ = states[:, 0] + states[:, 1]
    return (occ.reshape(occ.shape[0], -1) == 0).astype(np.float32)


# --------------------------------------------------------------------------- Rollout
def rollout(net, cfg: Config, rng: np.random.Generator,
            max_moves: Optional[int] = None) -> Dict[str, Any]:
    state = GameState(cfg.board_size, cfg.n_in_row)
    max_moves = max_moves or cfg.board_size * cfg.board_size
    states: List[np.ndarray] = []
    actions: List[int] = []
    logps: List[float] = []
    values: List[float] = []
    rewards: List[float] = []
    phi_before = potential(state, state.current_player)
    winner = 0

    while len(actions) < max_moves:
        player = state.current_player
        feats = state.current_state()
        logits, value, _ = net.forward(feats[None, ...])
        mask = legal_mask_of_state(state)
        logp = masked_log_softmax(logits[0], mask)
        p = np.exp(logp)
        action = int(rng.choice(cfg.board_size * cfg.board_size, p=p))
        states.append(feats)
        actions.append(action)
        logps.append(float(logp[action]))
        values.append(float(value[0, 0]))

        state.move(action)
        end = state.game_end()
        phi_after = potential(state, player)
        r = shaped_reward(phi_before, phi_after, cfg.ppo_gamma, cfg.ppo_process_eta)
        if end != 0:
            winner = 0 if end == 2 else int(end)
            if winner == player:
                r += 1.0
            elif winner != 0:
                r -= 1.0
        rewards.append(float(r))
        phi_before = -phi_after
        if end != 0:
            break

    return {
        "states": np.stack(states).astype(np.float32),
        "actions": np.array(actions, dtype=np.int64),
        "logp": np.array(logps, dtype=np.float32),
        "values": np.array(values, dtype=np.float32),
        "rewards": np.array(rewards, dtype=np.float32),
        "winner": winner,
        "length": len(actions),
    }


def compute_gae(batch: Dict[str, Any], gamma: float, lam: float) -> Tuple[np.ndarray, np.ndarray]:
    rewards = batch["rewards"]
    values = batch["values"]
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float64)
    last = 0.0
    for t in reversed(range(T)):
        next_v = 0.0 if t == T - 1 else float(values[t + 1])
        delta = float(rewards[t]) + gamma * next_v - float(values[t])
        last = delta + gamma * lam * last
        adv[t] = last
    returns = adv + values
    return adv, returns


# --------------------------------------------------------------------------- 评估
def _greedy_move(state: GameState) -> int:
    board = Board.from_string(state.board_string())
    name = BLACK_NAME if state.current_player == BLACK else WHITE_NAME
    xy = greedy_bot.choose_move(board, name)
    if xy is None:
        return int(state.availables[0])
    x, y = xy
    return y * state.n + x


def _ai_move(state: GameState, net, cfg: Config, playouts: int) -> int:
    return play_move(state, net, cfg, playouts=playouts)


def play_eval_game(net, cfg: Config, ai_black: bool, playouts: int) -> bool:
    state = GameState(cfg.board_size, cfg.n_in_row)
    ai_color = BLACK if ai_black else -BLACK
    while state.game_end() == 0:
        if state.current_player == ai_color:
            move = _ai_move(state, net, cfg, playouts)
        else:
            move = _greedy_move(state)
        state.move(move)
    end = state.game_end()
    winner = 0 if end == 2 else int(end)
    return winner == ai_color


def evaluate_vs_greedy(net, cfg: Config, games: int = 8, playouts: int = 40,
                       workers: int = 1) -> float:
    """返回 AI 对贪心机器人的胜率（交替先后手）。"""
    workers = max(1, min(workers, games))

    def job(i: int) -> bool:
        return play_eval_game(net, cfg, ai_black=(i % 2 == 0), playouts=playouts)

    if workers == 1:
        results = [job(i) for i in range(games)]
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(job, range(games)))
    return sum(1 for r in results if r) / max(games, 1)


# --------------------------------------------------------------------------- Trainer
class PPOTrainer:
    def __init__(self, cfg: Config, net, time_budget_sec: Optional[float] = None) -> None:
        self.cfg = cfg
        self.net = net
        self.time_budget = float(time_budget_sec if time_budget_sec is not None else cfg.ppo_time_budget_sec)
        self.start = time.monotonic()
        self.round = 0
        self.best_win = 0.0
        self.extra_until_round: Optional[int] = None
        self.state_path = os.path.join(cfg.model_dir, "ppo_state.json")
        self._resume_state()

    # ------------------------------------------------------------------ 状态
    def elapsed(self) -> float:
        return time.monotonic() - self.start

    def remaining(self) -> float:
        return self.time_budget - self.elapsed()

    def _resume_state(self) -> None:
        if not os.path.exists(self.state_path):
            return
        try:
            with open(self.state_path, "r", encoding="utf-8") as f:
                d = json.load(f)
            self.round = int(d.get("round", 0))
            self.best_win = float(d.get("best_win", 0.0))
            self.extra_until_round = d.get("extra_until_round")
        except (OSError, ValueError):
            pass

    def _save_state(self) -> None:
        os.makedirs(self.cfg.model_dir, exist_ok=True)
        with open(self.state_path, "w", encoding="utf-8") as f:
            json.dump({
                "round": self.round,
                "elapsed": round(self.elapsed(), 1),
                "best_win": self.best_win,
                "extra_until_round": self.extra_until_round,
            }, f, ensure_ascii=False)

    def _log(self, msg: str) -> None:
        print(f"[ppo {self.elapsed():6.0f}s] {msg}", flush=True)

    # ------------------------------------------------------------------ 收集
    def collect(self, n_games: int, seed: int) -> List[Dict[str, Any]]:
        seeds = [seed + i for i in range(n_games)]
        if self.cfg.ppo_workers <= 1:
            return [rollout(self.net, self.cfg, np.random.default_rng(s)) for s in seeds]
        with ThreadPoolExecutor(max_workers=self.cfg.ppo_workers) as ex:
            return list(ex.map(lambda s: rollout(self.net, self.cfg, np.random.default_rng(s)), seeds))

    # ------------------------------------------------------------------ 更新
    def update(self, batches: Sequence[Dict[str, Any]], seed: int) -> Tuple[float, float]:
        cfg = self.cfg
        states = np.concatenate([b["states"] for b in batches])
        actions = np.concatenate([b["actions"] for b in batches])
        old_logp = np.concatenate([b["logp"] for b in batches])
        advs: List[np.ndarray] = []
        rets: List[np.ndarray] = []
        for b in batches:
            a, r = compute_gae(b, cfg.ppo_gamma, cfg.ppo_lam)
            advs.append(a)
            rets.append(r)
        advantages = np.concatenate(advs)
        returns = np.concatenate(rets)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        legal = legal_mask_of_states(states)

        rng = np.random.default_rng(seed)
        total_loss = 0.0
        total_ent = 0.0
        steps = 0
        for _ in range(cfg.ppo_epochs):
            order = rng.permutation(len(states))
            for start in range(0, len(states), cfg.ppo_batch):
                ids = order[start:start + cfg.ppo_batch]
                loss, ent = self.net.ppo_step(
                    states[ids], actions[ids], old_logp[ids],
                    advantages[ids], returns[ids], legal[ids],
                    clip=cfg.ppo_clip, vf_coef=cfg.ppo_vf_coef, ent_coef=cfg.ppo_ent_coef,
                    lr=cfg.ppo_lr, l2=cfg.l2, max_grad_norm=cfg.ppo_max_grad_norm,
                )
                total_loss += loss
                total_ent += ent
                steps += 1
        return total_loss / max(steps, 1), total_ent / max(steps, 1)

    # ------------------------------------------------------------------ 主循环
    def run(self) -> None:
        cfg = self.cfg
        os.makedirs(cfg.model_dir, exist_ok=True)
        self._log(f"PPO 启动：网络 filters={cfg.filters} blocks={cfg.res_blocks}，"
                  f"参数 {self.net.param_count()}，时间预算 {self.time_budget/3600:.2f}h，"
                  f"workers={cfg.ppo_workers}")
        if cfg.pretrain_epochs > 0:
            ds = build_pretrain_dataset(cfg, augment=getattr(cfg, "pretrain_augment", True))
            self._log(f"SFT 预训练数据：{len(ds)} 条")
            pretrain(self.net, cfg, ds, epochs=cfg.pretrain_epochs, verbose=True)
            self.net.save(os.path.join(cfg.model_dir, "ppo_pretrained.npz"))

        while True:
            if self.remaining() <= 20:
                self._log("时间预算用尽，停止训练")
                break
            if cfg.ppo_max_rounds and self.round >= cfg.ppo_max_rounds:
                self._log(f"达到最大轮数 {cfg.ppo_max_rounds}，停止")
                break
            if self.extra_until_round is not None and self.round >= self.extra_until_round:
                self._log("稳赢后的加练完成，停止")
                break

            self.round += 1
            t0 = time.time()
            batches = self.collect(cfg.ppo_games_per_round, seed=self.round * 100003)
            winners = [b["winner"] for b in batches]
            bw = sum(1 for w in winners if w == 1)
            ww = sum(1 for w in winners if w == -1)
            if self.remaining() <= 5:
                self._log("收集完成但时间预算已尽，保存后停止")
                self.net.save(os.path.join(cfg.model_dir, "ppo_current.npz"))
                break
            loss, ent = self.update(batches, seed=self.round * 7919)
            self.net.save(os.path.join(cfg.model_dir, "ppo_current.npz"))
            self._log(f"轮 {self.round}: {len(batches)} 局（黑胜 {bw} 白胜 {ww}），"
                      f"loss={loss:.4f} ent={ent:.4f}，收集+训练 {time.time()-t0:.1f}s")

            if self.round % cfg.ppo_eval_every == 0 or self.round == 1:
                wr = evaluate_vs_greedy(self.net, cfg, cfg.ppo_eval_games,
                                        cfg.ppo_eval_playouts, workers=1)
                self._log(f"  对贪心胜率（{cfg.ppo_eval_games} 局 / {cfg.ppo_eval_playouts} playout）：{wr:.2f}")
                if wr > self.best_win:
                    self.best_win = wr
                    self.net.save(os.path.join(cfg.model_dir, "ppo_best.npz"))
                if wr >= cfg.ppo_target_win and self.extra_until_round is None:
                    self._log("  达到目标，进行高 playout 复核…")
                    conf = evaluate_vs_greedy(self.net, cfg, cfg.ppo_confirm_games,
                                              cfg.ppo_confirm_playouts, workers=1)
                    self._log(f"  复核胜率（{cfg.ppo_confirm_games} 局 / {cfg.ppo_confirm_playouts} playout）：{conf:.2f}")
                    if conf >= cfg.ppo_target_win - 0.05:
                        self.extra_until_round = self.round + cfg.ppo_extra_rounds
                        self._log(f"  确认稳赢贪心，继续加练 {cfg.ppo_extra_rounds} 轮（至第 {self.extra_until_round} 轮）")
                    else:
                        self._log("  复核未达标，继续训练")
            self._save_state()

        self.net.save(os.path.join(cfg.model_dir, "ppo_final.npz"))
        self._save_state()
        self._log("PPO 训练结束，最终模型 models/ppo_final.npz")
