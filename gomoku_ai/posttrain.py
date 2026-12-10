"""后训练管线：质量奖励 + Expert Iteration + 棋谱自学习。

把 AlphaZero 的“自对弈 → 策略/价值蒸馏”与过程监督思想结合：

- 自对弈用 MCTS，每步记录 `(状态, 访问分布 π, 动作, Q, 价值)`；
- 即时奖励由 `reward.py` 的质量优先奖励给出（好棋程度 / 局面改善 / 威胁势 / 懊悔 /
  终局小权重），**而不是只给胜负**；
- 价值目标 = GAE(质量奖励) 的回报；策略目标 = MCTS 访问分布（Expert Iteration）；
- 训练损失 = 策略 CE + 价值 MSE + 熵 + 对热启动模型的 KL 锚定；
- 每轮把高质量对局追加进 `data/games/selfplay.jsonl`，下次训练自动回灌（自学习）。

参考：AlphaZero（Silver 2018）、Expert Iteration（Anthony 2017）、
PRM/过程监督（Lightman 2023）、Math-Shepherd（Wang 2024）、PPO+GAE（Schulman）。
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from gomoku.game_store import GameStore

from .config import Config
from .game import BLACK, GameState
from .mcts import MCTSPlayer
from .ppo import compute_gae, evaluate_vs_greedy
from .process_reward import potential
from .reward import RewardConfig, combine
from .sft import build_pretrain_dataset, pretrain


def rollout(net, cfg: Config, reward_cfg: RewardConfig, rng: np.random.Generator,
            playouts: int) -> Dict[str, Any]:
    state = GameState(cfg.board_size, cfg.n_in_row)
    player = MCTSPlayer(net, cfg.c_puct, playouts)
    states: List[np.ndarray] = []
    actions: List[int] = []
    probs: List[np.ndarray] = []
    values: List[float] = []
    rewards: List[float] = []
    moves: List[int] = []
    phi_prev = potential(state, state.current_player)
    cnt = 0
    max_moves = cfg.board_size * cfg.board_size
    winner = 0

    while state.game_end() == 0 and cnt < max_moves:
        me = state.current_player
        temp = cfg.temperature if cnt < cfg.temperature_moves else 1e-3
        move, visit_probs, q_values = player.get_action_info(state, temp)
        if move < 0:
            break

        feats = state.current_state()
        _, v_s = net.policy_value(feats)          # 当前方价值
        q_a = float(q_values[move])
        regret = q_a - float(q_values.max())      # ≤ 0，距最优着差多少
        baseline = float(np.dot(visit_probs, q_values))  # 组内基线（GRPO 风格）
        q_adv = q_a - baseline                    # 相对同局面候选着的优势

        state.move(move)
        cnt += 1
        moves.append(move)
        end = state.game_end()

        phi_after = potential(state, me)
        potential_term = reward_cfg.gamma * phi_after - phi_prev
        _, v_s2 = net.policy_value(state.current_state())   # 下一手（对方）视角
        value_gain = -float(v_s2) - float(v_s)              # 我方视角的局面增量

        terminal = 0.0
        if end != 0:
            winner = 0 if end == 2 else int(end)
            if winner == me:
                terminal = 1.0
            elif winner != 0:
                terminal = -1.0

        r = combine(q_adv, value_gain, potential_term, regret, terminal, reward_cfg)

        states.append(feats)
        actions.append(move)
        probs.append(visit_probs)
        values.append(float(v_s))
        rewards.append(r)
        phi_prev = -phi_after
        if end != 0:
            break

    return {
        "states": np.stack(states).astype(np.float32),
        "actions": np.array(actions, dtype=np.int64),
        "probs": np.stack(probs).astype(np.float32),
        "values": np.array(values, dtype=np.float32),
        "rewards": np.array(rewards, dtype=np.float32),
        "moves": moves,
        "winner": winner,
    }


class PostTrainer:
    def __init__(self, cfg: Config, net, time_budget_sec: Optional[float] = None) -> None:
        self.cfg = cfg
        self.net = net
        self.time_budget = float(time_budget_sec if time_budget_sec is not None else cfg.posttrain_time_budget_sec)
        self.reward_cfg = RewardConfig(
            w_quality=cfg.reward_w_quality,
            w_value_gain=cfg.reward_w_value_gain,
            w_potential=cfg.reward_w_potential,
            w_regret=cfg.reward_w_regret,
            w_terminal=cfg.reward_w_terminal,
            gamma=cfg.ppo_gamma,
        )
        self.ref_net = None
        self.start = time.monotonic()
        self.round = 0
        self.best_win = 0.0
        self.extra_until_round: Optional[int] = None
        self.store = GameStore(os.path.join(cfg.games_dir, "selfplay.jsonl"))

    def elapsed(self) -> float:
        return time.monotonic() - self.start

    def remaining(self) -> float:
        return self.time_budget - self.elapsed()

    def _log(self, msg: str) -> None:
        print(f"[posttrain {self.elapsed():6.0f}s] {msg}", flush=True)

    # ------------------------------------------------------------------ 收集
    def collect(self, n_games: int, seed: int) -> List[Dict[str, Any]]:
        seeds = [seed + i for i in range(n_games)]
        playouts = self.cfg.posttrain_mcts_playouts
        if self.cfg.posttrain_workers <= 1:
            return [rollout(self.net, self.cfg, self.reward_cfg,
                            np.random.default_rng(s), playouts) for s in seeds]
        with ThreadPoolExecutor(max_workers=self.cfg.posttrain_workers) as ex:
            return list(ex.map(
                lambda s: rollout(self.net, self.cfg, self.reward_cfg,
                                  np.random.default_rng(s), playouts),
                seeds,
            ))

    def _save_selfplay(self, rollouts: Sequence[Dict[str, Any]]) -> int:
        n = self.cfg.board_size
        saved = 0
        for r in rollouts:
            if r["winner"] == 0 or len(r["moves"]) < self.cfg.replay_min_length:
                continue
            winner = "B" if r["winner"] == BLACK else "W"
            self.store.add([[m % n, m // n] for m in r["moves"]], winner,
                           black="selfplay", white="selfplay",
                           reason="five", source="selfplay")
            saved += 1
        return saved

    # ------------------------------------------------------------------ 训练
    def _train_epochs(self, rollouts: Sequence[Dict[str, Any]], seed: int) -> Tuple[float, float]:
        cfg = self.cfg
        states = np.concatenate([r["states"] for r in rollouts])
        probs = np.concatenate([r["probs"] for r in rollouts])
        rets: List[np.ndarray] = []
        for r in rollouts:
            _, ret = compute_gae(r, cfg.ppo_gamma, cfg.ppo_lam)
            rets.append(ret)
        returns = np.concatenate(rets).reshape(-1, 1).astype(np.float32)

        rng = np.random.default_rng(seed)
        total_loss = 0.0
        total_ent = 0.0
        steps = 0
        for _ in range(cfg.posttrain_epochs):
            order = rng.permutation(len(states))
            for start in range(0, len(states), cfg.posttrain_batch):
                ids = order[start:start + cfg.posttrain_batch]
                ref_probs = None
                if self.ref_net is not None and cfg.kl_beta > 0.0:
                    ref_probs, _ = self.ref_net.policy_value(states[ids])
                loss, ent = self.net.train_step(
                    states[ids], probs[ids], returns[ids], cfg.posttrain_lr, cfg.l2,
                    ref_probs=ref_probs, kl_beta=cfg.kl_beta,
                )
                total_loss += loss
                total_ent += ent
                steps += 1
        return total_loss / max(steps, 1), total_ent / max(steps, 1)

    # ------------------------------------------------------------------ 主循环
    def run(self) -> None:
        cfg = self.cfg
        os.makedirs(cfg.model_dir, exist_ok=True)
        self._log(f"后训练启动：网络 filters={cfg.filters} blocks={cfg.res_blocks}，"
                  f"playout={cfg.posttrain_mcts_playouts}，时间预算 {self.time_budget/3600:.2f}h")
        self._log(f"质量奖励：quality={cfg.reward_w_quality} value_gain={cfg.reward_w_value_gain} "
                  f"potential={cfg.reward_w_potential} regret={cfg.reward_w_regret} "
                  f"terminal={cfg.reward_w_terminal}（终局仅附赠）")

        # 热启动：人类棋谱 + data/games 实战棋谱（自学习）
        if cfg.pretrain_epochs > 0:
            ds = build_pretrain_dataset(cfg, augment=getattr(cfg, "pretrain_augment", True))
            self._log(f"棋谱自学习：{len(ds)} 条监督样本")
            pretrain(self.net, cfg, ds, epochs=cfg.pretrain_epochs, verbose=True)
            self.net.save(os.path.join(cfg.model_dir, "posttrain_pretrained.npz"))
        if cfg.kl_beta > 0.0:
            self.ref_net = self.net.clone()

        cfg.play_engine = "mcts"  # 评估看模型本身（网络+MCTS），不看搜索引擎
        while True:
            if self.remaining() <= 20:
                self._log("时间预算用尽，停止")
                break
            if cfg.posttrain_max_rounds and self.round >= cfg.posttrain_max_rounds:
                break
            if self.extra_until_round is not None and self.round >= self.extra_until_round:
                self._log("达到稳赢后的加练轮数，停止")
                break

            self.round += 1
            t0 = time.time()
            rollouts = self.collect(cfg.posttrain_games_per_round, seed=self.round * 100003)
            bw = sum(1 for r in rollouts if r["winner"] == BLACK)
            ww = sum(1 for r in rollouts if r["winner"] == -BLACK)
            saved = self._save_selfplay(rollouts)
            all_r = np.concatenate([r["rewards"] for r in rollouts])
            loss, ent = self._train_epochs(rollouts, seed=self.round * 7919)
            self.net.save(os.path.join(cfg.model_dir, "posttrain_current.npz"))
            self._log(f"轮 {self.round}: {len(rollouts)} 局（黑胜 {bw} 白胜 {ww}，"
                      f"自学习入库 {saved} 局），reward {all_r.mean():+.3f}±{all_r.std():.3f}，"
                      f"loss={loss:.4f} ent={ent:.4f}，耗时 {time.time()-t0:.1f}s")

            if self.round % cfg.posttrain_eval_every == 0 or self.round == 1:
                wr = evaluate_vs_greedy(self.net, cfg, cfg.posttrain_eval_games,
                                        cfg.posttrain_eval_playouts, workers=1)
                self._log(f"  对贪心胜率（mcts，{cfg.posttrain_eval_games} 局 / "
                          f"{cfg.posttrain_eval_playouts} playout）：{wr:.2f}")
                if wr > self.best_win:
                    self.best_win = wr
                    self.net.save(os.path.join(cfg.model_dir, "posttrain_best.npz"))
                if wr >= cfg.posttrain_target_win and self.extra_until_round is None:
                    self.extra_until_round = self.round + cfg.posttrain_extra_rounds
                    self._log(f"  确认稳赢，继续加练 {cfg.posttrain_extra_rounds} 轮（至第 {self.extra_until_round} 轮）")

        self.net.save(os.path.join(cfg.model_dir, "posttrain_final.npz"))
        self._log(f"后训练结束，最终模型 {os.path.join(cfg.model_dir, 'posttrain_final.npz')}")
