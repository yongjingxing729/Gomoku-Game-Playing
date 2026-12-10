"""AlphaZero 五子棋 AI 超参数。

所有字段均可在命令行 / 代码中覆盖。CPU 训练的建议档位见
docs/AI.md（quick / normal / strong）。
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Config:
    # ---- 棋盘 ----
    board_size: int = 15
    n_in_row: int = 5

    # ---- 网络 ----
    filters: int = 32          # 首层卷积输出通道数
    res_blocks: int = 3        # 残差块数量

    # ---- 训练 ----
    learn_rate: float = 0.001
    l2: float = 1e-4
    batch_size: int = 256
    buffer_size: int = 20000    # 经验池最大样本数（条）
    epochs: int = 5             # 每个训练轮次对 batch 的遍历次数
    kl_targ: float = 0.02       # 早停 KL 阈值（本次实现可忽略/仅记录）

    # ---- MCTS / 自对弈 ----
    c_puct: float = 5.0
    n_playout: int = 30         # 自对弈时每步模拟次数
    n_playout_play: int = 200   # 正式对弈时每步模拟次数
    temperature: float = 1.0    # 前 temperature_moves 步的探索温度
    temperature_moves: int = 12

    # ---- 主循环 ----
    games_per_iter: int = 150   # 每轮自对弈局数
    iters: int = 10             # 训练轮数
    check_freq: int = 50        # 每多少局记录一次
    best_win_ratio: float = 0.0

    # ---- 路径 ----
    model_dir: str = "models"
    data_dir: str = "data"

    # ---- 预训练（人类棋谱 / 知识 SFT）----
    pretrain_epochs: int = 20
    pretrain_batch: int = 128
    pretrain_lr: float = 0.001
    pretrain_augment: bool = True
    pretrain_value_mix: float = 0.0  # 价值目标中过程奖励 Φ 的占比（0=z, 1=Φ）
    label_smoothing: float = 0.05
    human_data_dir: str = "data/human"
    games_dir: str = "data/games"   # 主控对局归档（棋谱），自动纳入后训练
    pretrained_model: str = "models/pretrained.npz"
    knowledge_games: int = 48       # 规则教师生成的「下棋思路」种子局数
    search_teacher_games: int = 0   # 浅层搜索教师生成的强棋谱局数（0=关闭）

    # ---- 优质博弈复盘 ----
    replay_dir: str = "data/replay"
    replay_top_k: int = 200
    replay_min_length: int = 20
    self_imitation_every: int = 2   # 每 N 轮做一次「复盘」SFT
    self_imitation_epochs: int = 3

    # ---- SFT 与 RL 融合 ----
    sft_ratio: float = 0.25         # 每个 batch 中来自人类/复盘数据的比例
    kl_beta: float = 0.0            # 对预训练策略的 KL 锚定强度（0=关闭）

    # ---- 后端 ----
    backend: str = "numpy"          # numpy | torch（GPU 云端训练用）

    # ---- PPO（近端策略优化）----
    ppo_gamma: float = 0.99
    ppo_lam: float = 0.95
    ppo_clip: float = 0.2
    ppo_epochs: int = 2
    ppo_batch: int = 512
    ppo_lr: float = 3e-4
    ppo_vf_coef: float = 0.5
    ppo_ent_coef: float = 0.01
    ppo_process_eta: float = 0.05   # 过程奖励（势函数塑形）强度
    ppo_workers: int = 6
    ppo_games_per_round: int = 200
    ppo_eval_every: int = 2
    ppo_eval_games: int = 8
    ppo_eval_playouts: int = 40
    ppo_confirm_games: int = 20
    ppo_confirm_playouts: int = 200
    ppo_target_win: float = 0.9
    ppo_extra_rounds: int = 20
    ppo_time_budget_sec: float = 7200.0
    ppo_max_grad_norm: float = 0.5
    ppo_max_rounds: int = 0         # 0=不限（受时间预算约束）

    # ---- 后训练：质量奖励 + Expert Iteration + 棋谱自学习 ----
    posttrain_mcts_playouts: int = 30
    posttrain_games_per_round: int = 200
    posttrain_epochs: int = 2
    posttrain_batch: int = 512
    posttrain_lr: float = 3e-4
    posttrain_workers: int = 1
    posttrain_eval_every: int = 3
    posttrain_eval_games: int = 8
    posttrain_eval_playouts: int = 80
    posttrain_target_win: float = 0.9
    posttrain_extra_rounds: int = 20
    posttrain_time_budget_sec: float = 7200.0
    posttrain_max_rounds: int = 0
    # 质量优先奖励权重（见 gomoku_ai/reward.py）
    reward_w_quality: float = 0.5
    reward_w_value_gain: float = 0.5
    reward_w_potential: float = 0.05
    reward_w_regret: float = 0.3
    reward_w_terminal: float = 0.5

    # ---- 落子时间（对弈客户端用，秒）----
    think_time_ms: int = 2000

    # ---- 对弈时 MCTS 的叶节点价值 ----
    # "potential"：用过程奖励势函数 Φ（默认，战术更强）；"net"：用网络价值头。
    mcts_value_mode: str = "potential"
    # ---- 对弈引擎 ----
    # "search"：神经先验 + 深度 2 搜索（默认，稳定压制贪心）；"mcts"：神经网络 + MCTS。
    play_engine: str = "search"
    search_depth: int = 2
    search_width: int = 8
    use_net_prior: bool = False  # 搜索模式下是否用网络先验做同分择优

    def quick(self) -> "Config":
        """小模型、少模拟的快速演示档。"""
        self.filters = 16
        self.res_blocks = 2
        self.n_playout = 15
        self.n_playout_play = 60
        self.games_per_iter = 60
        self.iters = 5
        self.pretrain_epochs = 5
        self.knowledge_games = 8
        self.self_imitation_every = 0
        return self
