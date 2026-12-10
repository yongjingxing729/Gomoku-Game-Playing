"""`python -m gomoku_ai` 入口。

用法：
  python -m gomoku_ai client [选项]      # 作为 Socket 选手接入主控（默认）
  python -m gomoku_ai train  [选项]      # SFT 预训练 + 自对弈 RL + 复盘
  python -m gomoku_ai pretrain [选项]    # 仅用人类棋谱/知识做 SFT 预训练
  python -m gomoku_ai evaluate [选项]    # 两个模型对弈评估
  python -m gomoku_ai selftest [选项]    # 后端自检（云端 GPU 首次运行用）
"""

from __future__ import annotations

import argparse
import sys

from .config import Config


def _train_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gomoku_ai train")
    p.add_argument("--quick", action="store_true", help="小模型快速演示")
    p.add_argument("--filters", type=int, default=32)
    p.add_argument("--blocks", type=int, default=3)
    p.add_argument("--playouts", type=int, default=30)
    p.add_argument("--games-per-iter", type=int, default=150)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--buffer-size", type=int, default=20000)
    p.add_argument("--model-dir", default="models")
    p.add_argument("--resume", default="", help="从已有模型继续训练")
    p.add_argument("--backend", choices=["numpy", "torch"], default="numpy")
    p.add_argument("--pretrain-epochs", type=int, default=20,
                   help="SFT 预训练轮数（0=关闭）")
    p.add_argument("--knowledge-games", type=int, default=48,
                   help="规则教师生成的「下棋思路」种子局数")
    p.add_argument("--search-teacher-games", type=int, default=0,
                   help="深度 2 搜索教师生成的强棋谱局数")
    p.add_argument("--human-data-dir", default="data/human")
    p.add_argument("--replay-dir", default="data/replay")
    p.add_argument("--sft-ratio", type=float, default=0.25,
                   help="训练 batch 中 SFT（人类/复盘）样本占比")
    p.add_argument("--kl-beta", type=float, default=0.0,
                   help="对预训练策略的 KL 锚定强度（0=关闭）")
    p.add_argument("--self-imitation-every", type=int, default=2,
                   help="每 N 轮做一次复盘 SFT（0=关闭）")
    return p


def cmd_train(args) -> int:
    from .net_factory import load_net, make_net
    from .train import TrainPipeline

    cfg = Config()
    if args.quick:
        cfg.quick()
    cfg.filters = args.filters
    cfg.res_blocks = args.blocks
    cfg.n_playout = args.playouts
    cfg.games_per_iter = args.games_per_iter
    cfg.iters = args.iters
    cfg.batch_size = args.batch_size
    cfg.learn_rate = args.lr
    cfg.model_dir = args.model_dir
    cfg.buffer_size = args.buffer_size
    cfg.backend = args.backend
    cfg.pretrain_epochs = args.pretrain_epochs
    cfg.knowledge_games = args.knowledge_games
    cfg.search_teacher_games = args.search_teacher_games
    cfg.human_data_dir = args.human_data_dir
    cfg.replay_dir = args.replay_dir
    cfg.sft_ratio = args.sft_ratio
    cfg.kl_beta = args.kl_beta
    cfg.self_imitation_every = args.self_imitation_every

    net = load_net(args.resume, cfg, backend=args.backend) if args.resume else make_net(cfg, backend=args.backend)
    TrainPipeline(cfg, net).run()
    return 0


def _pretrain_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gomoku_ai pretrain")
    p.add_argument("--filters", type=int, default=32)
    p.add_argument("--blocks", type=int, default=3)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--knowledge-games", type=int, default=48)
    p.add_argument("--search-teacher-games", type=int, default=0,
                   help="深度 2 搜索教师生成的强棋谱局数（可稳定压制贪心）")
    p.add_argument("--human-data-dir", default="data/human")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out", default="models/pretrained.npz")
    p.add_argument("--backend", choices=["numpy", "torch"], default="numpy")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--no-augment", action="store_true", help="关闭 8 重对称增广（更快）")
    p.add_argument("--value-mix", type=float, default=0.0,
                   help="价值目标中过程奖励 Φ 的占比（0=胜负 z，1=纯 Φ）")
    return p


def cmd_pretrain(args) -> int:
    from .net_factory import make_net
    from .sft import build_pretrain_dataset, pretrain

    cfg = Config()
    cfg.filters = args.filters
    cfg.res_blocks = args.blocks
    cfg.pretrain_epochs = args.epochs
    cfg.pretrain_batch = args.batch_size
    cfg.pretrain_lr = args.lr
    cfg.knowledge_games = args.knowledge_games
    cfg.search_teacher_games = args.search_teacher_games
    cfg.human_data_dir = args.human_data_dir
    cfg.data_dir = args.data_dir
    cfg.pretrain_value_mix = args.value_mix
    cfg.backend = args.backend

    net = make_net(cfg, backend=args.backend, seed=args.seed)
    ds = build_pretrain_dataset(cfg, augment=not args.no_augment)
    print(f"预训练样本数：{len(ds)}", flush=True)
    history = pretrain(net, cfg, ds, epochs=args.epochs)
    if not history:
        print("没有可用数据，未训练", flush=True)
        return 2
    net.save(args.out)
    print(f"已保存预训练模型 {args.out}", flush=True)
    return 0


def _evaluate_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gomoku_ai evaluate")
    p.add_argument("--model-a", required=True)
    p.add_argument("--model-b", required=True)
    p.add_argument("--filters", type=int, default=32)
    p.add_argument("--blocks", type=int, default=3)
    p.add_argument("--c-puct", type=float, default=5.0)
    p.add_argument("--playouts", type=int, default=60)
    p.add_argument("--games", type=int, default=10)
    p.add_argument("--backend", choices=["numpy", "torch"], default="numpy")
    return p


def cmd_evaluate(args) -> int:
    from .evaluate import evaluate
    from .net_factory import load_net

    cfg = Config()
    cfg.filters = args.filters
    cfg.res_blocks = args.blocks
    cfg.c_puct = args.c_puct
    cfg.backend = args.backend
    a = load_net(args.model_a, cfg, backend=args.backend)
    b = load_net(args.model_b, cfg, backend=args.backend)
    r = evaluate(a, b, cfg, games=args.games, playouts=args.playouts)
    print(f"model_a 胜率: win={r['win']:.2f} draw={r['draw']:.2f} lose={r['lose']:.2f}")
    return 0


def _ppo_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gomoku_ai ppo")
    p.add_argument("--filters", type=int, default=16)
    p.add_argument("--blocks", type=int, default=2)
    p.add_argument("--games-per-round", type=int, default=200)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--time-budget-sec", type=float, default=7200.0)
    p.add_argument("--max-rounds", type=int, default=0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--process-eta", type=float, default=0.05)
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--eval-games", type=int, default=8)
    p.add_argument("--eval-playouts", type=int, default=40)
    p.add_argument("--confirm-games", type=int, default=20)
    p.add_argument("--confirm-playouts", type=int, default=200)
    p.add_argument("--target-win", type=float, default=0.9)
    p.add_argument("--extra-rounds", type=int, default=20)
    p.add_argument("--pretrain-epochs", type=int, default=10)
    p.add_argument("--knowledge-games", type=int, default=48)
    p.add_argument("--search-teacher-games", type=int, default=0,
                   help="深度 2 搜索教师生成的强棋谱局数")
    p.add_argument("--no-pretrain-augment", action="store_true")
    p.add_argument("--value-mix", type=float, default=0.0,
                   help="价值目标中过程奖励 Φ 的占比（0=z，1=Φ）")
    p.add_argument("--play-engine", choices=["search", "mcts"], default="mcts",
                   help="评估所用对弈引擎")
    p.add_argument("--use-net-prior", action="store_true")
    p.add_argument("--model-dir", default="models")
    p.add_argument("--resume", default="")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--backend", choices=["numpy", "torch"], default="numpy")
    return p


def cmd_ppo(args) -> int:
    import os

    from .net_factory import load_net, make_net
    from .ppo import PPOTrainer

    cfg = Config()
    cfg.filters = args.filters
    cfg.res_blocks = args.blocks
    cfg.ppo_games_per_round = args.games_per_round
    cfg.ppo_workers = args.workers
    cfg.ppo_max_rounds = args.max_rounds
    cfg.ppo_lr = args.lr
    cfg.ppo_clip = args.clip
    cfg.ppo_process_eta = args.process_eta
    cfg.ppo_eval_every = args.eval_every
    cfg.ppo_eval_games = args.eval_games
    cfg.ppo_eval_playouts = args.eval_playouts
    cfg.ppo_confirm_games = args.confirm_games
    cfg.ppo_confirm_playouts = args.confirm_playouts
    cfg.ppo_target_win = args.target_win
    cfg.ppo_extra_rounds = args.extra_rounds
    cfg.pretrain_epochs = args.pretrain_epochs
    cfg.knowledge_games = args.knowledge_games
    cfg.search_teacher_games = args.search_teacher_games
    cfg.pretrain_augment = not args.no_pretrain_augment
    cfg.pretrain_value_mix = args.value_mix
    cfg.play_engine = args.play_engine
    cfg.use_net_prior = args.use_net_prior
    cfg.model_dir = args.model_dir
    cfg.backend = args.backend

    net = make_net(cfg, backend=args.backend, seed=args.seed)
    resume = args.resume or os.path.join(cfg.model_dir, "ppo_current.npz")
    if os.path.exists(resume):
        net = load_net(resume, cfg, backend=args.backend)
        print(f"恢复模型 {resume}", flush=True)
    trainer = PPOTrainer(cfg, net, time_budget_sec=args.time_budget_sec)
    trainer.run()
    return 0


def _posttrain_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gomoku_ai posttrain")
    p.add_argument("--filters", type=int, default=16)
    p.add_argument("--blocks", type=int, default=2)
    p.add_argument("--mcts-playouts", type=int, default=30)
    p.add_argument("--games-per-round", type=int, default=200)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--time-budget-sec", type=float, default=7200.0)
    p.add_argument("--max-rounds", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=3)
    p.add_argument("--eval-games", type=int, default=8)
    p.add_argument("--eval-playouts", type=int, default=80)
    p.add_argument("--target-win", type=float, default=0.9)
    p.add_argument("--extra-rounds", type=int, default=20)
    p.add_argument("--pretrain-epochs", type=int, default=8)
    p.add_argument("--knowledge-games", type=int, default=0)
    p.add_argument("--search-teacher-games", type=int, default=0)
    p.add_argument("--no-pretrain-augment", action="store_true")
    p.add_argument("--kl-beta", type=float, default=0.02)
    p.add_argument("--w-quality", type=float, default=0.5)
    p.add_argument("--w-value-gain", type=float, default=0.5)
    p.add_argument("--w-potential", type=float, default=0.05)
    p.add_argument("--w-regret", type=float, default=0.3)
    p.add_argument("--w-terminal", type=float, default=0.5)
    p.add_argument("--model-dir", default="models/posttrain")
    p.add_argument("--games-dir", default="data/games", help="自学习棋谱归档目录")
    p.add_argument("--resume", default="")
    p.add_argument("--backend", choices=["numpy", "torch"], default="numpy")
    return p


def cmd_posttrain(args) -> int:
    from .net_factory import load_net, make_net
    from .posttrain import PostTrainer

    cfg = Config()
    cfg.filters = args.filters
    cfg.res_blocks = args.blocks
    cfg.posttrain_mcts_playouts = args.mcts_playouts
    cfg.posttrain_games_per_round = args.games_per_round
    cfg.posttrain_workers = args.workers
    cfg.posttrain_epochs = args.epochs
    cfg.posttrain_batch = args.batch
    cfg.posttrain_lr = args.lr
    cfg.posttrain_eval_every = args.eval_every
    cfg.posttrain_eval_games = args.eval_games
    cfg.posttrain_eval_playouts = args.eval_playouts
    cfg.posttrain_target_win = args.target_win
    cfg.posttrain_extra_rounds = args.extra_rounds
    cfg.posttrain_max_rounds = args.max_rounds
    cfg.pretrain_epochs = args.pretrain_epochs
    cfg.knowledge_games = args.knowledge_games
    cfg.search_teacher_games = args.search_teacher_games
    cfg.pretrain_augment = not args.no_pretrain_augment
    cfg.kl_beta = args.kl_beta
    cfg.reward_w_quality = args.w_quality
    cfg.reward_w_value_gain = args.w_value_gain
    cfg.reward_w_potential = args.w_potential
    cfg.reward_w_regret = args.w_regret
    cfg.reward_w_terminal = args.w_terminal
    cfg.model_dir = args.model_dir
    cfg.games_dir = args.games_dir
    cfg.backend = args.backend

    net = (load_net(args.resume, cfg, backend=args.backend) if args.resume
           else make_net(cfg, backend=args.backend))
    PostTrainer(cfg, net, time_budget_sec=args.time_budget_sec).run()
    return 0


def _selftest_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gomoku_ai selftest")
    p.add_argument("--backend", choices=["numpy", "torch"], default="numpy")
    p.add_argument("--filters", type=int, default=8)
    p.add_argument("--blocks", type=int, default=1)
    return p


def cmd_selftest(args) -> int:
    """后端自检：前向 / 训练一步 / 保存加载一致性。"""
    import os
    import tempfile

    import numpy as np

    from .net_factory import make_net

    cfg = Config()
    cfg.filters = args.filters
    cfg.res_blocks = args.blocks
    cfg.backend = args.backend
    net = make_net(cfg, backend=args.backend, seed=0)
    x = np.random.default_rng(0).standard_normal((4, 4, 15, 15)).astype(np.float32)
    probs0, v0 = net.policy_value(x)
    print(f"forward ok: probs={probs0.shape} value={np.asarray(v0).shape}", flush=True)
    p = np.random.default_rng(1).random((4, 225)).astype(np.float32)
    p /= p.sum(axis=1, keepdims=True)
    z = np.zeros((4, 1), dtype=np.float32)
    net.train_step(x, p, z, 1e-3, 1e-4)
    print("train_step ok", flush=True)
    probs, _ = net.policy_value(x)
    path = os.path.join(tempfile.gettempdir(), "gomoku_selftest.npz")
    net.save(path)
    from .net_factory import load_net
    net2 = load_net(path, cfg, backend=args.backend)
    p2, _ = net2.policy_value(x)
    assert np.allclose(probs, p2, atol=1e-5), "save/load 不一致"
    print("save/load ok", flush=True)
    print(f"SELFTEST OK ({args.backend})", flush=True)
    return 0


def main(argv=None) -> int:
    from .client import main as client_main
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] == "client":
        return client_main(argv[1:] if argv and argv[0] == "client" else argv)
    cmd = argv[0]
    rest = argv[1:]
    if cmd == "train":
        return cmd_train(_train_parser().parse_args(rest))
    if cmd == "pretrain":
        return cmd_pretrain(_pretrain_parser().parse_args(rest))
    if cmd == "evaluate":
        return cmd_evaluate(_evaluate_parser().parse_args(rest))
    if cmd == "ppo":
        return cmd_ppo(_ppo_parser().parse_args(rest))
    if cmd == "posttrain":
        return cmd_posttrain(_posttrain_parser().parse_args(rest))
    if cmd == "selftest":
        return cmd_selftest(_selftest_parser().parse_args(rest))
    # 未识别子命令 → 按客户端参数处理
    return client_main(argv)


if __name__ == "__main__":
    sys.exit(main())
