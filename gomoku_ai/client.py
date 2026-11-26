"""强化学习五子棋选手：通过 Socket 接入主控程序（协议见 docs/PROTOCOL.md）。"""

from __future__ import annotations

import argparse
import socket
import sys
import time
from typing import Optional

from gomoku import transport
from gomoku.protocol import error as make_error, hello, move as move_msg, pong

from .config import Config
from .player import GomokuAI


def run_forever(host: str, port: int, name: str, ai: GomokuAI, think_ms: int,
                author: str = "", version: str = "1.0.0") -> None:
    my_color: Optional[str] = None
    sock = socket.create_connection((host, port), timeout=10)
    sock.settimeout(None)  # 之后用 read_message 阻塞读
    print(f"[client] 已连接 {host}:{port}，注册名称 {name}", flush=True)
    transport.write_message(sock, hello(name, author, version))

    while True:
        try:
            msg = transport.read_message(sock)
        except ConnectionError:
            print("[client] 连接已关闭", flush=True)
            break
        except Exception as e:  # 协议解析错误等
            print(f"[client] 读取异常: {e}", flush=True)
            break

        mtype = msg.get("type")
        if mtype == "welcome":
            print(f"[client] 注册成功 player_id={msg.get('player_id')}", flush=True)
        elif mtype == "start":
            my_color = msg.get("your_color")
            print(f"[client] 新对局 game_id={msg.get('game_id')} 我执 {my_color}，"
                  f"对手 {msg.get('opponent', {})}", flush=True)
        elif mtype == "turn":
            board = msg["board"]
            color = my_color or "black"
            # 尊重主控的计时：本步预算 = min(配置思考上限, 服务器给的本步预算 - 余量)
            budget = msg.get("your_budget_ms")
            if budget is None:
                budget = msg.get("your_time_ms")
            allowed_ms = float(think_ms)
            if budget:
                allowed_ms = min(allowed_ms, max(200.0, float(budget) - 300.0))
            t0 = time.monotonic()
            x, y = ai.choose(board, color, time_ms=allowed_ms)
            dt = (time.monotonic() - t0) * 1000
            print(f"[client] 第 {msg.get('move_number')} 手 -> ({x},{y}) 用时 {dt:.0f}ms "
                  f"(预算 {allowed_ms:.0f}ms)", flush=True)
            transport.write_message(sock, move_msg(x, y))
        elif mtype == "end":
            print(f"[client] 对局结束 game_id={msg.get('game_id')} "
                  f"result={msg.get('result')} reason={msg.get('reason')}", flush=True)
        elif mtype == "ping":
            transport.write_message(sock, pong(int(msg.get("t", 0))))
        elif mtype == "error":
            print(f"[client] 服务器错误: {msg.get('code')} {msg.get('message')}", flush=True)
        else:
            print(f"[client] 未知消息: {mtype}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="五子棋强化学习选手（AlphaZero）")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=9527)
    p.add_argument("--name", default="AlphaGomoku")
    p.add_argument("--author", default="")
    p.add_argument("--model", default="models/current.npz", help="训练好的模型")
    p.add_argument("--think-time-ms", type=int, default=2000)
    p.add_argument("--playouts", type=int, default=300)
    p.add_argument("--c-puct", type=float, default=5.0)
    p.add_argument("--filters", type=int, default=32)
    p.add_argument("--blocks", type=int, default=3)
    p.add_argument("--backend", choices=["numpy", "torch"], default="numpy",
                   help="推理后端；torch 需安装 PyTorch（GPU 云端）")
    p.add_argument("--engine", choices=["search", "mcts"], default="search",
                   help="对弈引擎：search=神经先验可选+深度2搜索（默认，稳赢贪心）；mcts=纯神经网络+MCTS")
    p.add_argument("--use-net-prior", action="store_true",
                   help="search 模式下用网络策略做同分择优")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    cfg = Config()
    cfg.n_playout_play = args.playouts
    cfg.c_puct = args.c_puct
    cfg.filters = args.filters
    cfg.res_blocks = args.blocks
    cfg.backend = args.backend
    cfg.play_engine = args.engine
    cfg.use_net_prior = args.use_net_prior
    ai = GomokuAI(args.model, cfg)
    try:
        run_forever(args.host, args.port, args.name, ai, args.think_time_ms, args.author)
    except KeyboardInterrupt:
        print("[client] 退出", flush=True)
        return 0
    except OSError as e:
        print(f"[client] 连接失败: {e}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
