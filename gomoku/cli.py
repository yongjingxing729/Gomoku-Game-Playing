"""无界面主控的可复用命令行辅助函数。"""

from __future__ import annotations

import subprocess
import sys
from typing import Any, Dict, List

_BOT_MODULES = {
    "random": "gomoku.bots.random_bot",
    "greedy": "gomoku.bots.greedy_bot",
}


def spawn_bot(kind: str, name: str, host: str, port: int) -> subprocess.Popen:
    """启动一个本地 bot 子进程（不捕获管道，避免 Windows 命名管道限制）。"""
    module = _BOT_MODULES[kind]
    cmd = [sys.executable, "-m", module, "--name", name, "--host", host, "--port", str(port)]
    return subprocess.Popen(cmd)


def print_standings(standings: List[Dict[str, Any]]) -> None:
    """打印积分榜。"""
    header = f"{'排名':<4}{'选手':<16}{'积分':<8}{'胜':<4}{'负':<4}{'和':<4}{'局数':<4}"
    print(header)
    print("-" * len(header))
    for row in standings:
        print(
            f"{row['rank']:<4}{row['name']:<16}{row['score']:<8g}"
            f"{row['wins']:<4}{row['losses']:<4}{row['draws']:<4}{row['games']:<4}"
        )
