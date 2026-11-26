"""基准机器人（Socket 选手）子包。

包含随机机器人与贪心机器人，均通过 TCP 接入主控，协议见 docs/PROTOCOL.md。
"""

from __future__ import annotations

import socket
from typing import Any, Callable, Optional

from .. import protocol, transport
from ..board import Board

# 落子回调签名：move_func(board, color_name, move_number, last_move) -> (x, y) 或 None(认输)
MoveFunc = Callable[[Board, str, int, Any], Optional[tuple[int, int]]]


def run_agent(host: str, port: int, name: str, move_func: MoveFunc) -> None:
    """连接主控并运行选手事件循环（随机/贪心共用）。"""
    sock = socket.create_connection((host, port))
    sock.settimeout(None)
    try:
        transport.write_message(sock, protocol.hello(name))
        color: Optional[str] = None
        while True:
            msg = transport.read_message(sock, timeout=None)
            mtype = msg.get("type")

            if mtype == "welcome":
                continue
            if mtype == "ping":
                transport.write_message(sock, protocol.pong(msg.get("t")))
            elif mtype == "start":
                color = msg.get("your_color")
            elif mtype == "turn":
                board = Board.from_string(msg["board"])
                mv = move_func(board, color, msg.get("move_number"), msg.get("last_move"))
                if mv is None:
                    transport.write_message(sock, protocol.resign())
                else:
                    transport.write_message(sock, protocol.move(mv[0], mv[1]))
            elif mtype == "end":
                color = None
            elif mtype == "error":
                break
    except (ConnectionError, OSError, ValueError):
        # 断线 / 服务端关闭 / 非法消息 → 退出。
        pass
    finally:
        try:
            sock.close()
        except OSError:
            pass
