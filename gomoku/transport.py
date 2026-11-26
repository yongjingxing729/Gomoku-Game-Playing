"""基于 TCP 的 JSON Lines 传输层（服务端与选手客户端共用）。

- `write_message(sock, obj)`：把字典编码为一行 JSON 发送。
- `read_message(sock, timeout=None)`：阻塞读取一行 JSON；支持超时。
"""

from __future__ import annotations

import json
import socket
import time
from typing import Any, Dict, Optional

from .protocol import decode, encode

_MAX_LINE = 1 << 16  # 单条消息上限 64KB（棋谱等不会超过）


class LineTimeout(Exception):
    pass


def write_message(sock: socket.socket, obj: Dict[str, Any]) -> None:
    sock.sendall(encode(obj))


def _read_line(sock: socket.socket, timeout: Optional[float]) -> bytes:
    """读取直到换行；返回不含换行的字节串。timeout 为 None 表示阻塞。"""
    if timeout is not None:
        sock.settimeout(timeout)
    buf = bytearray()
    deadline = None if timeout is None else time.monotonic() + timeout
    try:
        while b"\n" not in buf:
            if deadline is not None:
                remain = deadline - time.monotonic()
                if remain <= 0:
                    raise LineTimeout()
                sock.settimeout(remain)
            chunk = sock.recv(4096)
            if not chunk:
                if buf:
                    break  # 允许最后一行没有换行
                raise ConnectionError("连接已关闭")
            buf.extend(chunk)
            if len(buf) > _MAX_LINE:
                raise ValueError("消息过长")
    except socket.timeout:
        raise LineTimeout()
    return bytes(buf).split(b"\n", 1)[0].strip()


def read_message(sock: socket.socket, timeout: Optional[float] = None) -> Dict[str, Any]:
    line = _read_line(sock, timeout)
    if not line:
        raise ValueError("空消息")
    return decode(line)


def recv_exact_timeout(sock: socket.socket, timeout: float) -> Optional[Dict[str, Any]]:
    """带超时的读取：超时返回 None，连接断开抛 ConnectionError。"""
    try:
        return read_message(sock, timeout)
    except LineTimeout:
        return None
