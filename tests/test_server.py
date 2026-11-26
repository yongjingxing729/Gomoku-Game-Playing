"""GomokuServer 的集成测试：真实 TCP（本机内存回环）+ 两个脚本化客户端。"""

from __future__ import annotations

import socket

from gomoku import protocol, transport
from gomoku.server import GomokuServer


def _connect(server: GomokuServer) -> socket.socket:
    sock = socket.create_connection(("127.0.0.1", server.port))
    sock.settimeout(2.0)
    return sock


def test_hello_welcome_and_roundtrip():
    server = GomokuServer(host="127.0.0.1", port=0)
    server.start()
    clients = []
    try:
        # 两个客户端握手注册
        c1 = _connect(server)
        c2 = _connect(server)
        clients = [c1, c2]
        transport.write_message(c1, protocol.hello("Alpha"))
        transport.write_message(c2, protocol.hello("Beta"))

        w1 = transport.read_message(c1, timeout=2.0)
        w2 = transport.read_message(c2, timeout=2.0)
        assert w1["type"] == "welcome" and w2["type"] == "welcome"
        assert w1["player_id"].startswith("p") and w2["player_id"].startswith("p")
        assert w1["player_id"] != w2["player_id"]

        pid1 = w1["player_id"]
        # send / recv 往返
        server.send(pid1, protocol.ping(123))
        got = transport.read_message(c1, timeout=2.0)
        assert got == {"type": "ping", "t": 123}

        transport.write_message(c1, protocol.pong(123))
        reply = server.recv(pid1, timeout=2.0)
        assert reply == {"type": "pong", "t": 123}

        # 已注册选手可见
        names = {p["name"] for p in server.get_players()}
        assert names == {"Alpha", "Beta"}
    finally:
        for c in clients:
            try:
                c.close()
            except OSError:
                pass
        server.stop()


def test_hello_rejects_missing_name():
    server = GomokuServer(host="127.0.0.1", port=0)
    server.start()
    c = None
    try:
        c = _connect(server)
        transport.write_message(c, {"type": "hello", "protocol": 1})
        # 应收到 error 后断开
        msg = transport.read_message(c, timeout=2.0)
        assert msg["type"] == "error"
    finally:
        if c is not None:
            try:
                c.close()
            except OSError:
                pass
        server.stop()
