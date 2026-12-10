"""TCP 多选手服务：GomokuServer。

每个 TCP 连接代表一名选手；每名选手由一个读线程把解码后的消息放入
`queue.Queue` 收件箱，主控（裁判/循环赛/GUI）通过 `send` / `recv` 与其交互。

线程模型：
- 一个 accept 线程循环接收连接；
- 每连接一个读线程，首条消息必须为 `hello`，随后把消息投递到收件箱；
- 心跳（`ping` → `pong`）在读线程内就地处理，不进入收件箱。

事件通过回调与内部事件队列两种方式对外暴露，GUI/CLI 可轮询 `next_event`。
"""

from __future__ import annotations

import queue
import socket
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import protocol, transport
from .constants import DEFAULT_HOST, DEFAULT_PORT
from .local_player import LocalAIPlayer

# 断线哨兵：投递到收件箱后，recv 返回 None 视为断线。
_DISCONNECTED = object()

Event = Tuple[str, Dict[str, Any]]


class GomokuServer:
    """监听端口、接受选手连接，并为每名选手提供消息收发能力。"""

    def __init__(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> None:
        self.host = host
        self.port = port
        self._sock: Optional[socket.socket] = None
        self._running = False
        self._accept_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()  # 保护 _players 与 _next_id
        self._players: Dict[str, "_Player"] = {}
        self._locals: Dict[str, LocalAIPlayer] = {}
        self._next_id = 1
        self._events: "queue.Queue[Event]" = queue.Queue()
        self._callbacks: List[Callable[[str, Dict[str, Any]], None]] = []

    # ------------------------------------------------------------------ 内部选手
    class _Player:
        def __init__(self, player_id: str, sock: socket.socket, addr: Any) -> None:
            self.player_id = player_id
            self.name = ""
            self.author = ""
            self.version = ""
            self.sock = sock
            self.addr = addr
            self.inbox: "queue.Queue[Any]" = queue.Queue()
            self.write_lock = threading.Lock()
            self.connected = True
            self.registered = False
            self.read_thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------ 生命周期
    def start(self) -> None:
        """绑定并监听，启动 accept 线程。"""
        if self._running:
            return
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self.host, self.port))
        self._sock.listen(128)
        self._sock.settimeout(0.5)  # 便于及时退出 accept
        # 若端口传 0，记录实际绑定端口。
        self.port = self._sock.getsockname()[1]
        self._running = True
        self._accept_thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._accept_thread.start()

    def stop(self) -> None:
        """关闭所有连接与监听，停掉后台线程。"""
        self._running = False
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        # 复制选手表，逐个断开（_disconnect 会改表，故复制）。
        with self._lock:
            players = list(self._players.values())
            locals_ = list(self._locals.values())
            self._locals.clear()
        for p in players:
            self._disconnect(p)
        for p in locals_:
            p.close()

    # ------------------------------------------------------------------ 内置选手
    def add_local_player(self, name: str, ai, think_ms: int = 2000) -> str:
        """把一个“主控内置 AI”注册成选手，返回 player_id。

        它不走真实 Socket，但 `send/recv/is_connected/player_name` 的接口与外部
        选手完全一致，因此可以直接参加 `MatchReferee` / 循环赛。
        """
        with self._lock:
            player_id = f"p{self._next_id}"
            self._next_id += 1
        player = LocalAIPlayer(player_id, name, ai, think_ms)
        with self._lock:
            self._locals[player_id] = player
        self._emit(
            "player_connected",
            {"player_id": player_id, "name": name, "author": "builtin", "version": "local"},
        )
        self._emit("log", f"内置 AI {name} ({player_id}) 已加入")
        return player_id

    # ------------------------------------------------------------------ accept / reader
    def _accept_loop(self) -> None:
        while self._running:
            try:
                sock, addr = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            if not self._running:
                sock.close()
                break
            sock.settimeout(None)
            with self._lock:
                player_id = f"p{self._next_id}"
                self._next_id += 1
            player = self._Player(player_id, sock, addr)
            t = threading.Thread(target=self._reader_loop, args=(player,), daemon=True)
            player.read_thread = t
            t.start()

    def _reader_loop(self, player: "_Player") -> None:
        try:
            first = transport.read_message(player.sock, timeout=None)
        except Exception:
            self._disconnect(player)
            return

        if not isinstance(first, dict) or first.get("type") != "hello":
            self._write(player, protocol.error("bad_message", "第一条消息必须是 hello"))
            self._disconnect(player)
            return

        name = first.get("name")
        if not name or not str(name).strip():
            self._write(player, protocol.error("bad_name", "name 不能为空"))
            self._disconnect(player)
            return

        player.name = str(name).strip()
        player.author = str(first.get("author", ""))
        player.version = str(first.get("version", ""))

        with self._lock:
            self._players[player.player_id] = player
        player.registered = True

        try:
            self._write(player, protocol.welcome(player.player_id))
        except Exception:
            self._disconnect(player)
            return

        self._emit(
            "player_connected",
            {
                "player_id": player.player_id,
                "name": player.name,
                "author": player.author,
                "version": player.version,
            },
        )
        self._emit("log", f"选手 {player.name} ({player.player_id}) 已连接")

        # 主读循环：心跳就地处理，其余投递收件箱。
        while self._running and player.connected:
            try:
                msg = transport.read_message(player.sock, timeout=None)
            except Exception:
                break
            if msg.get("type") == "ping":
                try:
                    self._write(player, protocol.pong(msg.get("t")))
                except Exception:
                    break
            else:
                player.inbox.put(msg)

        self._disconnect(player)

    def _disconnect(self, player: "_Player") -> None:
        if not player.connected:
            return
        player.connected = False
        try:
            player.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            player.sock.close()
        except OSError:
            pass
        player.inbox.put(_DISCONNECTED)
        with self._lock:
            self._players.pop(player.player_id, None)
        if player.registered:
            self._emit(
                "player_disconnected",
                {"player_id": player.player_id, "name": player.name},
            )
            self._emit("log", f"选手 {player.name} ({player.player_id}) 已断开")
        else:
            self._emit("log", f"未注册连接 {player.player_id} 已断开")

    # ------------------------------------------------------------------ 消息收发
    def _write(self, player: "_Player", msg: Dict[str, Any]) -> None:
        with player.write_lock:
            transport.write_message(player.sock, msg)

    def _get_player(self, player_id: str) -> Optional["_Player"]:
        with self._lock:
            p = self._players.get(player_id)
        if p is None or not p.connected:
            return None
        return p

    def send(self, player_id: str, msg: Dict[str, Any]) -> None:
        """向指定选手发送消息；选手不在线时抛 ConnectionError。"""
        with self._lock:
            local = self._locals.get(player_id)
        if local is not None:
            if not local.is_connected():
                raise ConnectionError(f"选手 {player_id} 未连接")
            local.send(msg)
            return
        player = self._get_player(player_id)
        if player is None:
            raise ConnectionError(f"选手 {player_id} 未连接")
        try:
            self._write(player, msg)
        except (OSError, ConnectionError):
            self._disconnect(player)
            raise ConnectionError(f"向选手 {player_id} 发送失败")

    def recv(self, player_id: str, timeout: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """从指定选手收件箱取一条消息；超时或断线返回 None。"""
        with self._lock:
            local = self._locals.get(player_id)
        if local is not None:
            return local.recv(timeout)
        player = self._get_player(player_id)
        if player is None:
            return None
        try:
            msg = player.inbox.get(timeout=timeout)
        except queue.Empty:
            return None
        if msg is _DISCONNECTED:
            return None
        return msg

    def is_connected(self, player_id: str) -> bool:
        with self._lock:
            local = self._locals.get(player_id)
        if local is not None:
            return local.is_connected()
        return self._get_player(player_id) is not None

    def player_name(self, player_id: str) -> str:
        with self._lock:
            local = self._locals.get(player_id)
        if local is not None:
            return local.name
        player = self._get_player(player_id)
        return player.name if player is not None else player_id

    # ------------------------------------------------------------------ 选手列表
    def get_players(self) -> List[Dict[str, str]]:
        """返回已注册选手（含内置 AI）的静态信息快照。"""
        with self._lock:
            rows = [
                {"player_id": p.player_id, "name": p.name, "author": p.author, "version": p.version}
                for p in self._players.values()
            ]
            rows += [
                {"player_id": p.player_id, "name": p.name, "author": "builtin", "version": "local"}
                for p in self._locals.values()
            ]
        return sorted(rows, key=lambda r: r["player_id"])

    # ------------------------------------------------------------------ 事件
    def on_event(self, cb: Callable[[str, Dict[str, Any]], None]) -> None:
        """注册事件回调，事件为 (event_type, data)。"""
        self._callbacks.append(cb)

    def _emit(self, event_type: str, data: Dict[str, Any]) -> None:
        self._events.put((event_type, data))
        for cb in list(self._callbacks):
            try:
                cb(event_type, data)
            except Exception:
                pass

    def next_event(self, timeout: Optional[float] = None) -> Optional[Event]:
        """非阻塞/带超时取一条事件；无事件返回 None。"""
        try:
            return self._events.get(timeout=timeout)
        except queue.Empty:
            return None
