"""协议消息的编码 / 解码（JSON Lines）。

与 docs/PROTOCOL.md 保持一致。所有消息均为 UTF-8、一行一个 JSON 对象、
以 `\n` 结尾。
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from .constants import (
    DEFAULT_BYO_YOMI_MS,
    DEFAULT_MAIN_TIME_MS,
    DEFAULT_MAX_MOVE_TIME_MS,
    PROTOCOL_VERSION,
)

# 已知消息类型（用于基本校验）
_CLIENT_TYPES = {"hello", "move", "resign", "pong"}
_SERVER_TYPES = {"welcome", "start", "turn", "end", "error", "ping"}


def encode(msg: Dict[str, Any]) -> bytes:
    return (json.dumps(msg, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def decode(data: bytes) -> Dict[str, Any]:
    text = data.decode("utf-8").strip()
    if not text:
        raise ValueError("空消息")
    obj = json.loads(text)
    if not isinstance(obj, dict):
        raise ValueError("消息必须是 JSON 对象")
    if "type" not in obj:
        raise ValueError("消息缺少 type 字段")
    return obj


def hello(name: str, author: str = "", version: str = "1.0.0") -> Dict[str, Any]:
    msg: Dict[str, Any] = {
        "type": "hello",
        "protocol": PROTOCOL_VERSION,
        "name": name,
        "version": version,
    }
    if author:
        msg["author"] = author
    return msg


def welcome(player_id: str, board_size: int = 15, rule: str = "freestyle") -> Dict[str, Any]:
    return {
        "type": "welcome",
        "protocol": PROTOCOL_VERSION,
        "player_id": player_id,
        "board_size": board_size,
        "rule": rule,
    }


def move(x: int, y: int) -> Dict[str, Any]:
    return {"type": "move", "x": x, "y": y}


def resign() -> Dict[str, Any]:
    return {"type": "resign"}


def pong(t: int) -> Dict[str, Any]:
    return {"type": "pong", "t": t}


def error(code: str, message: str) -> Dict[str, Any]:
    return {"type": "error", "code": code, "message": message}


def ping(t: int) -> Dict[str, Any]:
    return {"type": "ping", "t": t}


def start(
    game_id: str,
    your_color: str,
    opponent: Dict[str, Any],
    board_size: int = 15,
    rule: str = "freestyle",
    move_time_ms: int = DEFAULT_MAX_MOVE_TIME_MS,
    total_time_ms: int = DEFAULT_MAIN_TIME_MS,
    byo_yomi_ms: int = DEFAULT_BYO_YOMI_MS,
    time_control: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """主控 → 选手：每局开始。``opponent`` 含 ``name`` 与 ``color``。

    时限以 ``time_control`` 为准；``move_time_ms`` / ``total_time_ms`` 为旧字段，
    分别等于「每步上限」与「主时」，仅用于兼容旧客户端。
    """
    tc = (
        dict(time_control)
        if time_control is not None
        else {
            "main_time_ms": int(total_time_ms),
            "max_move_time_ms": int(move_time_ms),
            "byo_yomi_ms": int(byo_yomi_ms),
        }
    )
    return {
        "type": "start",
        "game_id": game_id,
        "your_color": your_color,
        "opponent": opponent,
        "board_size": board_size,
        "rule": rule,
        "move_time_ms": move_time_ms,
        "total_time_ms": total_time_ms,
        "time_control": tc,
    }


def turn(
    game_id: str,
    move_number: int,
    board: str,
    last_move: Optional[Dict[str, Any]],
    your_time_ms: int,
    opponent_time_ms: int,
    your_budget_ms: Optional[int] = None,
    byo_yomi: bool = False,
) -> Dict[str, Any]:
    """主控 → 选手：轮到你落子。

    - ``your_time_ms``：剩余**主时**毫秒（0 表示已进入读秒）。
    - ``your_budget_ms``：本步允许使用的上限毫秒（主时与每步上限取小；读秒时为读秒时长）。
    - ``byo_yomi``：本步是否处于读秒。
    """
    return {
        "type": "turn",
        "game_id": game_id,
        "move_number": move_number,
        "board": board,
        "last_move": last_move,
        "your_time_ms": your_time_ms,
        "opponent_time_ms": opponent_time_ms,
        "your_budget_ms": your_time_ms if your_budget_ms is None else your_budget_ms,
        "byo_yomi": bool(byo_yomi),
    }


def end(
    game_id: str,
    result: str,
    reason: str,
    winner: Optional[str],
    move_count: int,
    moves: List[Any],
) -> Dict[str, Any]:
    """主控 → 选手：对局结束。``result`` 为该选手视角，``moves`` 为棋谱。"""
    return {
        "type": "end",
        "game_id": game_id,
        "result": result,
        "reason": reason,
        "winner": winner,
        "move_count": move_count,
        "moves": moves,
    }
