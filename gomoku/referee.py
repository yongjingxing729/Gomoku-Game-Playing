"""单局裁判：MatchReferee。

严格按 docs/PROTOCOL.md 的时序驱动一局棋：发 `start` → 轮流发 `turn` 收 `move`，
校验合法性并用 `gomoku.rules` 判定结果，最后给双方发 `end`。

时限采用「主时 + 每步上限 + 读秒」的象棋钟（见 `gomoku/clock.py`）：

- 每步允许 ``allowed = min(max_move_time_ms, 剩余主时)``；
- 主时耗尽后进入读秒，每步最多 ``byo_yomi_ms``；
- 超过允许时间 → 判负（``reason="timeout"``）。

本模块不涉及具体传输实现，仅依赖一个提供 `send` / `recv` / `is_connected` /
`player_name` 接口的 ``server`` 对象（便于用假服务器做单元测试）。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from .board import Board
from .clock import GRACE_MS, ChessClock
from .constants import (
    BLACK,
    BLACK_NAME,
    BOARD_SIZE,
    DEFAULT_BYO_YOMI_MS,
    DEFAULT_MAIN_TIME_MS,
    DEFAULT_MAX_MOVE_TIME_MS,
    WHITE,
    WHITE_NAME,
)
from .protocol import end as end_msg
from .protocol import start as start_msg
from .protocol import turn as turn_msg
from .rules import Reason, Result, is_legal_move, result_after_move

COLOR_NAME = {BLACK: BLACK_NAME, WHITE: WHITE_NAME}


@dataclass
class MatchResult:
    """一局棋的完整结果。"""

    winner_id: Optional[str]  # 平局为 None
    reason: str               # 见 Reason 枚举
    move_count: int
    moves: List[List]         # [[x, y, "B"|"W"], ...]，x=列, y=行
    black_id: str
    white_id: str
    winner_color: Optional[str] = None  # "black"/"white"/None


class MatchReferee:
    """驱动并裁决单局棋。"""

    def __init__(
        self,
        server: Any,
        on_move: Optional[Callable[..., None]] = None,
        on_clock: Optional[Callable[..., None]] = None,
    ) -> None:
        self.server = server
        # 可选回调：每步合法落子后调用 (game_id, board_str, last_move_dict, winning_line)
        self.on_move = on_move
        # 可选回调：时钟变化后调用 (game_id, turn_color, black_snapshot, white_snapshot)
        self.on_clock = on_clock

    # ------------------------------------------------------------------ 入口
    def run(
        self,
        game_id: str,
        black_id: str,
        white_id: str,
        move_time_ms: Optional[int] = None,
        total_time_ms: Optional[int] = None,
        main_time_ms: Optional[int] = None,
        max_move_time_ms: Optional[int] = None,
        byo_yomi_ms: int = DEFAULT_BYO_YOMI_MS,
    ) -> MatchResult:
        """执行一局并返回 MatchResult；任何异常都被兜底不向上抛。

        推荐使用新参数 ``main_time_ms / max_move_time_ms / byo_yomi_ms``；
        旧的 ``move_time_ms / total_time_ms`` 仍接受并做兼容映射
        （旧 ``total_time_ms=0`` 表示“无总时限”，映射为“直接读秒、每步=move_time_ms”）。
        """
        # ---- 新旧参数兼容映射 ----
        if max_move_time_ms is None:
            max_move_time_ms = (
                move_time_ms if move_time_ms is not None else DEFAULT_MAX_MOVE_TIME_MS
            )
        if main_time_ms is None:
            if total_time_ms is not None:
                main_time_ms = total_time_ms
                if main_time_ms <= 0:
                    # 旧语义：0 = 不限总时；用“读秒=每步上限”精确复现。
                    main_time_ms = 0
                    byo_yomi_ms = max_move_time_ms
            else:
                main_time_ms = DEFAULT_MAIN_TIME_MS

        # 参数兜底，避免非法配置让整场循环赛崩溃
        if main_time_ms < 0:
            main_time_ms = 0
        if max_move_time_ms <= 0:
            max_move_time_ms = DEFAULT_MAX_MOVE_TIME_MS
        if byo_yomi_ms <= 0:
            byo_yomi_ms = DEFAULT_BYO_YOMI_MS

        clock = ChessClock(main_time_ms, max_move_time_ms, byo_yomi_ms)
        clock.add_player(black_id)
        clock.add_player(white_id)

        board = Board()
        moves: List[List] = []  # [[x, y, "B"|"W"]]
        winner_id: Optional[str] = None
        reason: str = Reason.ERROR.value
        last_move: Optional[Dict[str, Any]] = None

        black_name = self.server.player_name(black_id)
        white_name = self.server.player_name(white_id)

        try:
            # 发 start（含 time_control 与向后兼容字段）
            self._send(
                black_id,
                start_msg(
                    game_id,
                    BLACK_NAME,
                    {"name": white_name, "color": WHITE_NAME},
                    BOARD_SIZE,
                    "freestyle",
                    max_move_time_ms,
                    main_time_ms,
                    byo_yomi_ms,
                ),
            )
            self._send(
                white_id,
                start_msg(
                    game_id,
                    WHITE_NAME,
                    {"name": black_name, "color": BLACK_NAME},
                    BOARD_SIZE,
                    "freestyle",
                    max_move_time_ms,
                    main_time_ms,
                    byo_yomi_ms,
                ),
            )
            self._emit_clock(game_id, BLACK_NAME, clock, black_id, white_id)

            while True:
                color = board.side_to_move
                current_id = black_id if color == BLACK else white_id
                opp_id = white_id if color == BLACK else black_id

                allowed = clock.allowed_ms(current_id)
                self._send(
                    current_id,
                    turn_msg(
                        game_id,
                        board.move_count + 1,
                        board.to_string(),
                        last_move,
                        clock.remaining_main_ms(current_id),
                        clock.remaining_main_ms(opp_id),
                        allowed,
                        clock.in_byo_yomi(current_id),
                    ),
                )

                t0 = time.monotonic()
                # 多等 GRACE_MS，便于超时后仍能收到迟到的应答并规范结束。
                msg = self.server.recv(current_id, timeout=allowed / 1000.0 + GRACE_MS / 1000.0)
                elapsed_ms = (time.monotonic() - t0) * 1000.0

                # 断线
                if msg is None and not self.server.is_connected(current_id):
                    winner_id = opp_id
                    reason = Reason.DISCONNECT.value
                    break

                # 超时（无消息且仍在线）
                if msg is None:
                    winner_id = opp_id
                    reason = Reason.TIMEOUT.value
                    break

                # 扣时并判定
                verdict = clock.charge(current_id, elapsed_ms)
                self._emit_clock(game_id, COLOR_NAME[color], clock, black_id, white_id)
                if verdict == "timeout":
                    winner_id = opp_id
                    reason = Reason.TIMEOUT.value
                    break

                mtype = msg.get("type") if isinstance(msg, dict) else None

                # 认输
                if mtype == "resign":
                    winner_id = opp_id
                    reason = Reason.RESIGN.value
                    break

                # 解析并校验 move
                row = col = None
                if mtype == "move":
                    try:
                        x = msg.get("x")
                        y = msg.get("y")
                        col = int(x)
                        row = int(y)
                    except (TypeError, ValueError):
                        col = row = None
                    if col is None or row is None or not (0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE):
                        row = col = None

                if row is None or not is_legal_move(board, row, col, color):
                    winner_id = opp_id
                    reason = Reason.ILLEGAL.value
                    break

                # 落子
                board.place(row, col, color)
                last_move = {"x": col, "y": row, "color": COLOR_NAME[color]}
                moves.append([col, row, "B" if color == BLACK else "W"])

                if self.on_move is not None:
                    wl = board.winning_line(row, col)
                    try:
                        self.on_move(game_id, board.to_string(), dict(last_move), wl)
                    except Exception:
                        pass

                outcome = result_after_move(board)
                if outcome is not None:
                    result, rsn, winner_color = outcome
                    if result == Result.WIN:
                        winner_id = current_id
                        reason = rsn.value
                    else:  # DRAW
                        winner_id = None
                        reason = rsn.value
                    break
        except Exception:
            # 兜底：任何意外按“当前方负”处理（若已知当前方）；reason 保持 error。
            if winner_id is None:
                try:
                    color = board.side_to_move
                    cur = black_id if color == BLACK else white_id
                    winner_id = white_id if cur == black_id else black_id
                except Exception:
                    winner_id = None

        # 组装结果
        winner_color = None
        if winner_id is not None:
            winner_color = BLACK_NAME if winner_id == black_id else WHITE_NAME
        result = MatchResult(
            winner_id=winner_id,
            reason=reason,
            move_count=len(moves),
            moves=moves,
            black_id=black_id,
            white_id=white_id,
            winner_color=winner_color,
        )

        # 发 end（从双方视角）
        try:
            for pid, color_name in ((black_id, BLACK_NAME), (white_id, WHITE_NAME)):
                if result.winner_id is None:
                    perspective = Result.DRAW.value
                elif result.winner_id == pid:
                    perspective = Result.WIN.value
                else:
                    perspective = Result.LOSE.value
                self._send(
                    pid,
                    end_msg(
                        game_id,
                        perspective,
                        reason,
                        winner_color,
                        len(moves),
                        moves,
                    ),
                )
        except Exception:
            pass

        return result

    # ------------------------------------------------------------------ 辅助
    def _send(self, player_id: str, msg: Dict[str, Any]) -> None:
        try:
            self.server.send(player_id, msg)
        except Exception:
            # 发送失败通常意味着断线；这里静默，由 recv 判定。
            pass

    def _emit_clock(
        self,
        game_id: str,
        turn_color: str,
        clock: ChessClock,
        black_id: str,
        white_id: str,
    ) -> None:
        if self.on_clock is None:
            return
        try:
            self.on_clock(
                game_id,
                turn_color,
                clock.snapshot(black_id),
                clock.snapshot(white_id),
            )
        except Exception:
            pass
