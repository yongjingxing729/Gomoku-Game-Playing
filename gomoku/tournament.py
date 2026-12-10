"""循环赛：RoundRobin 赛程生成 + TournamentManager 执行与积分。

- `RoundRobin`：给定选手顺序生成赛程；每对选手 `games_per_pair` 局（交换先后手）。
- `TournamentManager`：在 worker 线程顺序执行每局，调用 `MatchReferee` 裁判，
  维护积分榜并对外发事件。与具体 server 解耦：注入一个提供 `send`/`recv`/
  `is_connected`/`player_name` 接口的 server 与选手列表即可（便于测试）。
"""

from __future__ import annotations

import queue
import threading
import time
from typing import Any, Dict, List, Optional

from .constants import (
    DEFAULT_BYO_YOMI_MS,
    DEFAULT_GAMES_PER_PAIR,
    DEFAULT_MAIN_TIME_MS,
    DEFAULT_MAX_MOVE_TIME_MS,
)
from .referee import MatchReferee, MatchResult

SCORE_WIN = 1.0
SCORE_DRAW = 0.5
SCORE_LOSS = 0.0


class RoundRobin:
    """单循环赛程生成器。"""

    def __init__(self, players: List[str], games_per_pair: int = DEFAULT_GAMES_PER_PAIR) -> None:
        self.players = list(players)
        self.games_per_pair = games_per_pair

    def schedule(self) -> List[tuple[str, str]]:
        """返回 [(black_id, white_id), ...]；奇数人自动轮空（加虚拟选手）。"""
        players = list(self.players)
        n = len(players)
        if n < 2:
            return []
        if n % 2 == 1:
            players.append(None)  # 轮空占位
        rounds = len(players) - 1
        half = len(players) // 2
        games: List[tuple[str, str]] = []
        for _ in range(rounds):
            for i in range(half):
                a = players[i]
                b = players[len(players) - 1 - i]
                if a is None or b is None:
                    continue
                for g in range(self.games_per_pair):
                    if g % 2 == 0:
                        games.append((a, b))
                    else:
                        games.append((b, a))
            # 固定首位，旋转其余（标准 circle 方法）。
            players = [players[0], players[-1]] + players[1:-1]
        return games


class TournamentManager:
    """顺序执行循环赛并维护积分榜。"""

    def __init__(
        self,
        server: Any,
        players: Optional[List[str]] = None,
        games_per_pair: int = DEFAULT_GAMES_PER_PAIR,
        move_time_ms: Optional[int] = None,
        total_time_ms: Optional[int] = None,
        main_time_ms: Optional[int] = None,
        max_move_time_ms: Optional[int] = None,
        byo_yomi_ms: int = DEFAULT_BYO_YOMI_MS,
        record_store: Any = None,
    ) -> None:
        self.server = server
        self.players = list(players) if players else []
        self.games_per_pair = games_per_pair
        # 棋谱归档：传入 GameStore 后，每局结束自动落盘，供后训练使用。
        self.record_store = record_store

        # ---- 新旧时限参数兼容映射 ----
        if max_move_time_ms is None:
            max_move_time_ms = (
                move_time_ms if move_time_ms is not None else DEFAULT_MAX_MOVE_TIME_MS
            )
        if main_time_ms is None:
            if total_time_ms is not None:
                main_time_ms = total_time_ms
                if main_time_ms <= 0:
                    main_time_ms = 0
                    byo_yomi_ms = max_move_time_ms
            else:
                main_time_ms = DEFAULT_MAIN_TIME_MS
        self.main_time_ms = main_time_ms
        self.max_move_time_ms = max_move_time_ms
        self.byo_yomi_ms = byo_yomi_ms

        self.events: "queue.Queue[tuple[str, Any]]" = queue.Queue()
        self.standings: Dict[str, Dict[str, Any]] = self._init_standings()
        self._head_to_head: Dict[str, Dict[str, float]] = {p: {} for p in self.players}

        self._worker: Optional[threading.Thread] = None
        self._running = False
        self._paused = False
        self._stop_requested = False
        self._game_counter = 0

        self.referee = MatchReferee(server, on_move=self._on_move, on_clock=self._on_clock)

    # ------------------------------------------------------------------ 积分
    def _init_standings(self) -> Dict[str, Dict[str, Any]]:
        return {
            p: {"score": 0.0, "wins": 0, "losses": 0, "draws": 0, "games": 0}
            for p in self.players
        }

    def reset(self) -> None:
        """清空积分与赛果，回到未开始状态（停止当前 worker）。"""
        self.stop()
        self.standings = self._init_standings()
        self._head_to_head = {p: {} for p in self.players}
        self._game_counter = 0
        self._stop_requested = False
        self._paused = False

    # ------------------------------------------------------------------ 控制
    def start(self) -> None:
        """在后台线程开始执行。"""
        if self._running:
            return
        self._stop_requested = False
        self._paused = False
        self._running = True
        self._worker = threading.Thread(target=self._execute, daemon=True)
        self._worker.start()

    def run(self) -> None:
        """在当前线程阻塞执行整场循环赛（供 CLI / 测试）。"""
        if self._running:
            raise RuntimeError("循环赛已在运行")
        self._running = True
        self._stop_requested = False
        self._paused = False
        try:
            self._execute()
        finally:
            self._running = False

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    def stop(self) -> None:
        """请求停止（在两局之间生效）。"""
        self._stop_requested = True
        self._paused = False

    def join(self, timeout: Optional[float] = None) -> None:
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout)

    @property
    def is_running(self) -> bool:
        return self._running

    # ------------------------------------------------------------------ 执行
    def _execute(self) -> None:
        schedule = RoundRobin(self.players, self.games_per_pair).schedule()
        self._emit("standings", self.standings_snapshot())
        for black, white in schedule:
            if self._stop_requested:
                break
            while self._paused and not self._stop_requested:
                time.sleep(0.05)

            self._game_counter += 1
            game_id = f"g-{self._game_counter:04d}"
            self._emit("match_started", {"game_id": game_id, "black": black, "white": white})

            result = self._play_one(game_id, black, white)
            self._record(result)
            self._emit("match_finished", {"game_id": game_id, "result": result})
            self._emit("standings", self.standings_snapshot())

        self._emit("tournament_finished", {"standings": self.standings_snapshot()})
        self._running = False

    def _play_one(self, game_id: str, black: str, white: str) -> MatchResult:
        """执行一局；断线选手其剩余局直接判负。"""
        black_ok = self.server.is_connected(black)
        white_ok = self.server.is_connected(white)

        if not black_ok and not white_ok:
            # 双方都断线，判和（无人得分）。
            return MatchResult(None, "disconnect", 0, [], black, white)
        if not black_ok:
            return MatchResult(white, "disconnect", 0, [], black, white, "white")
        if not white_ok:
            return MatchResult(black, "disconnect", 0, [], black, white, "black")

        return self.referee.run(
            game_id,
            black,
            white,
            main_time_ms=self.main_time_ms,
            max_move_time_ms=self.max_move_time_ms,
            byo_yomi_ms=self.byo_yomi_ms,
        )

    def _record(self, result: MatchResult) -> None:
        for pid in (result.black_id, result.white_id):
            self.standings[pid]["games"] += 1
        if result.winner_id is None:
            for pid in (result.black_id, result.white_id):
                self.standings[pid]["draws"] += 1
                self.standings[pid]["score"] += SCORE_DRAW
            self._add_h2h(result.black_id, result.white_id, SCORE_DRAW)
            self._add_h2h(result.white_id, result.black_id, SCORE_DRAW)
        else:
            loser = result.white_id if result.winner_id == result.black_id else result.black_id
            self.standings[result.winner_id]["wins"] += 1
            self.standings[result.winner_id]["score"] += SCORE_WIN
            self.standings[loser]["losses"] += 1
            self.standings[loser]["score"] += SCORE_LOSS
            self._add_h2h(result.winner_id, loser, SCORE_WIN)
            self._add_h2h(loser, result.winner_id, SCORE_LOSS)

        if self.record_store is not None and result.move_count > 0:
            try:
                self.record_store.add_match(
                    result,
                    black_name=self.server.player_name(result.black_id),
                    white_name=self.server.player_name(result.white_id),
                    source="tournament",
                )
            except Exception:
                pass

    def _add_h2h(self, a: str, b: str, points: float) -> None:
        self._head_to_head.setdefault(a, {})[b] = self._head_to_head[a].get(b, 0.0) + points

    def _on_move(self, game_id: str, board_str: str, last_move: Dict[str, Any], winning_line: Any) -> None:
        self._emit(
            "move_played",
            {"game_id": game_id, "board": board_str, "last_move": last_move, "winning_line": winning_line},
        )

    def _on_clock(
        self,
        game_id: str,
        turn_color: str,
        black_snapshot: Dict[str, Any],
        white_snapshot: Dict[str, Any],
    ) -> None:
        self._emit(
            "clock",
            {
                "game_id": game_id,
                "turn": turn_color,
                "black": black_snapshot,
                "white": white_snapshot,
            },
        )

    # ------------------------------------------------------------------ 排序
    def standings_snapshot(self) -> List[Dict[str, Any]]:
        """返回按 积分↓ → 胜场↓ → 直胜分↓ → 名字 排序的积分榜快照。"""
        order = self._ranked_players()
        out: List[Dict[str, Any]] = []
        for rank, pid in enumerate(order, start=1):
            st = self.standings[pid]
            out.append(
                {
                    "rank": rank,
                    "player_id": pid,
                    "name": self.server.player_name(pid),
                    "score": st["score"],
                    "wins": st["wins"],
                    "losses": st["losses"],
                    "draws": st["draws"],
                    "games": st["games"],
                }
            )
        return out

    def _ranked_players(self) -> List[str]:
        players = list(self.players)

        def score_key(pid: str) -> tuple:
            return (-self.standings[pid]["score"], -self.standings[pid]["wins"])

        players.sort(key=lambda p: (score_key(p), p))

        # 对 (积分, 胜场) 完全相同的组，用组内直胜分二次排序。
        ranked: List[str] = []
        i = 0
        while i < len(players):
            j = i
            while j < len(players) and score_key(players[j]) == score_key(players[i]):
                j += 1
            group = players[i:j]
            if len(group) > 1:
                group.sort(key=lambda p: (-self._direct_score(p, group), p))
            ranked.extend(group)
            i = j
        return ranked

    def _direct_score(self, pid: str, group: List[str]) -> float:
        return sum(self._head_to_head.get(pid, {}).get(q, 0.0) for q in group if q != pid)

    # ------------------------------------------------------------------ 事件
    def _emit(self, event_type: str, data: Any) -> None:
        self.events.put((event_type, data))

    def next_event(self, timeout: Optional[float] = None) -> Optional[tuple[str, Any]]:
        try:
            return self.events.get(timeout=timeout)
        except queue.Empty:
            return None
