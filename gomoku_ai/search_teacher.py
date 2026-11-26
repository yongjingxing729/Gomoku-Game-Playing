"""浅层搜索教师（depth-2 negamax），用于生成更强的 SFT 棋谱。

贪心机器人只做 1 层“能赢/堵赢 + 启发式打分”。本教师多看一层（我方落子后，
对方会怎么应），因此能识别并化解对方的双重威胁，棋力明显高于贪心，
适合作为“人类/专家棋谱”的自动生成器（expert iteration 的弱化版）。

用法：
    teacher = SearchTeacher(depth=2, width=8)
    move = teacher.choose(state)          # 返回 loc
    records = generate_search_records(120)
"""

from __future__ import annotations

import random
from typing import List, Optional, Sequence

import numpy as np

from .game import BLACK, GameState
from .human_data import GameRecord, validate_record
from .knowledge import _cell_score
from .process_reward import board_threat


def _near_cells(state: GameState) -> List[int]:
    n = state.n
    near = set()
    for i, v in enumerate(state.board.flat):
        if v != 0:
            r, c = divmod(int(i), n)
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < n and 0 <= cc < n and state.board[rr, cc] == 0:
                        near.add(rr * n + cc)
    if not near:
        return [(n // 2) * n + n // 2]
    return list(near)


def _center_bonus(state: GameState, loc: int) -> float:
    n = state.n
    r, c = divmod(loc, n)
    mid = n // 2
    return (2 * mid - (abs(r - mid) + abs(c - mid))) * 50.0


def _evaluate(state: GameState, me: int) -> float:
    return board_threat(state, me) - board_threat(state, -me) + _center_bonus(state, me)


class SearchTeacher:
    def __init__(self, depth: int = 2, width: int = 8, seed: Optional[int] = None) -> None:
        self.depth = depth
        self.width = width
        self.rng = random.Random(seed)

    # ------------------------------------------------------------------ 候选
    def _top(self, state: GameState, color: int, width: int,
             prior=None) -> List[int]:
        cells = _near_cells(state)
        scored = [
            (_cell_score(state, loc, color) + 0.85 * _cell_score(state, loc, -color), loc)
            for loc in cells
        ]
        scored.sort(reverse=True)
        return [loc for _, loc in scored[:width]]

    # ------------------------------------------------------------------ 出招
    def choose(self, state: GameState, epsilon: float = 0.0, prior=None) -> int:
        me = state.current_player
        # 一步胜
        for loc in state.availables:
            if state.is_win_at(loc, me):
                return loc
        # 堵一步胜
        for loc in state.availables:
            if state.is_win_at(loc, -me):
                return loc

        cands = self._top(state, me, self.width, prior)
        if not cands:
            return int(state.availables[0])
        if epsilon > 0 and self.rng.random() < epsilon:
            return self.rng.choice(cands[: max(2, len(cands) // 2)])

        scored: List[tuple[float, int]] = []
        for loc in cands:
            s1 = state.copy()
            s1.move(loc)
            if s1.game_end() != 0:
                return loc
            replies = self._top(s1, -me, self.width)
            worst = float("inf")
            for oc in replies:
                s2 = s1.copy()
                s2.move(oc)
                end = s2.game_end()
                if end == me:
                    v = 1e12
                elif end == -me:
                    v = -1e12
                elif end == 2:
                    v = 0.0
                else:
                    v = _evaluate(s2, me)
                if v < worst:
                    worst = v
            scored.append((worst, loc))
        best_val = max(v for v, _ in scored)
        tol = 1e-6 * (abs(best_val) + 1.0) + 1e-9
        top = [loc for v, loc in scored if v >= best_val - tol]
        if prior is not None and len(top) > 1:
            # 神经网络只做“同分择优”，不改变搜索结论，避免弱先验稀释棋力。
            return max(top, key=lambda loc: float(prior[loc]))
        return top[0]


def _replay_prefix(prefix: Sequence[tuple[int, int]], n: int, n_in_row: int) -> Optional[GameState]:
    state = GameState(n, n_in_row)
    for x, y in prefix:
        if not (0 <= x < n and 0 <= y < n):
            return None
        loc = y * n + x
        if state.board[y, x] != 0:
            return None
        state.move(loc)
        if state.game_end() != 0:
            return None
    return state


def generate_search_records(n_games: int = 100, n: int = 15, n_in_row: int = 5,
                            depth: int = 2, width: int = 8, seed: int = 0,
                            max_moves: int = 225) -> List[GameRecord]:
    """自对弈生成教师棋谱（用于 SFT）。"""
    teacher = SearchTeacher(depth=depth, width=width, seed=seed)
    records: List[GameRecord] = []
    openings = [
        [(7, 7)],
        [(7, 7), (7, 8), (8, 7)],
        [(7, 7), (8, 8), (7, 8)],
        [(7, 7), (6, 7), (7, 8)],
    ]
    for g in range(n_games):
        prefix = openings[g % len(openings)] if g < len(openings) * 3 else []
        state = _replay_prefix(prefix, n, n_in_row) or GameState(n, n_in_row)
        moves: List[int] = []
        # 重新构造已落子
        if prefix:
            moves = [y * n + x for x, y in prefix]
        step = len(moves)
        while state.game_end() == 0 and step < max_moves:
            eps = 0.05 if step > 8 else 0.12
            loc = teacher.choose(state, epsilon=eps)
            moves.append(loc)
            state.move(loc)
            step += 1
        end = state.game_end()
        if end == 0:
            continue
        winner = 0 if end == 2 else int(end)
        rec = GameRecord(moves=moves, winner=winner, source="search_teacher")
        try:
            validate_record(rec, n, n_in_row)
        except ValueError:
            continue
        records.append(rec)
    return records
