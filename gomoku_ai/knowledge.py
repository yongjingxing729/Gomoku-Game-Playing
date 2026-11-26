"""人类五子棋知识（开局棋谱 + 下棋思路）的种子实现。

说明：
- `OPENING_LINES` 收录若干人类常用开局起手（freestyle 15 路），作为「棋谱」种子。
- `HumanKnowledgeTeacher` 把人类总结的攻防优先级（能五连就赢 → 堵五连 → 活四 →
  冲四 → 活三 → … → 中心/相邻）实现成规则教师，用于生成「下棋思路」监督数据。
- `generate_knowledge_records` 用开局 + 教师对弈生成完整、有胜负的棋谱，供 SFT 预训练。

真实训练建议把大规模人类棋谱（SGF/GMK/JSONL）放进 `data/human/`，
再用 `human_data` 的加载器合并；本模块提供的是无需外部数据即可跑的种子。
"""

from __future__ import annotations

import random
from typing import List, Optional, Tuple

from .game import GameState
from .human_data import (
    GameRecord,
    HumanDataset,
    records_to_dataset,
    validate_record,
)

DIRS = ((0, 1), (1, 0), (1, 1), (1, -1))

# 人类常用开局起手（x, y），按黑先白后交替；仅作前缀种子，后续由教师续弈。
OPENING_LINES: List[Tuple[str, List[Tuple[int, int]]]] = [
    ("center", [(7, 7), (7, 8), (8, 7), (6, 7), (8, 8), (6, 8)]),
    ("diagonal", [(7, 7), (8, 8), (7, 8), (6, 6), (8, 7), (6, 7)]),
    ("straight", [(7, 7), (7, 8), (8, 7), (6, 6), (9, 7), (8, 8)]),
    ("flower", [(7, 7), (8, 8), (8, 7), (7, 8), (9, 9), (6, 6)]),
    ("cloud", [(7, 7), (8, 8), (6, 6), (7, 8), (5, 5), (9, 9)]),
    ("star", [(7, 7), (8, 8), (6, 8), (8, 6), (7, 8), (9, 9)]),
    ("cross", [(7, 7), (7, 8), (8, 8), (6, 7), (8, 7), (6, 8)]),
    ("side", [(7, 7), (6, 7), (7, 8), (8, 8), (6, 8), (9, 9)]),
]


def _window(state: GameState, r: int, c: int, color: int, dr: int, dc: int) -> str:
    """以 (r,c) 为假定落子点，沿 (dr,dc) 取 9 格：1=己方 0=空 2=对方/边界。"""
    n = state.n
    chars = []
    for k in range(-4, 5):
        rr, cc = r + dr * k, c + dc * k
        if not (0 <= rr < n and 0 <= cc < n):
            chars.append("2")
        elif k == 0:
            chars.append("1")
        else:
            v = state.board[rr, cc]
            chars.append("1" if v == color else ("0" if v == 0 else "2"))
    return "".join(chars)


def _pattern_value(s: str) -> float:
    if "11111" in s:
        return 1e9
    if "011110" in s:
        return 1e7
    for p in ("11110", "01111", "11011", "10111", "11101"):
        if p in s:
            return 1e6
    for p in ("011100", "001110", "011010", "010110"):
        if p in s:
            return 1e5
    if "111" in s:
        return 1e4
    if "11" in s:
        return 1e3
    if "1" in s:
        return 10.0
    return 0.0


def _cell_score(state: GameState, loc: int, color: int) -> float:
    r, c = divmod(loc, state.n)
    vals = [_pattern_value(_window(state, r, c, color, dr, dc)) for dr, dc in DIRS]
    total = sum(vals)
    # 双威胁（双三/双四）是五子棋取胜关键，额外加权。
    threats = sum(1 for v in vals if v >= 1e4)
    if threats >= 2:
        total += 5e6 * (threats - 1)
    return total


class HumanKnowledgeTeacher:
    """人类攻防思路的规则教师（用于生成监督数据，不用于正式对弈）。"""

    def __init__(self, n: int = 15, n_in_row: int = 5, seed: Optional[int] = None) -> None:
        self.n = n
        self.n_in_row = n_in_row
        self.rng = random.Random(seed)

    def _winning_moves(self, state: GameState, color: int) -> List[int]:
        out = []
        for loc in state.availables:
            if state.is_win_at(loc, color):
                out.append(loc)
        return out

    def choose(self, state: GameState, epsilon: float = 0.0) -> int:
        me = state.current_player
        opp = -me
        # 1) 能赢就赢
        wins = self._winning_moves(state, me)
        if wins:
            return wins[0]
        # 2) 堵对方一步胜
        blocks = self._winning_moves(state, opp)
        if blocks:
            return blocks[0]
        # 3) 候选点：已有棋子附近 2 格
        n = self.n
        near = set()
        for i, v in enumerate(state.board.flat):
            if v != 0:
                r, c = divmod(int(i), n)
                for dr in range(-2, 3):
                    for dc in range(-2, 3):
                        rr, cc = r + dr, c + dc
                        if 0 <= rr < n and 0 <= cc < n and state.board[rr, cc] == 0:
                            near.add(rr * n + cc)
        cands = sorted(near) if near else [ (n // 2) * n + n // 2 ]
        if not cands:
            cands = list(state.availables)

        # 4) 攻防打分 + 中心/相邻
        center = n // 2
        best: List[Tuple[float, int]] = []
        for loc in cands:
            r, c = divmod(loc, n)
            attack = _cell_score(state, loc, me)
            defend = _cell_score(state, loc, opp)
            center_bonus = (2 * center - (abs(r - center) + abs(c - center))) * 30.0
            adj = 0
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < n and 0 <= cc < n and state.board[rr, cc] != 0:
                        adj += 15
            best.append((attack + 0.85 * defend + center_bonus + adj, loc))
        best.sort(reverse=True)

        if epsilon > 0 and self.rng.random() < epsilon:
            top = best[: min(5, len(best))]
            return self.rng.choice(top)[1]
        return best[0][1]


def generate_knowledge_records(n_games: int = 48, n: int = 15, n_in_row: int = 5,
                               seed: int = 0, max_moves: int = 225) -> List[GameRecord]:
    """用「开局种子 + 规则教师对弈」生成有胜负的棋谱。"""
    random.seed(seed)
    teacher = HumanKnowledgeTeacher(n, n_in_row, seed=seed)
    records: List[GameRecord] = []

    for idx in range(n_games):
        prefix: List[Tuple[int, int]] = []
        if idx < len(OPENING_LINES) * 3:
            prefix = list(OPENING_LINES[idx % len(OPENING_LINES)][1])

        state = GameState(n, n_in_row)
        moves_loc: List[int] = []
        ok = True
        for x, y in prefix:
            if not (0 <= x < n and 0 <= y < n):
                ok = False
                break
            loc = y * n + x
            if state.board[y, x] != 0 or state.game_end() != 0:
                ok = False
                break
            state.move(loc)
            moves_loc.append(loc)
        if not ok:
            state = GameState(n, n_in_row)
            moves_loc = []

        step = len(moves_loc)
        while state.game_end() == 0 and step < max_moves:
            eps = 0.10 if step < 8 else 0.04
            loc = teacher.choose(state, epsilon=eps)
            moves_loc.append(loc)
            state.move(loc)
            step += 1

        end = state.game_end()
        if end == 0:
            continue
        winner = 0 if end == 2 else int(end)
        rec = GameRecord(moves=moves_loc, winner=winner, source="knowledge")
        try:
            validate_record(rec, n, n_in_row)
        except ValueError:
            continue
        records.append(rec)
    return records


def build_knowledge_dataset(n_games: int = 48, n: int = 15, n_in_row: int = 5,
                            seed: int = 0, augment: bool = True) -> HumanDataset:
    records = generate_knowledge_records(n_games, n, n_in_row, seed)
    return records_to_dataset(records, n, n_in_row, augment=augment)
