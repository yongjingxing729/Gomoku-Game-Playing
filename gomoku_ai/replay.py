"""优质博弈复盘：持久化保存高质量对局，供后续 SFT / 自模仿学习。

质量分（quality）：
- 有胜负 +100，和棋 +40；
- 长度（越长通常越有内容）+ min(length, 200) * 0.5；
- 只保存长度 >= min_length 的对局，按 quality 保留前 top_k 局。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .game import GameState
from .human_data import GameRecord, HumanDataset, records_to_dataset

WIN_BONUS = 100.0
DRAW_BONUS = 40.0
LENGTH_WEIGHT = 0.5


@dataclass
class ReplayGame:
    moves: List[int]
    winner: int
    quality: float
    source: str = ""

    def to_dict(self, n: int) -> Dict[str, Any]:
        return {
            "moves": [[m % n, m // n] for m in self.moves],
            "winner": {1: "B", -1: "W", 0: "draw"}[self.winner],
            "quality": round(float(self.quality), 3),
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any], n: int) -> "ReplayGame":
        moves = [int(y) * n + int(x) for x, y in d["moves"]]
        w = d.get("winner", "draw")
        winner = {"B": 1, "W": -1, "black": 1, "white": -1}.get(w, 0)
        return cls(moves, winner, float(d.get("quality", 0.0)), d.get("source", ""))


def quality_of(moves: Sequence[int], winner: int) -> float:
    if winner == 0:
        base = DRAW_BONUS
    else:
        base = WIN_BONUS
    return base + min(len(moves), 200) * LENGTH_WEIGHT


class ReplayStore:
    def __init__(self, path: str, n: int = 15, n_in_row: int = 5,
                 top_k: int = 200, min_length: int = 20) -> None:
        self.path = path
        self.n = n
        self.n_in_row = n_in_row
        self.top_k = top_k
        self.min_length = min_length
        self.games: List[ReplayGame] = []
        self.load()

    # ------------------------------------------------------------------ 持久化
    def load(self) -> None:
        self.games = []
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    self.games.append(ReplayGame.from_dict(json.loads(line), self.n))
        except (OSError, ValueError, KeyError):
            self.games = []
        self._trim()

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            for g in self.games:
                f.write(json.dumps(g.to_dict(self.n), ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------ 写入
    def _trim(self) -> None:
        self.games.sort(key=lambda g: g.quality, reverse=True)
        if len(self.games) > self.top_k:
            self.games = self.games[: self.top_k]

    def add(self, record: GameRecord, source: str = "") -> bool:
        """加入一局；若质量不足或未进前 top_k 返回 False。"""
        if len(record.moves) < self.min_length:
            return False
        # 合法性校验（回放）
        state = GameState(self.n, self.n_in_row)
        for loc in record.moves:
            row, col = divmod(loc, self.n)
            if not (0 <= loc < self.n * self.n) or state.board[row, col] != 0:
                return False
            state.move(loc)
        q = quality_of(record.moves, record.winner)
        game = ReplayGame(list(record.moves), record.winner, q, source or record.source)
        self.games.append(game)
        self._trim()
        return game in self.games

    # ------------------------------------------------------------------ 读取
    def __len__(self) -> int:
        return len(self.games)

    def records(self) -> List[GameRecord]:
        return [GameRecord(g.moves, g.winner, g.source) for g in self.games]

    def dataset(self, augment: bool = False) -> HumanDataset:
        return records_to_dataset(self.records(), self.n, self.n_in_row, augment=augment)

    def sample_records(self, k: int) -> List[GameRecord]:
        if not self.games:
            return []
        k = min(k, len(self.games))
        # 按质量加权（简单：前 k 名中随机）
        pool = self.games[: max(k, min(len(self.games), k * 2))]
        return [GameRecord(g.moves, g.winner, g.source) for g in pool[:k]]
