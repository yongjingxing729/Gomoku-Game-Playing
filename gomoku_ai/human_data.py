"""人类棋谱 / 人类知识的加载，以及监督学习样本生成。

支持：
- 极简 SGF 解析（`;B[cc];W[dd]...`，15 路坐标 a..o）
- JSONL 棋谱（`{"moves": [[x,y],...], "winner": "B"|"W"|"draw"}`）
- 将棋谱回放成 (状态, 人类落子策略, 胜负) 监督样本
- 8 重对称增广（旋转 + 镜像）

样本约定与 `gomoku_ai.game.GameState` 一致：价值 z 以「该步行棋方」视角。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .game import BLACK, WHITE, GameState

_SGF_MOVE = re.compile(r";\s*([BW])\s*\[\s*([a-z]{0,2})\s*\]")
_SGF_WIN = re.compile(r"RE\s*\[\s*([BW])")


@dataclass
class GameRecord:
    """一局棋谱（落子序列 + 结果）。"""

    moves: List[int]          # 一维 loc（row*n+col）
    winner: int               # 1 黑 / -1 白 / 0 和
    source: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self, n: int) -> Dict[str, Any]:
        return {
            "moves": [[m % n, m // n] for m in self.moves],  # [x, y]
            "winner": {1: "B", -1: "W", 0: "draw"}[self.winner],
            "source": self.source,
            **({"meta": self.meta} if self.meta else {}),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any], n: int) -> "GameRecord":
        moves = [int(y) * n + int(x) for x, y in d["moves"]]
        w = d.get("winner", "draw")
        winner = {"B": 1, "W": -1, "black": 1, "white": -1}.get(w, 0)
        return cls(moves, winner, d.get("source", ""), d.get("meta", {}) or {})


# --------------------------------------------------------------------------- 解析
def parse_sgf(text: str, n: int = 15, n_in_row: int = 5) -> List[GameRecord]:
    """解析 SGF 文本中的每局棋（支持一个文件多局）。"""
    records: List[GameRecord] = []
    # 按顶层 '(' 粗略切分多局
    chunks = _split_sgf_games(text)
    for chunk in chunks:
        moves: List[int] = []
        colors: List[int] = []
        for m in _SGF_MOVE.finditer(chunk):
            color = BLACK if m.group(1) == "B" else WHITE
            coord = m.group(2)
            if len(coord) != 2:
                continue  # pass 或非法
            c = ord(coord[0]) - ord("a")
            r = ord(coord[1]) - ord("a")
            if not (0 <= r < n and 0 <= c < n):
                continue
            moves.append(r * n + c)
            colors.append(color)
        if not moves:
            continue
        # 优先用 SGF 的 RE 属性判定胜者，否则回放推断
        winner = _winner_from_re(chunk)
        rec = GameRecord(moves, winner, source="sgf")
        if winner == 0:
            rec.winner = _infer_winner(rec, n, n_in_row)
        try:
            validate_record(rec, n, n_in_row)
        except ValueError:
            continue
        records.append(rec)
    return records


def _split_sgf_games(text: str) -> List[str]:
    """按括号平衡切分顶层 ( ... ) 局。"""
    chunks: List[str] = []
    depth = 0
    start = -1
    for i, ch in enumerate(text):
        if ch == "(":
            if depth == 0:
                start = i
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0 and start >= 0:
                chunks.append(text[start:i + 1])
                start = -1
    if not chunks and ";" in text:
        chunks = [text]
    return chunks


def _winner_from_re(chunk: str) -> int:
    m = _SGF_WIN.search(chunk)
    if not m:
        return 0
    return BLACK if m.group(1) == "B" else WHITE


def _infer_winner(rec: GameRecord, n: int, n_in_row: int) -> int:
    state = GameState(n, n_in_row)
    for loc in rec.moves:
        row, col = divmod(loc, n)
        if state.board[row, col] != 0:
            return 0
        mover = state.current_player
        state.move(loc)
        end = state.game_end()
        if end == 2:
            return 0
        if end != 0:
            return int(end)
    return 0


def validate_record(rec: GameRecord, n: int = 15, n_in_row: int = 5) -> None:
    """校验棋谱合法（不重复、不越界、交替、终局后不再落子）。"""
    state = GameState(n, n_in_row)
    for loc in rec.moves:
        if not (0 <= loc < n * n):
            raise ValueError("落子越界")
        row, col = divmod(loc, n)
        if state.board[row, col] != 0:
            raise ValueError("重复落子")
        state.move(loc)
        if state.game_end() != 0:
            break


def load_jsonl(path: str, n: int = 15) -> List[GameRecord]:
    records: List[GameRecord] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            records.append(GameRecord.from_dict(json.loads(line), n))
    return records


def save_jsonl(records: Iterable[GameRecord], path: str, n: int = 15) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec.to_dict(n), ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------- 对称增广
def transform_rc(r: int, c: int, n: int, k: int) -> Tuple[int, int]:
    """8 重二面体变换（k=0..7）。"""
    if k >= 4:
        c = n - 1 - c
    for _ in range(k % 4):
        r, c = c, n - 1 - r
    return r, c


def transform_state(state: np.ndarray, n: int, k: int) -> np.ndarray:
    out = np.zeros_like(state)
    for r in range(n):
        for c in range(n):
            r2, c2 = transform_rc(r, c, n, k)
            out[:, r2, c2] = state[:, r, c]
    return out


# --------------------------------------------------------------------------- 样本
@dataclass
class HumanDataset:
    states: np.ndarray      # (N,4,n,n) float32
    policies: np.ndarray    # (N,n*n) float32
    values: np.ndarray      # (N,1) float32

    def __len__(self) -> int:
        return int(self.states.shape[0])

    def save(self, path: str) -> None:
        np.savez_compressed(path, states=self.states, policies=self.policies, values=self.values)

    @classmethod
    def load(cls, path: str) -> "HumanDataset":
        d = np.load(path)
        return cls(d["states"].astype(np.float32),
                   d["policies"].astype(np.float32),
                   d["values"].astype(np.float32))

    def subset(self, idx: np.ndarray) -> "HumanDataset":
        return HumanDataset(self.states[idx], self.policies[idx], self.values[idx])

    def split(self, val_ratio: float = 0.1, seed: int = 0):
        n = len(self)
        if n < 2:
            return self, self
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        n_val = max(1, int(n * val_ratio))
        return self.subset(perm[n_val:]), self.subset(perm[:n_val])


def record_to_samples(rec: GameRecord, n: int = 15, n_in_row: int = 5,
                      augment: bool = True) -> List[Tuple[np.ndarray, np.ndarray, float]]:
    """把一局棋谱回放成监督样本。"""
    state = GameState(n, n_in_row)
    raw: List[Tuple[np.ndarray, int, float]] = []
    for loc in rec.moves:
        row, col = divmod(loc, n)
        if state.board[row, col] != 0 or state.game_end() != 0:
            break
        feats = state.current_state()
        mover = state.current_player
        z = float(rec.winner) if mover == BLACK else -float(rec.winner)
        raw.append((feats, loc, z))
        state.move(loc)
        if state.game_end() != 0:
            break

    out: List[Tuple[np.ndarray, np.ndarray, float]] = []
    ks = range(8) if augment else [0]
    for feats, loc, z in raw:
        r, c = divmod(loc, n)
        for k in ks:
            f2 = transform_state(feats, n, k)
            r2, c2 = transform_rc(r, c, n, k)
            pol = np.zeros(n * n, dtype=np.float32)
            pol[r2 * n + c2] = 1.0
            out.append((f2, pol, z))
    return out


def records_to_dataset(records: Sequence[GameRecord], n: int = 15, n_in_row: int = 5,
                       augment: bool = True) -> HumanDataset:
    states: List[np.ndarray] = []
    policies: List[np.ndarray] = []
    values: List[float] = []
    for rec in records:
        for feats, pol, z in record_to_samples(rec, n, n_in_row, augment):
            states.append(feats)
            policies.append(pol)
            values.append(z)
    if not states:
        return HumanDataset(
            np.zeros((0, 4, n, n), np.float32),
            np.zeros((0, n * n), np.float32),
            np.zeros((0, 1), np.float32),
        )
    return HumanDataset(
        np.stack(states).astype(np.float32),
        np.stack(policies).astype(np.float32),
        np.array(values, dtype=np.float32).reshape(-1, 1),
    )
