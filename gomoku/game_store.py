"""对局棋谱归档：每局结束追加一行 JSONL，供后训练（SFT/RL/复盘）使用。

格式与 `gomoku_ai.human_data` 兼容：

```json
{"moves": [[7, 7], [7, 8]], "winner": "B", "black": "内置AI", "white": "张三",
 "reason": "five", "source": "tournament", "time": 1730000000}
```

`moves` 为 `[x, y]`（x=列，y=行），`winner` 为 `"B"` / `"W"` / `"draw"`。
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


class GameStore:
    def __init__(self, path: Optional[str] = None) -> None:
        self.path = str(path) if path else str(repo_root() / "data" / "games" / "tournament.jsonl")

    def add(
        self,
        moves: Iterable[Sequence[int]],
        winner: str,
        black: str = "",
        white: str = "",
        reason: str = "",
        source: str = "",
    ) -> None:
        rec = {
            "moves": [[int(m[0]), int(m[1])] for m in moves],
            "winner": winner,
            "black": black,
            "white": white,
            "reason": reason,
            "source": source,
            "time": int(time.time()),
        }
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def add_match(self, result, black_name: str = "", white_name: str = "",
                  source: str = "tournament") -> None:
        """把 `referee.MatchResult` 写入归档。"""
        if result.winner_id is None:
            winner = "draw"
        elif result.winner_id == result.black_id:
            winner = "B"
        else:
            winner = "W"
        moves: List[Tuple[int, int]] = [(int(m[0]), int(m[1])) for m in result.moves]
        self.add(moves, winner, black_name, white_name, result.reason, source)
