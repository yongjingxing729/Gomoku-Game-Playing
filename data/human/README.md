# 人类棋谱数据目录

把人类五子棋棋谱放在本目录（支持递归子目录），`build_pretrain_dataset` 会自动加载并
转换成 SFT 监督样本。支持两种格式：

## 1) SGF（推荐）

标准 SGF 着法序列，15 路坐标 `a..o`（`[列][行]`）：

```
(;GM[1]FF[4]SZ[15]RE[B+]
;B[hh];W[hi];B[gh];W[ii];B[fh];W[ji];B[eh];W[ki];B[dh])
```

- 一个文件可包含多局（多个顶层 `(...)`）。
- `RE[B+]` / `RE[W+]` 用于判定胜者；没有则按回放推断。
- 只用 `;B[xx]` / `;W[xx]` 着法；其他属性忽略。

## 2) JSONL（每行一局）

```json
{"moves": [[7, 7], [7, 8], [8, 8]], "winner": "B", "source": "human"}
```

- `moves`：`[x, y]`，x=列 0..14，y=行 0..14，黑先白后交替。
- `winner`：`"B"` / `"W"` / `"draw"`。
- 非法棋谱（重复落子、提前五连后仍落子）会被跳过。

## 3) 数据来源建议

- Gomocup / Renju 公开棋谱库（GMK、SGF）；
- 人类高手对局导出（如 15×15 freestyle / renju 棋谱）；
- 自建标注数据。

## 4) 没有外部数据也能跑

`python -m gomoku_ai pretrain` 会自动加入 `gomoku_ai/knowledge.py` 中
「人类开局 + 攻防思路」规则教师生成的种子数据（`--knowledge-games` 控制局数），
所以即使本目录为空，SFT 预训练也能完整跑通。

## 5) 验证

```bash
python -m gomoku_ai pretrain --knowledge-games 20 --epochs 5
```

输出会打印「预训练样本数」，确认数据被正确加载。
