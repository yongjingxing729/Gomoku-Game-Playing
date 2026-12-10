# 后训练：质量奖励 + Expert Iteration + 棋谱自学习

> 目标不是“让模型赢”，而是让模型**把每一步都下得更好、更享受对弈本身**，
> 赢是顺其自然的附赠荣誉。代码：`gomoku_ai/reward.py`、`gomoku_ai/posttrain.py`、
> `gomoku_ai/mcts.py:get_action_info`。

---

## 1. 核心思想

传统 AlphaZero 的价值目标是“最终输赢 z”（稀疏、只认胜负）；这会让模型功利于赢，
甚至为了一个遥远的赢面走得不自然。我们换成**过程监督（process supervision）**：

> 每一步都给一个“这步下得好不好”的即时奖励，胜负只占很小权重。

这与前沿结论一致：**过程监督优于结果监督**（Lightman et al. 2023），
**步级质量标签可以自动生成**（Math-Shepherd, Wang et al. 2024）。

## 2. 奖励设计：五分量“博弈乐趣”奖励

定义在 `gomoku_ai/reward.py`，从**当前行棋方视角**：

| 分量 | 含义 | 权重（默认） | 思想来源 |
|---|---|---|---|
| `q_adv` | 这步的 Q 相对同局面所有候选着（MCTS 访问分布加权均值）的**组内相对优势** | 0.5 | GRPO（Shao 2024；DeepSeek-R1） |
| `ΔV` | 这一手让局面**变好多少**（mover 视角价值增量） | 0.5 | advantage/value improvement |
| `γΦ(s')−Φ(s)` | 威胁势函数塑形（活四/活三等） | 0.05 | Potential-based shaping（Ng et al. 1999） |
| `regret` | 距“最优着”差多少（≤0，惩罚漏杀/漏防） | 0.3 | regret / process penalty |
| `terminal` | 终局 ±1（**刻意压低**，附赠荣誉） | 0.5 | outcome bonus（弱信号） |

```
r_t = w_q·q_adv + w_v·ΔV + w_p·(γΦ(s')−Φ(s)) + w_r·regret + w_t·terminal
```

要点：

- **`q_adv` 是 GRPO 的“组内比较”在棋盘上的落地**：把“同一局面下所有候选着”当作一个
  group，用 MCTS 的 Q 值做组内基线，**不需要单独训练 reward model / critic**，
  正好符合 GRPO“无需独立 critic、组内相对”的设计。
- **前四项都在过程层**奖励“每步下得好”，所以模型被引导去**追求对弈质量**，
  而不是只盯终局；`w_terminal` 可压到 0，验证见 `tests/test_reward.py`。
- 各权重都能用 CLI 调（`--w-quality/--w-value-gain/--w-potential/--w-regret/--w-terminal`）。

## 3. 训练目标

每轮自对弈用 MCTS 采样，每步记录 `(s, π, a, Q, V)`：

- **策略目标**：MCTS 访问分布 π（Expert Iteration，Anthony et al. 2017）——
  把“搜索的结果”蒸馏进网络。
- **价值目标**：`GAE(质量奖励)` 的回报（Schulman et al. 2016）——
  价值头学会的“好不好”，不是“会不会赢”。
- **正则**：策略熵项 + 对热启动模型的 **KL 锚定**（防自对弈漂移 / mode collapse）。

损失 ≈ `策略CE(·, π) + 价值MSE(·, GAE(r)) + λ·熵 + β·KL(·‖ref)`。

## 4. 棋谱自学习（闭环）

1. 每轮自对弈的高质量对局 → 追加进 `data/games/selfplay.jsonl`（`GameStore`）；
2. `build_pretrain_dataset` 会扫描 `data/human/` 与 `data/games/`；
3. 下一轮热启动时 `pretrain` 把这些**自己的实战棋谱**回灌为 SFT 监督样本；
4. 于是「打棋 → 存谱 → 学谱 → 更强 → 再打棋」形成自学习闭环。

这套“边打边学、用自己的棋谱继续训”对应 RFT / 自提升（self-improving）思路。

## 5. 与前两个训练入口的关系

| 入口 | 定位 | 价值目标 |
|---|---|---|
| `pretrain` | SFT 预训练 | 人类/教师棋谱的 (π, z) |
| `train` | AlphaZero 自对弈 | 稀疏胜负 z + SFT 混合 + 复盘 |
| `ppo` | PPO + 势塑形 | 势塑形 + 结果 |
| **`posttrain`** | **过程监督 + Expert Iteration + 自学习** | **五分量质量奖励的 GAE 回报** |

`posttrain` 是**能力增强的重点**：它直接优化“模型本身”的策略/价值质量，
而不是靠外部搜索引擎（外部搜索只是采样器与评估器）。

## 6. 运行

```bash
# 从已训练模型继续后训练（推荐）
python -m gomoku_ai posttrain --resume models/current.npz \
    --filters 16 --blocks 2 --mcts-playouts 30 \
    --games-per-round 200 --epochs 2 --batch 512 \
    --pretrain-epochs 8 --kl-beta 0.02 \
    --time-budget-sec 7200 --model-dir models/posttrain

# 关键奖励权重（“自由”奖励）
python -m gomoku_ai posttrain ... \
    --w-quality 0.5 --w-value-gain 0.5 --w-potential 0.05 \
    --w-regret 0.3 --w-terminal 0.5

# 只训 1 轮快速冒烟
python -m gomoku_ai posttrain --filters 4 --blocks 1 --mcts-playouts 8 \
    --games-per-round 2 --epochs 1 --batch 64 --pretrain-epochs 0 --kl-beta 0 \
    --eval-every 1 --eval-games 2 --eval-playouts 8 --time-budget-sec 30 --max-rounds 1
```

日志会同时打印 **reward 均值与方差**（`reward +0.006±0.042`），遵循
“监视奖励而非 loss、reward_std 不塌缩”的实践（见 AI-Research-SKILLs 的 GRPO 指南）。

## 7. 诚实边界

- 无 GPU/大量算力时，`posttrain` 只能做“方法正确、规模有限”的验证；要真正逼近
  顶尖棋力，需把 `--mcts-playouts`、网络宽度、`--games-per-round` 放大到云端 GPU。
- 自对弈仍可能 mode collapse（历史已发生过），KL 锚定 + 熵 + reward_std 监控是防线。
- 五子棋是强战术游戏：过程奖励主要提升“每步质量”，终局胜率还受搜索深度与
  VCF/VCT 战术影响，二者应叠加，而非二选一。

## 8. 参考文献（改变了哪个决定）

- **Silver et al. 2018, *A general RL algorithm that masters chess, shogi and Go through self-play***（AlphaZero）— 奠定「自对弈 + MCTS 访问分布当策略目标」骨架。https://www.science.org/doi/10.1126/science.aar6404
- **Anthony et al. 2017, *Thinking Fast and Slow with Deep Learning and Tree Search***（Expert Iteration）— 决定用 MCTS 访问分布蒸馏进策略。https://arxiv.org/abs/1705.08439
- **Shao et al. 2024, *DeepSeekMath***（GRPO）— 决定用“组内相对优势、无独立 critic”设计 `q_adv`。https://arxiv.org/abs/2402.03300
- **DeepSeek-AI 2025, *DeepSeek-R1***（规则奖励 + GRPO）— 决定“自由/多分量奖励 + 不依赖人类偏好标注”。https://arxiv.org/abs/2501.12948
- **Lightman et al. 2023, *Let's Verify Step by Step***（PRM/过程监督）— 决定“奖励每步质量而非只给结果”。https://arxiv.org/abs/2305.20050
- **Wang et al. 2024, *Math-Shepherd***（自动步级标签）— 决定用 MCTS 的 Q 自动生成过程标签。https://arxiv.org/abs/2312.08935
- **Schulman et al. 2016/2017**（GAE / PPO）— 价值目标与策略更新的稳定器。https://arxiv.org/abs/1506.02438 · https://arxiv.org/abs/1707.06347
- **Ng, Harada, Russell 1999, *Policy invariance under reward transformations***（势塑形）— 决定威胁势作为塑形项。https://people.eecs.berkeley.edu/~russell/papers/ml99-shaping.pdf
- **Chu et al. 2025, *SFT Memorizes, RL Generalizes***（RL 泛化论据）— 决定“后训练用 RL/过程奖励增强能力，而非只堆 SFT”。https://arxiv.org/abs/2501.17161
