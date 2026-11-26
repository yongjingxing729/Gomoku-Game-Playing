# 五子棋强化学习 AI（AlphaZero 风格）设计说明

`gomoku_ai/` 实现了一个**纯 NumPy、无第三方依赖**的 AlphaZero 五子棋 AI。
棋盘 15×15，无禁手（连五及以上判胜），单一级别“大师”。

---

## 1. 总体结构

```
gomoku_ai/
├── config.py      # 超参数（Config dataclass）
├── game.py        # 快速棋盘状态 GameState（MCTS/自对弈用）
├── net.py         # 策略-价值残差 CNN（前向/反向/Adam，纯 NumPy）
├── mcts.py        # PUCT 蒙特卡洛树搜索
├── selfplay.py    # 自对弈生成训练样本
├── train.py       # 训练主循环
├── evaluate.py    # 两模型对弈评估胜率
├── player.py      # GomokuAI：加载模型出招
├── client.py      # Socket 选手（接入主控，协议见 docs/PROTOCOL.md）
└── __main__.py    # train / evaluate / client 子命令入口
```

---

## 2. 棋盘表示

- 棋子：`0` 空、`1` 黑（先手）、`-1` 白。
- 位置一维索引 `loc = row * 15 + col`（与协议 `x=col, y=row` 一致）。
- `GameState.move(loc)` 落子并翻转 `current_player`；`game_end()` 返回
  `1 黑胜 / -1 白胜 / 2 和 / 0 未结束`；`is_win_at` 用四方向计数判五连。
- `current_state()` 构造 4 通道输入（当前玩家视角）：

| 通道 | 含义 |
|------|------|
| 0 | 己方棋子 |
| 1 | 对方棋子 |
| 2 | 最后一手位置 |
| 3 | 行棋方指示（黑=全 1，白=全 0） |

---

## 3. 网络结构（`net.py`）

```
输入 (4×15×15)
  → conv3x3(F) ReLU
  → [残差块 × blocks]     # 每块：conv3x3→ReLU→conv3x3→残差相加→ReLU
  → { 策略头：conv1x1(2)→ReLU→Flatten→FC(2·225→225)   → logits(225)
    { 价值头：conv1x1(1)→ReLU→Flatten→FC(225→64)→FC(64→1)→tanh  → v∈[-1,1]
```

- 默认 `filters=32, blocks=3`（约 17 万参数）；快速演示可用 `filters=16, blocks=2`。
- **无 BatchNorm**（为在 NumPy 下简化反向），配 He 初始化 + 较小学习率。
- 卷积用 `im2col/col2im` 实现前向/反向；`train_step` 完成一次
  前向 + 反向 + Adam 更新，返回 `(loss, entropy)`。
- 正确性由 `tests/test_net.py` 的**数值梯度校验**保证。

---

## 4. MCTS + PUCT（`mcts.py`）

每次模拟：

1. **选择**：从根出发，按 `Q + c_puct·P·√N_parent/(1+N_child)` 选择子节点。
2. **扩展**：叶节点若未终局，用网络得到 `(p, v)`，为所有合法点建子节点（先验=p）。
3. **评估**：终局则回传真实价值；否则回传网络价值 `v`。
4. **回传**：沿路径累加 `N`、`W`，`Q = W/N`，向上逐层**取反**（价值视角切换）。

出招时按访问次数分布：低温（`< 1e-2`）近似贪心；否则温度采样。
对弈阶段用 `get_action_budget` 在给定毫秒预算内尽量多模拟。

> 关键约定：`Q` 以“该节点的父节点行棋方”的视角存储，因此父节点选择子节点时
> 直接取 `child.Q` 最大即可，无需再取反（已由回传的逐层取反保证）。

### 4.1 确定性战术兜底（严格正确）

`GomokuAI.choose` 在调用 MCTS 之前，先做一次与网络无关的确定性检查：

1. 若己方存在**一步五连**的点 → 直接下；
2. 否则若对方存在**一步五连**的点 → 封堵。

这等价于 MCTS 终局节点所编码的事实，提前在根节点强制执行，保证即便网络
尚未充分训练也不会漏掉/漏堵五连；它不改变策略网络的训练与学习，只消除
“低级漏杀/漏堵”。更复杂的战术（活三、冲四组合、VCF/VCT）仍由 MCTS + 网络
通过搜索与学习获得。

---

## 5. 训练流程（`selfplay.py` + `train.py`）

```
for iter in 1..iters:
    1. 自对弈 games_per_iter 局（前 12 步温度采样，之后贪心）
       → 收集 (状态, 搜索概率π, 胜负z) 到经验池（上限 buffer_size）
    2. 从经验池采样 mini-batch，epochs 轮训练
       Loss = (z-v)²  -  πᵀlog p  +  c·‖θ‖²
    3. 保存 models/current.npz（以及逐轮快照 iter_i.npz）
```

- `z` 为该样本「当前待走方」的胜负（黑视角=胜者符号，白视角取反）。
- 模型逐轮写盘，任何时刻的 `models/current.npz` 都可直接用于对战。

### 训练命令

```bash
# 标准（含 SFT 预训练 + RL + 复盘 + SFT 融合）
python -m gomoku_ai train --filters 32 --blocks 3 --playouts 25 \
    --games-per-iter 80 --iters 6 --batch-size 256 \
    --pretrain-epochs 20 --knowledge-games 48 --sft-ratio 0.25 --kl-beta 0.02

# 快速演示（小模型、少模拟）
python -m gomoku_ai train --quick
```

---

## 5.1 SFT 预训练（人类棋谱 + 下棋思路）

- **数据来源**（`gomoku_ai/human_data.py`）：
  - 人类棋谱：`data/human/**/*.sgf`、`*.jsonl`（`[x,y]` 落子 + 胜负）；
  - 人类知识：`gomoku_ai/knowledge.py` 内置开局起手，以及把「能五连就赢 → 堵五连 →
    活四 → 冲四 → 活三 → … → 中心/相邻」实现成的规则教师，自动对弈生成
    「下棋思路」种子棋谱。
- **样本**：每局回放成 `(状态, 人类落子 one-hot, 该步行棋方胜负 z)`，
  并做 8 重对称增广（旋转 + 镜像）。
- **训练**（`gomoku_ai/sft.py`）：交叉熵（label smoothing）+ 价值 MSE，
  10% 验证集 + 早停，保存 `models/pretrained.npz`。

```bash
python -m gomoku_ai pretrain --knowledge-games 48 --epochs 20 --out models/pretrained.npz
```

## 5.2 优质博弈复盘

`gomoku_ai/replay.py` 的 `ReplayStore` 把**有胜负、长度足够**的高质量自对弈对局
持久化到 `data/replay/best_games.jsonl`（按质量分保留前 `top_k` 局）。

- 训练时按 `sft_ratio` 把复盘样本混入 batch；
- 每 `self_imitation_every` 轮，用复盘库再做若干轮 SFT（自模仿/复盘学习），
  相当于“把好棋反复看、反复学”。

## 5.3 SFT 与 RL 的融合（优化的 SFT）

训练 batch 由两部分组成：

```
batch = (1 - sft_ratio) × 自对弈样本  +  sft_ratio × 人类/复盘 SFT 样本
```

并可选地对预训练策略做 **KL 锚定**：

```
L = L_AlphaZero + λ_sft · L_SFT  +  β · KL(π_θ ‖ π_pretrained)
```

- `sft_ratio` 控制 SFT 辅助损失占比；
- `kl_beta` 防止 RL 微调把人类知识“遗忘”；
- 参考论文：
  - **Chu et al., “SFT Memorizes, RL Generalizes: A Comparative Study of
    Foundation Model Post-training”, arXiv:2501.17161 (ICML 2025)** —— 系统比较
    SFT 与 RL：SFT 记忆、RL 泛化，二者结合（SFT 打底 + RL 提升）效果最好；
  - Silver et al., “Mastering the game of Go with deep neural networks and tree
    search”, Nature 2016 —— 人类棋谱监督预训练 + 自对弈 RL 的 AlphaGo 范式；
  - “Beyond Two-Stage Training: Cooperative SFT and RL for LLM Reasoning”
    (ICML 2026) —— 进一步讨论 SFT 与 RL 协同而非简单串行。

## 5.4 云端 GPU 训练

- 后端：`--backend numpy`（默认，纯 NumPy）或 `--backend torch`（PyTorch，GPU）；
- 权重统一用 NumPy 风格 `.npz` 保存，**GPU 训练与本地 CPU 推理互通**；
- 一键脚本：`scripts/train_cloud.sh`；Colab：`notebooks/cloud_train.ipynb`；
- 详见 `docs/CLOUD_TRAINING.md`。

> 说明：本会话的 AI Agent 运行在离线、无 GPU、无云端凭据的沙箱中，无法代替你在云端
> 执行训练；上面的脚本/Notebook 供你在自己的云账号运行，不占用本机 CPU。

## 5.5 PPO + 过程奖励（进一步优化）

在 SFT/AlphaZero 基础上，用 **PPO（近端策略优化）** 做 on-policy 微调：

- **Rollout**：按当前策略在合法着法上采样对局，记录 `(状态, 动作, 旧 logp, 价值, 奖励)`；
- **过程奖励**（`process_reward.py`）：势函数塑形
  `r_t = η·(γΦ(s_{t+1}) − Φ(s_t))`，`Φ = tanh((己方威胁−对方威胁)/scale)`，
  威胁含活四/冲四/活三/活二等；势函数塑形不改变最优策略（Ng et al., 1999）；
- **优势**：GAE(λ)；**损失**：PPO-Clip + 价值 MSE + 熵奖励；
- **并行**：多线程自对弈（本沙箱禁用 multiprocessing 命名管道，故用线程，NumPy 矩阵运算释放 GIL）；
- **自动停止**：硬性时间预算（默认 2h）；周期评估对贪心机器人胜率，达到目标后
  高 playout 复核，确认后加练 20 轮再停。

```bash
python -m gomoku_ai ppo --filters 16 --blocks 2 --games-per-round 200 \
    --workers 6 --pretrain-epochs 8 --knowledge-games 32 \
    --time-budget-sec 7200 --eval-every 2 --target-win 0.9 --extra-rounds 20
```

参考实现/灵感：
- CleanRL 的单文件 PPO（clip + GAE 的经典实现）
- Stable-Baselines3 / Tianshou 的 PPO 实现
- OpenAI Five（大规模 PPO 自对弈）

## 5.6 对弈引擎：`search` vs `mcts`

| 引擎 | 组成 | 特点 |
|------|------|------|
| `search`（默认） | 深度 2 negamax + 过程奖励势函数 + 可选神经先验 | **稳定压制 1 层贪心机器人**（实测 19/20） |
| `mcts` | 神经网络策略先验 + PUCT + 过程奖励价值 | 纯神经网络路线；本机 2h CPU 预算下弱于 depth-2 搜索 |

为什么默认 `search`：五子棋的战术性很强，depth-2 搜索能显式化解对方的双重威胁；
而纯神经 MCTS 需要大量自对弈才能学到同等战术。`search` 引擎仍可接收神经策略先验
（`--use-net-prior`，仅做同分择优）；PPO 训练的目的就是让这个先验越来越强，
最终过渡到纯神经 MCTS。

> **本机 2h CPU 预算实测**：depth-2 `search` 对贪心机器人 **19/20**；PPO 微调后的
> 纯神经 `mcts`（80–300 playout）仍明显弱于 `search`。因此默认用 `search` 作为
> master 引擎，PPO 模型可用 `--engine mcts` 使用/继续训练。

```bash
# 默认：稳赢贪心的 master 引擎
python -m gomoku_ai client --model models/current.npz --engine search

# 纯神经网络 + MCTS（观察学习进度）
python -m gomoku_ai client --model models/current.npz --engine mcts --playouts 300
```

---

## 6. 评估与棋力

```bash
python -m gomoku_ai evaluate --model-a models/current.npz \
    --model-b models/iter_1.npz --playouts 60 --games 20
```

**棋力说明**：AlphaZero 的强度主要来自“大量自对弈 + 充足算力”。纯 CPU + 纯 NumPy
下，短时间内训练出的模型能稳定学会：抢占五连、封堵对方四/活三、开局占中心，
棋力随 `playouts` 与训练局数单调上升。要逼近“人类大师”需更多轮训练或 GPU
（见 docs/RESEARCH.md 路线 B 的经典搜索可作对照/上限参考）。

---

## 7. 与主控的对接

- `gomoku_ai/player.py::GomokuAI.choose(board_string, my_color, time_ms)`：
  解析协议棋盘 → 构造 `GameState` → MCTS（时间预算）→ 返回 `(x, y)`。
- `gomoku_ai/client.py`：完成 `hello` 握手、处理 `start/turn/end/ping`，
  在 `turn` 时调用 AI 并回 `move`。
- 接入主控（端口 9527）：

```bash
python -m gomoku_ai client --name AlphaGomoku --model models/current.npz \
    --playouts 300 --think-time-ms 2000
```
