# 五子棋机器博弈系统 + 强化学习 AI

一个完整的 **15×15 五子棋机器博弈系统**：

1. **主控程序**：可视化棋盘、裁判、Socket 接入选手、循环赛赛程管理，支持
   **主时 30 分钟 + 每步上限 3 分钟 + 读秒 20 秒** 的正式计时与超时判负。
2. **“大师级” AI 选手**：**AlphaZero 风格强化学习**（策略-价值网络 + MCTS 自对弈），
   并加入 **人类棋谱/知识 SFT 预训练、优质博弈复盘、SFT+RL 融合、PPO + 过程奖励**；
   默认纯 NumPy 实现，可选 PyTorch/GPU 后端，通过 Socket 接入主控与其他选手对战。

> 协议 [`docs/PROTOCOL.md`](docs/PROTOCOL.md) · AI 设计 [`docs/AI.md`](docs/AI.md) ·
> 架构 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · **Socket 代码讲解** [`docs/CODE_WALKTHROUGH.md`](docs/CODE_WALKTHROUGH.md) ·
> **后训练/质量奖励** [`docs/POSTTRAINING.md`](docs/POSTTRAINING.md) ·
> GitHub 调研 [`docs/RESEARCH.md`](docs/RESEARCH.md) ·
> 云端训练 [`docs/CLOUD_TRAINING.md`](docs/CLOUD_TRAINING.md) · 训练实验记录 [`docs/TRAINING_LOG.md`](docs/TRAINING_LOG.md)

---

## 功能特性

- **玩家模式**（`run_app.py`）：启动页选择「人机对弈 / 真人对战」，并可选择执黑/执白；
  点击棋盘落子，支持悔棋、重新开始、返回主菜单；不暴露训练入口。
- **可视化主控**（`run_master.py`）：15×15 木纹棋盘、坐标/星位、黑白子、最后落子标记、
  五连高亮；侧栏实时显示已连接选手、积分榜、对局日志与双方剩余时间。
- **裁判与计时**：黑先白后、连五及以上判胜、满盘判和；非法落子 / 超时 / 认输 / 断线判负。
  计时为「主时 30 min + 每步上限 3 min + 读秒 20 s」（`gomoku/clock.py`）。
- **Socket 协议**：TCP + JSON Lines，一条连接可连续参加多局，详见 `docs/PROTOCOL.md`。
- **循环赛**：单循环 + 交换先后手（`games_per_pair` 局），积分/胜场/直胜分排序。
- **强化学习 AI**：残差策略-价值网络 + PUCT MCTS + 自对弈 + Adam；单一级别。
- **SFT 预训练**：支持导入人类 SGF/JSONL 棋谱，内置「人类开局 + 攻防思路」规则教师，
  以及 **深度 2 搜索教师**（稳定压制贪心）自动生成强棋谱。
- **优质博弈复盘**：自动把有胜负、长度足够的对局存入 `data/replay/`，周期性复盘学习。
- **SFT+RL 融合**：训练 batch 混合人类/复盘样本，并可对预训练策略做 KL 锚定。
- **PPO + 过程奖励**：on-policy PPO（clip + GAE）叠加势函数过程奖励，进一步优化策略。
- **对弈引擎**：默认 `search`（神经先验可选 + 深度 2 搜索 + 过程奖励评估，稳定压制贪心），
  可切 `mcts`（纯神经网络 + MCTS）。
- **主控内置 AI**：主控启动时自动把 `models/current.npz` 注册为本地选手，
  与外部 Socket 选手一起参加循环赛（`--no-builtin-ai` 可关闭）。
- **棋谱归档 / 后训练**：赛事与玩家对局自动写入 `data/games/*.jsonl`，
  `pretrain` / `train` 会自动把它们纳入训练集。
- **基准机器人**：随机、贪心两种，便于测试与演示。

---

## 环境要求

- Python 3.9+（开发环境 3.13）
- 依赖：标准库 + **NumPy**（AI 训练/对战需要；主控与机器人只用标准库）
- 可选：**PyTorch**（仅云端 GPU 训练/推理需要，`--backend torch`）

```bash
pip install numpy
```

---

## 快速开始（玩家）

### 1) 启动游戏

```bash
python run_app.py
```

启动后进入主菜单，选择：

- **人机对弈**：先选择你执黑或执白（执白时 AI 先手），然后点击棋盘落子，AI 自动应手；
  支持悔棋、重新开始、返回主菜单。
- **真人对战**：先选择玩家1执黑或执白，然后两名玩家轮流点击棋盘。

> 玩家界面**不包含自我博弈 / 模型训练**；训练入口只在命令行，面向开发者（见下文）。

---

## 开发者 / 赛事

### 1) 可视化主控（循环赛）

```bash
python run_master.py          # 默认 127.0.0.1:9527
```

在界面右侧点击「生成随机 bot」「生成贪心 bot」各一次（或多次），待选手列表出现后点击
「开始循环赛」，即可观看对局与积分榜实时更新。设置区可改主时/每步上限/读秒。

### 2) 外部选手通过 Socket 参赛

主控启动时已经自动加入「内置 AI」，可直接和它打；如果要让**别人写的 AI** 接入，
对方在另一台机器（或本机另一个终端）运行：

```bash
python -m gomoku_ai client --host <主控IP> --port 9527 --name 对手AI
```

也可以接入任意语言的选手，只要实现 `docs/PROTOCOL.md` 的 `hello` / `turn` / `move`。
主控会把所有已连接选手（含内置 AI）一起排进循环赛。

### 3) 无界面循环赛（脚本化）

```bash
python run_tournament.py --spawn-random 1 --spawn-greedy 1 --games-per-pair 2 \
    --main-time-ms 1800000 --max-move-time-ms 180000 --byo-yomi-ms 20000
```

### 4) 一键演示（强化学习 AI vs 基准机器人）

```bash
python scripts/demo_tournament.py --ai 1 --greedy 1 --games-per-pair 2 \
    --model models/current.npz
```

---

## 对局计时（正式规则）

| 项目 | 默认值 | 说明 |
|------|--------|------|
| 主时 | 30 分钟 / 方 | 每方总思考时间 |
| 每步上限 | 3 分钟 | 单步最多思考时间 |
| 读秒 | 20 秒 / 步 | 主时用尽后，每步 20 秒 |
| 超时 | 判负 | `reason="timeout"` |

计时窗口为「主控发出 `turn` → 收到 `move`」。`start` 消息里的 `time_control`
字段为权威值，`turn` 里的 `your_budget_ms` 给出本步允许上限；详见
[`docs/PROTOCOL.md`](docs/PROTOCOL.md) §4.1。

---

## 对局棋谱与后训练

每局结束会自动归档：

| 来源 | 文件 |
|------|------|
| 循环赛（内置 AI / Socket 选手） | `data/games/tournament.jsonl` |
| 玩家界面（人机 / 真人） | `data/games/human.jsonl` |

格式与 `gomoku_ai.human_data` 兼容：

```json
{"moves":[[7,7],[7,8]],"winner":"B","black":"内置AI","white":"张三","reason":"five","source":"tournament","time":1796897535}
```

训练时 `build_pretrain_dataset` 会扫描 `data/human/` 与 `data/games/`，直接把这些棋谱
纳入 SFT / 后续 PPO：

```bash
python -m gomoku_ai pretrain --filters 16 --blocks 2 --epochs 8 \
    --knowledge-games 0 --out models/pretrained.npz
```

`data/games/` 默认在 `.gitignore` 中（属于本地训练数据，不随仓库提交）。

---

## 训练 AI（仅开发者 CLI）

```bash
# 1) SFT 预训练（人类棋谱 + 知识种子 + 深度 2 搜索教师棋谱）
python -m gomoku_ai pretrain --filters 16 --blocks 2 --epochs 11 \
    --knowledge-games 0 --search-teacher-games 120 --no-augment \
    --value-mix 1.0 --out models/pretrained.npz

# 2) AlphaZero 自对弈 + 优质复盘 + SFT 混合 batch + KL 锚定
python -m gomoku_ai train --filters 16 --blocks 2 --playouts 25 \
    --games-per-iter 80 --iters 6 --batch-size 256 \
    --pretrain-epochs 0 --resume models/pretrained.npz \
    --sft-ratio 0.25 --kl-beta 0.02 --self-imitation-every 2

# 3) PPO + 过程奖励（可限时，自动评估/停止）
python -m gomoku_ai ppo --filters 16 --blocks 2 --games-per-round 200 \
    --workers 1 --pretrain-epochs 0 --resume models/pretrained.npz \
    --time-budget-sec 1200 --eval-every 4 --eval-games 4 --eval-playouts 60 \
    --play-engine mcts --model-dir models/ppo_run

# 4) 后训练：质量奖励 + Expert Iteration + 棋谱自学习（模型能力增强的重点）
python -m gomoku_ai posttrain --resume models/current.npz \
    --filters 16 --blocks 2 --mcts-playouts 30 \
    --games-per-round 200 --epochs 2 --batch 512 \
    --pretrain-epochs 8 --kl-beta 0.02 \
    --time-budget-sec 7200 --model-dir models/posttrain

# 5) 快速演示档（小模型、少模拟）
python -m gomoku_ai train --quick
```

训练产物写入 `models/`：

- `models/current.npz` —— 当前对弈模型（默认加载）。
- `models/pretrained.npz` —— SFT 预训练模型（KL 锚定/继续训练用）。
- `models/ppo_final.npz` —— PPO 训练产物（可选）。

评估两个模型的相对棋力：

```bash
python -m gomoku_ai evaluate --model-a models/current.npz \
    --model-b models/pretrained.npz --playouts 60 --games 20
```

### 云端 GPU 训练（不占用本机 CPU）

```bash
BACKEND=torch FILTERS=64 BLOCKS=6 GAMES=400 ITERS=20 bash scripts/train_cloud.sh
```

或打开 `notebooks/cloud_train.ipynb`（Colab 选 GPU）依次运行。权重以 NumPy 风格
`.npz` 保存，GPU 训练与本地 CPU 推理互通。详见
[`docs/CLOUD_TRAINING.md`](docs/CLOUD_TRAINING.md)。

> 说明：本会话的 AI Agent 运行在离线、无 GPU、无云端凭据的沙箱中，无法代替你在云端
> 执行训练；上述脚本/Notebook 供你在自己的云账号运行。

---

## 目录结构

```
Gomoku-Game-Playing/
├── run_app.py            # 玩家入口（人机对弈 / 真人对战）
├── run_master.py         # 开发者主控（循环赛 / 观战）
├── run_tournament.py     # 无界面循环赛入口
├── gomoku/               # 主控端
│   ├── board.py rules.py constants.py
│   ├── protocol.py transport.py
│   ├── server.py referee.py clock.py tournament.py
│   ├── cli.py gui.py
│   ├── game_store.py local_player.py  # 棋谱归档 / 主控内置 AI
│   ├── app.py local_game.py   # 玩家界面 / 本地对局模型
│   └── bots/             # random_bot.py greedy_bot.py
├── gomoku_ai/            # 强化学习 AI
│   ├── game.py net.py mcts.py selfplay.py
│   ├── human_data.py knowledge.py search_teacher.py
│   ├── sft.py replay.py ppo.py process_reward.py
│   ├── reward.py posttrain.py         # 质量奖励 / 后训练管线
│   ├── net_torch.py net_factory.py
│   ├── train.py evaluate.py player.py client.py
│   └── config.py __main__.py
├── docs/                 # 协议 / 架构 / AI / 调研 / 云端训练 / 训练记录
├── data/
│   ├── human/            # 人类棋谱（SGF/JSONL），含 README
│   ├── games/            # 对局归档（循环赛 / 玩家对局，gitignore）
│   ├── search_teacher.jsonl  # 深度 2 搜索教师生成的强棋谱缓存
│   └── replay/           # 优质对局复盘（训练时生成）
├── notebooks/cloud_train.ipynb
├── scripts/              # demo_tournament.py / train_cloud.sh
├── tests/                # 115 个单元测试
└── models/               # 训练产物（current.npz 已随仓库提供）
```

---

## 运行测试

```bash
python -m pytest -q       # 115 passed
```

覆盖：棋盘/规则/协议、**计时与读秒**、网络前向与**数值梯度校验（含 KL）**、
MCTS、自对弈、SFT 预训练、复盘库、PPO、过程奖励、搜索教师、**本地对局（人机/真人）**、
Socket 服务、裁判（五连/非法/超时/认输）、循环赛积分。

---

## 通信协议速览

TCP，UTF-8，一行一个 JSON 对象（JSON Lines）。选手先发 `hello` 注册，收到 `start` 后
等待 `turn`（内含完整 `board` 字符串、`your_budget_ms`）并在限时内回复 `move`，结束收到 `end`。
`board` 由 15 段、每段 15 字符组成（`.` 空、`B` 黑、`W` 白），段间以 `/` 分隔。
完整定义见 [`docs/PROTOCOL.md`](docs/PROTOCOL.md)。

---

## 备注

- 无禁手（freestyle）：连五及以上判胜。
- 循环赛积分：胜 1、和 0.5、负 0；排序：积分 ↓ → 胜场 ↓ → 直胜分 ↓ → 名字。
- 实测（本机）：默认 `search` 引擎对贪心机器人 **19/20**（离线），Socket 正式对局 **2/2**；
  随机开局对抗测试 17/20。`mcts` 引擎（纯神经网络）棋力取决于训练量，本机 2h CPU
  预算下弱于 depth-2 搜索（见 [`docs/TRAINING_LOG.md`](docs/TRAINING_LOG.md)）。
- AI 棋力随训练局数、MCTS 模拟次数、网络规模上升；追求纯神经网络大师请增加训练量或改用云端 GPU。
