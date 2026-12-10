# 系统架构

五子棋机器博弈系统由 **主控端**（`gomoku/`）与 **选手端**（`gomoku_ai/` 等）两部分组成，
二者只通过 **Socket + JSON Lines 协议**（`docs/PROTOCOL.md`）解耦。

```
                    ┌────────────────────────────────────────────┐
                    │             主控端（gomoku/）               │
                    │                                            │
  ┌──────────┐      │  ┌───────────┐   ┌──────────┐   ┌───────┐  │
  │ 可视化GUI │◄────┼──│GomokuServer│◄──│MatchReferee│──►│RoundRobin│ │
  │ (gui.py) │ 事件  │  │ (TCP 9527) │   │ (单局裁判) │   │+积分榜 │  │
  └──────────┘ 队列  │  └─────┬─────┘   └──────────┘   └───────┘  │
                    │        │  send/recv/事件                     │
                    └────────┼────────────────────────────────────┘
                             │  TCP (JSON Lines)
          ┌──────────────────┼────────────────────────┐
          │                  │                        │
   ┌──────▼──────┐   ┌───────▼───────┐        ┌───────▼───────┐
   │ 随机/贪心 bot │   │ 强化学习 AI   │        │  同学自写算法  │
   │ (gomoku/bots)│   │ (gomoku_ai)  │        │  (任意语言)    │
   └─────────────┘   └───────────────┘        └───────────────┘
```

---

## 1. 主控端模块

| 模块 | 职责 |
|------|------|
| `gomoku/board.py` | 15×15 棋盘、落子/悔子、五连判定、序列化（`to_string/from_string`） |
| `gomoku/rules.py` | 结果/原因枚举、落子合法性、终局判定（纯函数，供裁判与测试共用） |
| `gomoku/protocol.py` | 消息构造/解析（JSON Lines），与 `docs/PROTOCOL.md` 一一对应 |
| `gomoku/transport.py` | TCP 上按行读写 JSON，带超时 |
| `gomoku/server.py` | `GomokuServer`：多选手 TCP 服务、每连接读线程、`send/recv`、事件 |
| `gomoku/referee.py` | `MatchReferee`：按协议时序驱动一局，裁决胜负 |
| `gomoku/clock.py` | `ChessClock`：主时 + 每步上限 + 读秒，超时判定 |
| `gomoku/tournament.py` | `RoundRobin` 赛程 + `TournamentManager` 执行与积分 |
| `gomoku/gui.py` | `MasterGUI`：Tkinter 棋盘 + 侧栏 + 后台 server + 轮询刷新 |
| `gomoku/local_player.py` | 主控内置 AI 选手（伪 Socket 接口，可与外部选手同场） |
| `gomoku/game_store.py` | 对局棋谱归档（`data/games/*.jsonl`，供后训练） |
| `gomoku/app.py` | 玩家界面：启动页选择「人机 / 真人」，点击棋盘对弈 |
| `gomoku/local_game.py` | 本地对局模型（人机/真人共用，不依赖 Tk，单测覆盖） |
| `gomoku/cli.py` | 无界面辅助（spawn bot、打印积分榜） |
| `gomoku/bots/` | 基准机器人（随机、贪心），用于测试与演示 |

### 线程模型（安全要点）
- server 用一个 `accept` 线程 + 每连接一个 `reader` 线程；读到消息投进该选手的
  `queue.Queue` 收件箱。
- 裁判/循环赛在 worker 线程里通过 `server.send(pid, msg)` / `server.recv(pid, timeout)`
  交互，**不跨线程直接操作 GUI**。
- GUI 主线程用 `root.after(50, poll)` 轮询 server/tournament 的事件队列刷新界面。

---

## 2. 选手端

- 协议只需实现 `hello` + 应答 `turn` 的 `move`（详见 `docs/PROTOCOL.md`）。
- 基准机器人：`gomoku/bots/random_bot.py`（随机）、`gomoku/bots/greedy_bot.py`（启发式）。
- 强化学习 AI：`gomoku_ai/`（AlphaZero + SFT 预训练 + 复盘 + SFT/RL 融合，详见 `docs/AI.md`）：

| 模块 | 职责 |
|------|------|
| `game.py` / `net.py` / `mcts.py` | 棋局表示、策略-价值网络、PUCT 搜索 |
| `human_data.py` / `knowledge.py` | 人类 SGF/JSONL 棋谱加载、人类开局与攻防思路教师 |
| `sft.py` | 监督预训练（label smoothing + 早停） |
| `replay.py` | 优质博弈复盘存储与样本生成 |
| `train.py` | 自对弈 RL + 复盘 + SFT 混合 batch + KL 锚定 |
| `net_torch.py` / `net_factory.py` | 可选 PyTorch/GPU 后端与统一工厂 |
| `player.py` / `client.py` | 加载模型出招、Socket 接入主控 |

入口：`python -m gomoku_ai client ...`。

---

## 3. 关键设计决策

1. **协议以“全量局面”为准**：每次 `turn` 都下发完整 `board` 字符串，选手无需维护
   增量状态，天然免疫掉线重连/乱序。
2. **裁判与传输解耦**：`MatchReferee` 只依赖 `send/recv/is_connected/player_name`
   接口，可用假 server 做单元测试（`tests/_stubs.py`）。
3. **价值视角统一**：AI 内部所有价值以“当前待走方”视角表示，回传逐层取反；
   协议层的 `end.result` 以“该选手视角”给出 `win/lose/draw`。
4. **单一级别**：AI 只训练一个“大师”模型，不细分难度。
