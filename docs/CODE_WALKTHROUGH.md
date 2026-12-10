# Socket 多人博弈代码讲解

> 目标：讲清楚“多个选手通过 Socket 接入主控、由主控裁判并组织循环赛”这条链路
> 在代码里到底怎么实现。对应代码：`gomoku/server.py`、`transport.py`、`protocol.py`、
> `referee.py`、`clock.py`、`tournament.py`、`bots/`、`gomoku_ai/client.py`。

---

## 1. 先看拓扑：星型主从，不是 P2P

```
选手A ──TCP──┐
选手B ──TCP──┼──► GomokuServer（主控，唯一裁判/状态源）
选手C ──TCP──┘         │
                        ├── MatchReferee（单局规则 + 象棋钟）
                        └── TournamentManager（赛程 + 积分）
```

- 每个选手都是 **TCP 客户端**，连到主控的同一个端口（默认 `127.0.0.1:9527`）。
- 主控是**唯一权威**：棋盘、轮次、胜负、时间都由主控维护；选手只负责“收到 turn 后回 move”。
- “多人”目前指 **多个连接注册 + 循环赛逐局对弈**；同一时刻只跑一盘棋（单 board），
  不是并发多桌。这一点在第 10 节“局限与扩展”里会讲怎么改。

---

## 2. 线程模型：谁在干什么

| 线程 | 职责 | 关键代码 |
|------|------|----------|
| Tk 主线程 | 只做界面刷新，每 50ms 轮询事件队列 | `gomoku/gui.py:209 _poll` |
| accept 线程 | `accept()` 新连接，给每个连接起读线程 | `server.py:92 _accept_loop` |
| 每连接一个读线程 | 阻塞读 socket，把 JSON 消息塞进该选手的收件箱 | `server.py:112 _reader_loop` |
| 循环赛 worker 线程 | 顺序跑每局，调用裁判 | `tournament.py:127 start / 169 _execute` |
| 裁判线程（= worker 线程） | 发 `turn`、等 `move`、校验、判负/判胜 | `referee.py:71 run` |

**最重要的解耦**：读线程只负责“收”，裁判只负责“判”。

```
socket ──read_message──► player.inbox（queue.Queue）──recv──► 裁判
```

这样网络 I/O 的阻塞不会直接卡住裁判逻辑，裁判也不需要自己处理 TCP 粘包；
`recv()` 只是从一个线程安全的队列里取消息。

---

## 3. 连接生命周期（握手）

`server._reader_loop`（`server.py:112`）里：

1. 读第一条消息，必须是 `hello`：
   ```python
   first = transport.read_message(player.sock, timeout=None)
   if first.get("type") != "hello": ...
   ```
2. 校验 `name` 非空；分配 `player_id = p1/p2/...`（`_next_id` 在锁内自增）。
3. 登记到 `self._players`，回 `welcome`：
   ```python
   self._write(player, protocol.welcome(player.player_id))
   ```
4. 发事件 `player_connected`，GUI 收到后刷新选手列表。
5. 进入主读循环：
   - `ping` 就地回 `pong`（不进收件箱）；
   - 其他消息 `player.inbox.put(msg)`。

断线时 `_disconnect`（`server.py:171`）：
- 标记 `connected=False`；
- `shutdown + close`；
- 往收件箱放一个哨兵 `_DISCONNECTED`；
- 从选手表移除，发 `player_disconnected`。

裁判 `recv` 拿到哨兵就返回 `None`，再通过 `is_connected(pid)` 区分“超时”还是“断线”。

---

## 4. 传输层：JSON Lines 怎么拆包

`transport.py` 只做一件事：**按行读写 JSON**。

```python
# 写：一个 JSON 对象 + \n
sock.sendall(encode(obj))

# 读：循环 recv，直到缓冲区里出现 \n
while b"\n" not in buf:
    chunk = sock.recv(4096)
    buf.extend(chunk)
```

- TCP 是字节流，不保证一次 `recv` 就是一条完整消息；`_read_line` 用缓冲区累积，
  解决**粘包/拆包**。
- 单条消息上限 64KB（`_MAX_LINE`），防止恶意超长行。
- 超时通过 `sock.settimeout(remain)` + `time.monotonic()` 实现；
  超时抛 `LineTimeout`，断线抛 `ConnectionError`。
- 编码统一 UTF-8；`ensure_ascii=False` 让中文可读。

---

## 5. 协议：消息就是状态机的边

协议定义在 `protocol.py`，权威文档是 `docs/PROTOCOL.md`。

| 方向 | 消息 | 作用 |
|------|------|------|
| 选手→主控 | `hello` | 注册（name/author/version） |
| 主控→选手 | `welcome` | 分配 `player_id` |
| 主控→选手 | `start` | 开局：颜色、对手、`time_control` |
| 主控→选手 | `turn` | 轮到你：完整 `board`、`last_move`、`your_budget_ms` |
| 选手→主控 | `move` | 落子 `{x,y}` |
| 选手→主控 | `resign` | 认输 |
| 主控→选手 | `end` | 结果（**该选手视角** win/lose/draw）、reason、棋谱 |
| 双向 | `ping` / `pong` | 心跳 |

关键设计：**每次 `turn` 都下发完整棋盘**（`board.to_string()`），而不是只发增量。

- 选手端无状态：收到什么盘面就在什么盘面上算，天然免疫“本地状态不同步”。
- 代价是每步多传 ~239 字节，对 15×15 完全可以接受。
- `end.result` 是“该选手视角”，同一个结果给黑发 `lose`、给白发 `win`。

---

## 6. 裁判：一局棋怎么被驱动

`MatchReferee.run`（`referee.py:71`）是一个**同步循环**，伪代码：

```python
board = Board()
clock = ChessClock(main, max_move, byo_yomi)
send start to black/white

while True:
    color = board.side_to_move
    current = black if color == BLACK else white
    allowed = clock.allowed_ms(current)

    send turn(current, board, last_move, remaining_main, allowed, byo_yomi)
    t0 = monotonic()
    msg = server.recv(current, timeout=allowed/1000 + GRACE_MS/1000)
    elapsed = (monotonic() - t0) * 1000

    if msg is None and not connected(current):  # 断线
        opponent wins
    if msg is None:                            # 超时
        opponent wins
    if clock.charge(current, elapsed) == "timeout":
        opponent wins
    if msg.type == "resign":
        opponent wins
    if msg.type != "move" or not legal(board, x, y, color):
        opponent wins
    board.place(...)
    if result_after_move(board):               # 五连/满盘
        break
send end to both (per-player perspective)
```

几个要点：

1. **合法性由主控判**：`rules.is_legal_move(board, row, col, color)` 同时检查
   越界、占用、是否轮到你。选手说“我下这里”不算数。
2. **落子后才判胜**：`rules.result_after_move` 调 `Board.winning_line`（四方向延伸），
   freestyle 下 ≥5 连即胜；满盘判和。
3. **任何异常都不让整场循环赛崩**：`try/except` 兜底为“当前方负”，
   仍然给双方发 `end`。
4. **计时在裁判线程里量**：从发出 `turn` 到收到 `move` 的墙钟时间，
   扣时/读秒逻辑在 `clock.py`。

### 6.1 象棋钟（`clock.py`）

```python
allowed_ms = min(max_move_time_ms, 剩余主时)   # 主时阶段
allowed_ms = byo_yomi_ms                      # 读秒阶段
```

- `charge(pid, elapsed)`：主时阶段扣主时；扣到 0 返回 `"byo_yomi"`；
  读秒阶段超过 `byo_yomi_ms + 20ms` 返回 `"timeout"`。
- `GRACE_MS=250`：裁判 `recv` 多等 250ms，只为“超时后还能收到迟到应答并规范发 end”，
  **是否超时仍按 `elapsed` 判**，不会把迟到者判活。
- `TOLERANCE_MS=20`：吸收浮点/测量抖动，避免“恰好用满”被误杀。

---

## 7. 循环赛：多人怎么组织起来

`RoundRobin.schedule`（`tournament.py:36`）用**圆桌轮转法**：

- 固定第一个选手，其余旋转，生成单循环对阵；
- 奇数人加一个 `None` 占位，自动轮空；
- 每对选手打 `games_per_pair` 局，偶数局/奇数局交换黑白。

`TournamentManager._execute`（`tournament.py:169`）在 worker 线程里：

```python
for black, white in schedule:
    if stop_requested: break
    while paused and not stop: sleep(0.05)
    game_id = f"g-{counter:04d}"
    emit match_started
    result = referee.run(game_id, black, white, 时限...)
    record(result)                 # 积分/胜场/直胜
    emit match_finished + standings
emit tournament_finished
```

`_play_one` 会先检查双方是否在线：断线一方直接判负，不进入裁判循环。

积分：胜 1、和 0.5、负 0；排序：积分 ↓ → 胜场 ↓ → 直胜分 ↓ → 名字
（`standings_snapshot`，`tournament.py:257`）。

---

## 8. 客户端：选手侧长什么样

### 8.1 基准机器人（`gomoku/bots/__init__.py:18`）

```python
send hello
while True:
    msg = read_message(sock)
    if msg.type == "ping": send pong
    elif msg.type == "start": color = msg.your_color
    elif msg.type == "turn":
        board = Board.from_string(msg.board)
        x, y = move_func(board, color, ...)
        send move(x, y)  # 或 resign
    elif msg.type == "end": color = None
```

随机/贪心只是给 `move_func` 换了实现；Socket 事件循环完全复用。

### 8.2 强化学习 AI（`gomoku_ai/client.py:18`）

协议完全一样，区别只在 `turn` 时：

```python
budget = msg["your_budget_ms"]
allowed = min(think_ms, max(200, budget - 300))   # 留 300ms 网络/序列化余量
x, y = ai.choose(msg["board"], color, time_ms=allowed)
send move(x, y)
```

主控完全不知道对面是随机 bot、贪心 bot 还是神经网络——**协议就是边界**。

---

## 9. 一次落子的完整调用链

```
裁判线程                      server/socket                选手进程
  │ send(turn) ───────────────► sendall(JSON+\n) ─────────► read_message
  │                                                           │ 计算
  │                              ◄──── sendall(move) ◄────────┘
  │ ◄─ inbox.put(msg) ── reader 线程
  │ recv() 取到 msg
  │ 校验/落子/判胜
  │ on_move 回调 → event_queue
  ▼
GUI 主线程 _poll()（每 50ms）→ 重绘棋盘/积分榜
```

---

## 10. 并发与容错：为什么这么设计

| 问题 | 做法 | 原因 |
|------|------|------|
| 多线程写同一 socket | 每选手 `write_lock` | 防止两条 JSON 交叉写坏帧 |
| 读 socket 阻塞 | 每连接独立读线程 | 代码简单，几十个选手足够 |
| 游戏逻辑与网络耦合 | 收件箱 `queue.Queue` | 裁判只面对队列，便于单测 |
| 断线 vs 超时 | `_DISCONNECTED` 哨兵 + `is_connected` | `recv` 返回 None 有两种语义，必须区分 |
| 选手状态不同步 | 每步下发完整 `board` | 客户端无状态，天然容错 |
| 单局异常 | 裁判 `try/except` 兜底 | 一场异常不能带崩整个循环赛 |
| GUI 跨线程 | 事件队列 + 主线程轮询 | Tk 不是线程安全的 |

**当前限制**：

- 同一时刻只有一盘棋（`TournamentManager` 串行）；多人是“多连接 + 轮赛”，不是多桌并发。
- 没有 TLS、没有账号体系，`name` 也不强制唯一。
- 断线不支持“重连续弈”，该局直接判负。

**要扩展成多桌并发**：

1. 每个对局一个 `MatchReferee` + 独立 `Board`；
2. 用 `ThreadPoolExecutor` 同时跑多局，每局只操作自己的 board；
3. 选手表按 `player_id` 隔离，事件里带 `table_id/game_id`；
4. 赛程调度器把“空闲选手”分配给空桌。

`GomokuServer` 本身已经支持任意多个连接，改造点主要在 `TournamentManager`。

---

## 11. 关键代码索引

| 主题 | 位置 |
|------|------|
| TCP 服务/收件箱/事件 | `gomoku/server.py:30`（类）、`:92`（accept）、`:112`（读线程）、`:218`（recv） |
| JSON Lines 拆包 | `gomoku/transport.py:27` |
| 协议消息构造 | `gomoku/protocol.py:82`（start）、`:120`（turn）、`:149`（end） |
| 单局裁判 | `gomoku/referee.py:71` |
| 象棋钟 | `gomoku/clock.py:36`（类）、`:100`（charge） |
| 循环赛 | `gomoku/tournament.py:29`（赛程）、`:169`（执行）、`:257`（积分榜） |
| 基准选手循环 | `gomoku/bots/__init__.py:18` |
| AI 选手循环 | `gomoku_ai/client.py:18` |
| GUI 事件轮询 | `gomoku/gui.py:209` |

---

## 12. 一句话总结

**主控用“每连接一个读线程 + 收件箱队列”把 Socket I/O 和棋局逻辑解耦；
裁判是唯一权威，按 `start → turn/move → end` 的协议同步驱动一局；
循环赛在 worker 线程里串行调用裁判，按圆桌赛程和积分榜把多个选手组织起来。**
