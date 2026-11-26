# 云端训练指南（GPU）

本项目的训练支持两种后端：

| 后端 | 依赖 | 适用 |
|------|------|------|
| `numpy`（默认） | 仅 NumPy | 本地 CPU、快速验证、无 GPU 环境 |
| `torch` | PyTorch | **云端 GPU**，大规模自对弈 |

> **重要说明**：当前会话里的 AI Agent 运行在**离线、无 GPU、无云端凭据**的沙箱中，
> 无法直接替你在云端跑训练。下面提供的是一键云端脚本 / Colab Notebook，
> 你在自己的云账号（Colab / AutoDL / AWS / 实验室服务器）上运行即可，
> **不会占用你本机 CPU**。

---

## 1. 一键脚本（Linux 云主机）

```bash
BACKEND=torch FILTERS=64 BLOCKS=6 GAMES=400 ITERS=20 bash scripts/train_cloud.sh
```

脚本依次执行：

1. 安装依赖（`numpy`，`torch` 按需）；
2. `python -m gomoku_ai selftest --backend torch` —— 后端自检；
3. **SFT 预训练**（人类棋谱 + 下棋思路种子）→ `models/pretrained.npz`；
4. **自对弈 RL + 优质复盘 + SFT 融合** → `models/current.npz`。

## 2. Colab（推荐，免费 T4）

打开 `notebooks/cloud_train.ipynb`，选择「运行时 → GPU」，依次运行即可。
最后会打包下载 `gomoku_models.zip`。

Notebook 中的关键命令：

```bash
# 自检
python -m gomoku_ai selftest --backend torch --filters 8 --blocks 1

# SFT 预训练（人类棋谱 + 知识种子）
python -m gomoku_ai pretrain --backend torch \
  --filters 64 --blocks 6 --epochs 30 --knowledge-games 200 \
  --out models/pretrained.npz

# RL + 复盘 + SFT 融合
python -m gomoku_ai train --backend torch \
  --filters 64 --blocks 6 \
  --playouts 100 --games-per-iter 400 --iters 20 --batch-size 512 \
  --pretrain-epochs 0 --resume models/pretrained.npz \
  --sft-ratio 0.25 --kl-beta 0.02 --knowledge-games 200 \
  --self-imitation-every 2

# PPO + 过程奖励（限时可自动停止）
python -m gomoku_ai ppo --backend torch --filters 64 --blocks 6 \
  --games-per-round 400 --workers 8 --pretrain-epochs 0 \
  --resume models/pretrained.npz --time-budget-sec 7200 \
  --eval-every 4 --target-win 0.9 --extra-rounds 20
```

### 显存/时间参考（T4 16GB）

| 配置 | 参数规模 | 单局自对弈（100 playout） | 400 局/轮 |
|------|----------|--------------------------|-----------|
| `--filters 32 --blocks 4` | ~25 万 | 约 15–25s | 约 1.5–2.5h |
| `--filters 64 --blocks 6` | ~100 万 | 约 30–50s | 约 3.5–6h |

> 自对弈是主要开销；MCTS 每步都要网络推理，GPU 相对 CPU 有数量级提升。

## 3. 训练完成后本地使用

把 `models/current.npz` 放回本地 `models/`，**架构参数必须与训练一致**：

```bash
python -m gomoku_ai client --model models/current.npz \
    --filters 64 --blocks 6 --backend numpy \
    --playouts 800 --think-time-ms 3000
```

权重以 NumPy 风格 `.npz` 键名保存，**GPU(torch) 训练与本地(numpy) 推理可直接互通**，
无需格式转换。

## 4. 为什么用 `--backend torch`

- NumPy 后端在 CPU 上单线程跑 MCTS，速度有限；
- PyTorch 后端在 GPU 上做网络前向/反向，同样接口（`policy_value` / `train_step`），
  MCTS 与训练逻辑完全复用；
- 两者的权重键名完全一致，云端训练、本地推理无缝衔接。

## 5. 没有 GPU 时

先跑小规模 NumPy 验证流程（几分钟）：

```bash
python -m gomoku_ai train --quick
```

它会跑通「知识种子 SFT → 少量自对弈 → 复盘 → 保存模型」的完整链路。
