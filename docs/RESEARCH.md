# GitHub 调研：五子棋“大师级”AI 的实现路线

本仓库的 AI（`gomoku_ai/`）采用 **AlphaZero 风格的强化学习**（策略-价值网络 + MCTS 自对弈）。
在动手实现前，我们对 GitHub 上公开的五子棋高级 AI / 训练项目做了调研，结论与引用如下。

---

## 1. 代表性开源项目

| 项目 | 语言/框架 | 方法 | 规模 | 链接 |
|------|-----------|------|------|------|
| **junxiaosong/AlphaZero_Gomoku** | Python + TensorFlow | AlphaZero（策略-价值 ResNet + MCTS 自对弈） | 6/8/15 路，经典教学实现 | [GitHub](https://github.com/junxiaosong/AlphaZero_Gomoku) |
| **whyb/Gomoku-AI** | Python + PyTorch | AlphaZero，15×15，支持 ONNX 导出与预训练模型 | 15 路 | [GitHub](https://github.com/whyb/Gomoku-AI) |
| **Nagi-ovo/alphazero-gomoku** | Python | AlphaZero（自对弈强化学习 + MCTS） | 9×9 / 15×15 | [GitHub](https://github.com/Nagi-ovo/alphazero-gomoku) |
| **zhixiangli/alphazero-board-games** | Python + PyTorch | 轻量 AlphaZero（MCTS + 残差策略/价值网络） | 9×9 / 15×15 预设 | [GitHub](https://github.com/zhixiangli/alphazero-board-games) |
| **deep-reinforcement-learning-book/Chapter15-AlphaZero** | Python | AlphaZero 解五子棋示例（书《Deep Reinforcement Learning》第 15 章） | 15 路模型曾在 Gomocup 内测约 20–30 名 | [GitHub](https://github.com/deep-reinforcement-learning-book/Chapter15-AlphaZero) |
| **xieren58/rapfi (dhbloo/rapfi)** | C++ | 经典搜索（α-β + 威胁空间搜索 VCF/VCT + 模式评估） | Gomocup 顶级引擎 | [GitHub](https://github.com/xieren58/rapfi) |
| **KataGo-gomoku distill** | 数据 | KataGo 蒸馏五子棋数据（无禁手 15×15） | 数据集 | [ModelScope](https://modelscope.cn/datasets/sigmoid/katago-gomoku-distill-2025.5) |

---

## 2. 两条技术路线

### 路线 A：强化学习（AlphaZero）——本仓库采用
由 `junxiaosong/AlphaZero_Gomoku` 等确立的标准范式：

1. **策略-价值网络**：输入若干「特征平面」（己方/对方棋子、最后一手、行棋方），
   残差 CNN 输出两个头——`p`（225 维落子概率）与 `v`（当前局面胜率 ∈ [-1,1]）。
2. **MCTS + PUCT**：以网络先验引导搜索，`U = c_puct · P · √N_parent / (1 + N_child)`。
3. **自对弈**：前若干步用温度采样增加多样性，之后接近贪心，产生 `(状态, 搜索概率, 胜负)` 样本。
4. **训练**：`Loss = (z - v)² - πᵀlog p + c‖θ‖²`，用 Adam 优化。

**优点**：无需手工特征/棋型库，端到端自学；是“训练出大师”的最主流路线。
**代价**：需要大量自对弈（GPU 上常以万局计），CPU 上收敛较慢。

### 路线 A+：SFT 预训练 + RL 微调（本项目采用）

纯 RL 从零开始对算力要求高。更实用的做法是先 **SFT（监督预训练）** 再 **RL（自对弈）**：

- **AlphaGo**（Silver et al., Nature 2016）先用 3000 万个人类棋谱训练监督策略网络，
  再用自对弈做策略梯度强化学习，最后 MCTS。这是“人类棋谱 + RL”的经典范式。
- **SFT Memorizes, RL Generalizes**（Chu et al., arXiv:2501.17161, ICML 2025）
  系统比较了 SFT 与 RL：SFT 偏向记忆、RL 偏向泛化；**SFT 打底 + RL 提升** 的组合
  通常优于单用其一。
- **Beyond Two-Stage Training: Cooperative SFT and RL for LLM Reasoning**
  （ICML 2026）进一步讨论 SFT 与 RL 的协同，而非简单的先 SFT 后 RL。
- **Tülu 3 / RLHF**（Ouyang et al., 2022）也遵循 “SFT → 奖励模型/RL” 的两阶段管线。

因此本仓库的训练流程是：

```
人类棋谱/知识 SFT 预训练  →  自对弈 RL  →  优质对局复盘（SIL）  →  SFT+RL 混合 batch + KL 锚定
```

即：用人类知识“打底”，用自对弈“变强”，用复盘“巩固”，并用 KL 锚定防止遗忘。

### 路线 B：经典搜索（α-β + 威胁空间搜索）
以 `Rapfi` 为代表：手工棋型评估 + α-β 剪枝 + **VCF/VCT 威胁空间搜索**（连冲四/连活三的强制胜判定）。
**优点**：单机即可达到人类高手/大师水平，无训练成本。
**代价**：大量领域知识与调参。

> 我们的定位：**以路线 A（AlphaZero）为核心交付**，同时实现了路线 B 的关键思想
> （MCTS 对「必胜点」的确定性探索、终局价值回传），保证即便模型未充分训练也能
> 稳妥地抓住必赢/必堵的点。

---

## 3. 对本仓库设计的影响

- **特征平面**：采用 `[己方, 对方, 最后一手, 行棋方]` 四平面（`gomoku_ai/game.py::current_state`），
  与 `junxiaosong` 的经典编码一致（等价变换）。
- **价值视角**：价值一律以“当前待走一方”视角表示（+1 胜 / -1 负 / 0 和），
  回传时逐层取反，避免符号错误（见 `gomoku_ai/mcts.py`）。
- **温度策略**：前 `temperature_moves` 步用 τ=1 采样、之后 τ→0 贪心，兼顾探索与棋力。
- **纯 NumPy 实现**：本机无 PyTorch 且离线，故网络前向/反向、卷积（im2col）、Adam
  全部用 NumPy 手写并做了数值梯度校验（`tests/test_net.py`），保证自包含、无第三方依赖。
- **单一级别**：按需求不细分难度，只训练一个“大师”模型（`models/current.npz`）。

---

## 4. 结论

GitHub 上“五子棋高级 AI 训练”的成熟范式就是 **AlphaZero 自对弈强化学习**，
以 `junxiaosong/AlphaZero_Gomoku` 为最广为流传的教学实现、`whyb/Gomoku-AI` 为
15×15 PyTorch 完整版、`Rapfi` 为经典搜索的天花板。本仓库复刻并（在离线约束下）
以纯 NumPy 实现了该范式的完整闭环：网络 → MCTS → 自对弈 → 训练 → 模型 → Socket 对战。
