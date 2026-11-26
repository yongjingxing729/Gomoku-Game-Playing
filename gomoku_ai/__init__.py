"""五子棋强化学习 AI（AlphaZero 风格）。

纯 NumPy 实现（无第三方深度学习依赖）：
- game：快速棋盘状态（供 MCTS 自对弈）
- net：策略-价值残差卷积网络（前向 + 反向 + Adam 训练）
- mcts：PUCT 蒙特卡洛树搜索
- selfplay / train：自对弈生成数据 + 训练主循环
- player / client：加载模型对弈，并通过 Socket 接入主控程序

协议见 docs/PROTOCOL.md；主控系统见 gomoku/ 包。
"""

__version__ = "1.0.0"
