"""质量优先的“博弈乐趣”奖励（process reward）。

设计目标（与用户诉求一致）：**不让模型功利于“赢”，而是喜欢“博弈本身”——
每一步都力求最优，赢是顺其自然的附赠荣誉。**

每一步的即时奖励（从当前行棋方视角）由四部分线性组合：

1. `w_quality · q_adv`       走子的“好棋程度”：这步的 Q 相对同局面所有候选着
   （MCTS 访问分布加权均值）的**组内相对优势**——GRPO/DeepSeek-R1 的“组内比较”
   思想，在棋盘上就是“这步比其它候选好多少”
2. `w_value_gain · ΔV`       局面是否因我这一手而改善（mover 视角的价值增量）
3. `w_potential · (γΦ(s')−Φ(s))`  势函数塑形（活四/活三等威胁质量，Ng et al. 1999）
4. `w_regret · regret`       懊悔项（≤0）：这步距“最优着”差了多少，惩罚漏杀/漏防
5. `w_terminal · terminal`   终局 ±1 —— 刻意压低权重，作为“附赠荣誉”，不是主信号

前四项都在“过程”层面奖励“每步下得好”；终局胜负只占很小比例。于是模型被引导去
追求“对弈质量/享受对弈”，而非只看最后输赢。

参考（过程监督 / 步级奖励 / 组内相对优化）：
- Shao et al. 2024, "DeepSeekMath: Pushing the Limits of Mathematical Reasoning"
  （GRPO：组内相对优势，无需独立 critic）
- DeepSeek-AI 2025, "DeepSeek-R1: Incentivizing Reasoning via RL"（规则奖励 + GRPO）
- Lightman et al. 2023, "Let's Verify Step by Step"（过程监督优于结果监督）
- Wang et al. 2024, "Math-Shepherd"（无人工标注的步级质量标签）
- Anthony et al. 2017, "Thinking Fast and Slow with Deep Learning and Tree Search"
  （Expert Iteration：用搜索的访问分布当策略目标）
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RewardConfig:
    w_quality: float = 0.5      # 好棋程度
    w_value_gain: float = 0.5   # 局面改善
    w_potential: float = 0.05   # 威胁势函数塑形
    w_regret: float = 0.3       # 懊悔（错过更优着）
    w_terminal: float = 0.5     # 终局胜负（附赠荣誉，刻意压低）
    gamma: float = 0.99         # 势函数塑形的折扣


def combine(
    q_adv: float,
    value_gain: float,
    potential_term: float,
    regret: float,
    terminal: float,
    cfg: RewardConfig,
) -> float:
    """把五个分量线性组合成一步的即时奖励。"""
    return float(
        cfg.w_quality * q_adv
        + cfg.w_value_gain * value_gain
        + cfg.w_potential * potential_term
        + cfg.w_regret * regret
        + cfg.w_terminal * terminal
    )


def default_config() -> RewardConfig:
    return RewardConfig()
