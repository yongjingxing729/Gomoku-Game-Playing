"""加载训练好的模型进行对弈（供 Socket 客户端与评估使用）。

对弈引擎支持两种：
- `play_engine="search"`（默认）：神经策略先验 + 深度 2 negamax 搜索 + 过程奖励势函数；
  稳定压制 1 层贪心机器人。
- `play_engine="mcts"`：神经网络 + PUCT MCTS（叶节点可用过程奖励 Φ）。

两种模式都会先执行「一步必胜 / 一步必堵」的确定性战术层。
"""

from __future__ import annotations

from typing import Optional, Tuple

from .config import Config
from .game import BLACK, WHITE, GameState
from .mcts import MCTSPlayer
from .net_factory import load_net
from .process_reward import potential
from .search_teacher import SearchTeacher


def color_int(color: str) -> int:
    c = color.lower()
    if c in ("black", "b"):
        return BLACK
    if c in ("white", "w"):
        return WHITE
    raise ValueError(f"非法颜色: {color}")


def tactical_move(state: GameState, color: int):
    """返回 color 的一步必胜点 (x, y)，无则 None。"""
    n = state.n
    for loc in state.availables:
        if state.is_win_at(loc, color):
            row, col = divmod(loc, n)
            return col, row
    return None


def play_move(state: GameState, net, cfg: Config, time_ms: float = 2000.0,
              playouts: Optional[int] = None) -> int:
    """在给定局面上为当前行棋方选一个落子 loc（含战术兜底）。"""
    me = state.current_player
    win = tactical_move(state, me)
    if win is not None:
        return win[1] * state.n + win[0]
    block = tactical_move(state, -me)
    if block is not None:
        return block[1] * state.n + block[0]

    engine = getattr(cfg, "play_engine", "search")
    if engine == "search":
        prior = None
        if getattr(cfg, "use_net_prior", False):
            probs, _ = net.policy_value(state.current_state())
            mask = (state.board.reshape(-1) == 0)
            probs = probs * mask
            total = float(probs.sum())
            prior = probs / total if total > 0 else probs
        teacher = SearchTeacher(depth=cfg.search_depth, width=cfg.search_width)
        return teacher.choose(state, prior=prior)

    value_fn = potential_value if getattr(cfg, "mcts_value_mode", "potential") == "potential" else None
    n = playouts or cfg.n_playout_play
    player = MCTSPlayer(net, cfg.c_puct, n, value_fn=value_fn)
    move, _ = player.get_action_budget(state, 1e-3, time_ms)
    if move < 0:
        move = int(state.availables[0])
    return move


def potential_value(state: GameState) -> float:
    return potential(state, state.current_player)


class GomokuAI:
    def __init__(self, model_path: str, cfg: Config) -> None:
        self.cfg = cfg
        self.net = load_net(model_path, cfg)

    def choose(self, board_string: str, my_color: str,
               time_ms: float = 2000.0) -> Tuple[int, int]:
        """给定协议 board 字符串与己方颜色，返回 (x, y)（列, 行）。"""
        state = GameState.from_board_string(board_string, self.cfg.board_size)
        state.current_player = color_int(my_color)  # 确保以我方视角
        move = play_move(state, self.net, self.cfg, time_ms=time_ms)
        row, col = divmod(move, state.n)
        return col, row

    @staticmethod
    def _tactical_move(state: GameState, color: int):
        return tactical_move(state, color)
