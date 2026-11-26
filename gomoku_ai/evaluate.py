"""评估：两个网络用 MCTS 对弈，计算胜率（用于挑选最佳模型 / 观察训练进展）。"""

from __future__ import annotations

from typing import Dict

from .config import Config
from .game import BLACK, GameState
from .mcts import MCTSPlayer
from .net import PolicyValueNet


def play_game(net_a: PolicyValueNet, net_b: PolicyValueNet, cfg: Config,
              playouts: int = 60) -> int:
    """net_a 执黑、net_b 执白；返回 1 黑胜 / -1 白胜 / 2 和。"""
    pa = MCTSPlayer(net_a, cfg.c_puct, playouts)
    pb = MCTSPlayer(net_b, cfg.c_puct, playouts)
    state = GameState(cfg.board_size, cfg.n_in_row)
    while True:
        if state.current_player == BLACK:
            move, _ = pa.get_action(state, 1e-3)
        else:
            move, _ = pb.get_action(state, 1e-3)
        state.move(move)
        end = state.game_end()
        if end != 0:
            return end


def evaluate(net_a: PolicyValueNet, net_b: PolicyValueNet, cfg: Config,
             games: int = 10, playouts: int = 60) -> Dict[str, float]:
    """交替执色对弈 games 局，返回 net_a 的胜/平/负比例。"""
    win = draw = lose = 0
    for i in range(games):
        if i % 2 == 0:
            r = play_game(net_a, net_b, cfg, playouts)
            win += r == 1
            lose += r == -1
            draw += r == 2
        else:
            r = play_game(net_b, net_a, cfg, playouts)
            lose += r == 1
            win += r == -1
            draw += r == 2
    return {"win": win / games, "draw": draw / games, "lose": lose / games}
