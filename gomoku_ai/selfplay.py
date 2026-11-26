"""自对弈：用当前网络 + MCTS 生成 (状态, 策略, 胜负) 训练样本。"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from .config import Config
from .game import BLACK, GameState
from .mcts import MCTSPlayer
from .net import PolicyValueNet


def self_play_record(net: PolicyValueNet, cfg: Config):
    """自对弈一局，返回 (play_data, winner, moves)。

    play_data: [(state, probs, z), ...]；winner: 1 黑 / -1 白 / 0 和；
    moves: 完整落子 loc 序列（供复盘存储使用）。
    """
    player = MCTSPlayer(net, cfg.c_puct, cfg.n_playout)
    state = GameState(cfg.board_size, cfg.n_in_row)
    states: List[np.ndarray] = []
    probs: List[np.ndarray] = []
    players: List[int] = []
    moves: List[int] = []
    move_count = 0
    max_moves = cfg.board_size * cfg.board_size

    while move_count < max_moves:
        temp = cfg.temperature if move_count < cfg.temperature_moves else 1e-3
        move, act_probs = player.get_action(state, temp, return_probs=True)
        if move < 0:  # 已终局（异常保护）
            break
        states.append(state.current_state())
        probs.append(act_probs)
        players.append(state.current_player)
        moves.append(move)
        state.move(move)
        move_count += 1
        end = state.game_end()
        if end != 0:
            winner = 0 if end == 2 else int(end)
            play_data: List[Tuple[np.ndarray, np.ndarray, float]] = []
            for s, p, pl in zip(states, probs, players):
                z = float(winner) if pl == BLACK else -float(winner)
                play_data.append((s, p.astype(np.float32), z))
            return play_data, winner, moves

    # 满盘仍未分胜负（理论不该发生，兜底按和）
    play_data = []
    for s, p, pl in zip(states, probs, players):
        play_data.append((s, p.astype(np.float32), 0.0))
    return play_data, 0, moves


def self_play_game(net: PolicyValueNet, cfg: Config):
    """兼容旧接口：返回 (play_data, winner, n_moves)。"""
    data, winner, moves = self_play_record(net, cfg)
    return data, winner, len(moves)
