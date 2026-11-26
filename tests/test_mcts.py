import numpy as np

from gomoku_ai.game import GameState
from gomoku_ai.mcts import MCTS, MCTSPlayer
from gomoku_ai.net import PolicyValueNet


def _small_net(n=15):
    return PolicyValueNet(n=n, filters=4, blocks=1)


def test_get_action_legal():
    net = _small_net()
    mcts = MCTS(net, c_puct=5.0, n_playout=20)
    state = GameState(15)
    move, probs = mcts.get_action(state, 1e-3, return_probs=True)
    assert 0 <= move < 225
    assert probs.shape == (225,)
    assert abs(float(probs.sum()) - 1.0) < 1e-6
    assert probs[move] == 1.0  # 低温 → 贪心


def test_get_action_budget():
    net = _small_net()
    mcts = MCTS(net, c_puct=5.0, n_playout=500)
    state = GameState(15)
    move, _ = mcts.get_action_budget(state, 1e-3, time_ms=150)
    assert 0 <= move < 225


def test_mcts_player():
    net = _small_net()
    p = MCTSPlayer(net, c_puct=5.0, n_playout=10)
    state = GameState(15)
    move, _ = p.get_action_budget(state, 1e-3, 80)
    assert 0 <= move < 225


# 说明：MCTS 能否“准确找到一步必胜点”依赖策略网络先验；随机网络下并不保证。
# 该确定性保障由 gomoku_ai.player.GomokuAI._tactical_move 提供，见 test_player.py。

