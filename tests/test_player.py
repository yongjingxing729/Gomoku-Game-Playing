from gomoku_ai.game import BLACK, WHITE, GameState
from gomoku_ai.player import GomokuAI


def test_tactical_win():
    # 黑在 (7,0..3) 四连，黑方应返回 (7,4)
    state = GameState(15)
    state.board[7, 0:4] = 1
    state.board[0, 0:4] = -1
    state.availables = [i for i in range(225) if state.board[i // 15, i % 15] == 0]
    x, y = GomokuAI._tactical_move(state, BLACK)
    assert (x, y) == (4, 7)  # x=列, y=行


def test_tactical_block():
    # 白在 (0,0..3) 四连，黑方应封堵 (0,4)
    state = GameState(15)
    state.board[0, 0:4] = -1
    state.availables = [i for i in range(225) if state.board[i // 15, i % 15] == 0]
    x, y = GomokuAI._tactical_move(state, WHITE)
    assert (x, y) == (4, 0)


def test_tactical_none():
    state = GameState(15)
    assert GomokuAI._tactical_move(state, BLACK) is None


def test_choose_blocks_opponent_win():
    # 黑方视角：白已有四连 (0,0..3)，黑应优先封堵 (0,4)
    import os
    from gomoku_ai.config import Config
    from gomoku_ai.net import PolicyValueNet
    net = PolicyValueNet(15, filters=4, blocks=1)
    path = os.path.join(os.path.dirname(__file__), "_tmp_p.npz")
    try:
        net.save(path)
        cfg = Config()
        cfg.filters = 4
        cfg.res_blocks = 1
        cfg.n_playout_play = 5
        ai = GomokuAI(path, cfg)
        g = GameState(15)
        g.board[0, 0:4] = -1
        g.board[7, 0] = 1
        s = g.board_string()
        x, y = ai.choose(s, "black", time_ms=50)
        assert (x, y) == (4, 0)  # 封堵白 (0,4)
    finally:
        if os.path.exists(path):
            os.remove(path)
