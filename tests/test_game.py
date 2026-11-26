import numpy as np

from gomoku_ai.game import BLACK, WHITE, GameState


def test_move_and_current_player():
    g = GameState(15)
    assert g.current_player == BLACK
    g.move(7 * 15 + 7)
    assert g.current_player == WHITE
    assert g.board[7, 7] == BLACK


def test_win_horizontal():
    g = GameState(15)
    for i in range(5):
        g.move(7 * 15 + i)      # 黑
        if i < 4:
            g.move(0 * 15 + i)  # 白
    assert g.game_end() == BLACK


def test_win_vertical():
    g = GameState(15)
    for i in range(5):
        g.move(i * 15 + 3)
        if i < 4:
            g.move(i * 15 + 10)
    assert g.game_end() == BLACK


def test_win_diagonal():
    g = GameState(15)
    for i in range(5):
        g.move(i * 15 + i)
        if i < 4:
            g.move(i * 15 + (14 - i))
    assert g.game_end() == BLACK


def test_white_win():
    # 黑 4 子不连五，白连五
    g = GameState(15)
    seq = [(7, 0), (8, 0), (7, 1), (8, 1), (7, 2), (8, 2), (7, 3), (8, 3), (6, 0), (8, 4)]
    for r, c in seq:
        g.move(r * 15 + c)
    assert g.game_end() == WHITE


def test_no_false_win():
    g = GameState(15)
    for i in range(4):
        g.move(7 * 15 + i)
        g.move(0 * 15 + i)
    assert g.game_end() == 0


def test_features():
    g = GameState(15)
    g.move(7 * 15 + 7)  # 黑
    g.move(7 * 15 + 8)  # 白
    f = g.current_state()
    assert f.shape == (4, 15, 15)
    # 当前是黑方视角：通道0 应含白子？不对——当前玩家=黑，己方=黑
    assert f[0, 7, 7] == 1 and f[0, 7, 8] == 0  # 己方黑
    assert f[1, 7, 8] == 1 and f[1, 7, 7] == 0  # 对方白
    assert f[2, 7, 8] == 1  # 最后一手
    assert f[3, 0, 0] == 1  # 黑方全 1


def test_board_string_roundtrip():
    g = GameState(15)
    g.move(7 * 15 + 7)
    g.move(7 * 15 + 8)
    s = g.board_string()
    assert len(s) == 15 * 15 + 14
    g2 = GameState.from_board_string(s)
    assert g2.board[7, 7] == BLACK
    assert g2.board[7, 8] == WHITE
    assert g2.current_player == BLACK  # 黑=白各 1，轮黑
