from gomoku_ai.game import BLACK, GameState
from gomoku_ai.process_reward import board_threat, potential


def test_potential_symmetry_and_range():
    g = GameState(15)
    assert abs(potential(g, BLACK)) < 1e-9
    g.move(7 * 15 + 7)
    g.move(7 * 15 + 8)
    p1 = potential(g, BLACK)
    p2 = potential(g, -BLACK)
    assert -1.0 <= p1 <= 1.0
    assert abs(p1 + p2) < 1e-9


def test_threat_grows_with_open_three():
    g = GameState(15)
    g.board[7, 3] = 1
    g.board[7, 4] = 1
    g.board[7, 5] = 1
    base = board_threat(g, BLACK)
    g.board[7, 2] = 1
    g.board[7, 6] = 1
    assert board_threat(g, BLACK) >= base


def test_five_is_high():
    g = GameState(15)
    for c in range(5):
        g.board[7, c] = 1
    assert board_threat(g, BLACK) >= 1e7


def test_opponent_threat_reduces_phi():
    g = GameState(15)
    for c in range(4):
        g.board[7, c] = -1
    assert potential(g, BLACK) < 0
