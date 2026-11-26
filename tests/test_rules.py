from gomoku.board import Board
from gomoku.constants import BLACK, WHITE
from gomoku.rules import (
    Reason,
    Result,
    is_legal_move,
    opponent,
    result_after_move,
)


def test_opponent():
    assert opponent(BLACK) == WHITE
    assert opponent(WHITE) == BLACK


def test_is_legal_move():
    b = Board()
    assert is_legal_move(b, 7, 7, BLACK)
    assert not is_legal_move(b, 7, 7, WHITE)  # 轮黑
    b.place(7, 7)
    assert is_legal_move(b, 0, 0, WHITE)
    assert not is_legal_move(b, 0, 0, BLACK)  # 轮白
    assert not is_legal_move(b, 7, 7, WHITE)  # 已占用


def test_result_win():
    b = Board()
    for i in range(9):
        color = BLACK if i % 2 == 0 else WHITE
        if i < 5:
            b.place(7, i, color)
        else:
            b.place(0, i - 5, color)
    # 第 5 手后黑已在 (7,0..4) 连五
    b2 = Board()
    b2.place(7, 0, BLACK)
    b2.place(0, 0, WHITE)
    b2.place(7, 1, BLACK)
    b2.place(0, 1, WHITE)
    b2.place(7, 2, BLACK)
    b2.place(0, 2, WHITE)
    b2.place(7, 3, BLACK)
    b2.place(0, 3, WHITE)
    b2.place(7, 4, BLACK)
    res = result_after_move(b2)
    assert res is not None
    result, reason, winner = res
    assert result == Result.WIN
    assert reason == Reason.FIVE
    assert winner == BLACK
