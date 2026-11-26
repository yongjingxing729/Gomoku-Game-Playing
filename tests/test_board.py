import pytest

from gomoku.board import Board, idx_of, in_bounds
from gomoku.constants import BLACK, WHITE


def test_place_and_side():
    b = Board()
    assert b.side_to_move == BLACK
    b.place(7, 7)
    assert b.side_to_move == WHITE
    assert b.get(7, 7) == BLACK
    assert b.move_count == 1


def test_illegal_place():
    b = Board()
    b.place(7, 7)
    with pytest.raises(ValueError):
        b.place(7, 7)  # 已占用
    with pytest.raises(ValueError):
        b.place(15, 0)  # 越界
    with pytest.raises(ValueError):
        b.place(0, 0, 3)  # 非法颜色


def test_undo():
    b = Board()
    b.place(7, 7)
    b.place(7, 8)
    b.undo()
    assert b.get(7, 8) == 0
    assert b.move_count == 1


def test_winning_line_horizontal():
    b = Board()
    for c in range(5):
        b.place(7, c, BLACK)
        b.place(0, c, WHITE)
    line = b.winning_line(7, 4)
    assert line is not None
    assert set(line) == {(7, 0), (7, 1), (7, 2), (7, 3), (7, 4)}


def test_winning_line_vertical():
    b = Board()
    for r in range(5):
        b.place(r, 3, WHITE)
        b.place(r, 10, BLACK)
    assert b.winning_line(4, 3) is not None


def test_winning_line_diagonal():
    b = Board()
    for i in range(5):
        b.place(i, i, BLACK)
        b.place(i, 14 - i, WHITE)
    assert b.winning_line(2, 2) is not None
    assert b.winning_line(2, 12) is not None


def test_overline_counts_as_win():
    # freestyle：≥5 即胜，6 连也算
    b = Board()
    for i in range(6):
        b.place(7, i, BLACK)
        b.place(0, i, WHITE)
    assert b.winning_line(7, 3) is not None


def test_no_false_win():
    b = Board()
    for i in range(4):
        b.place(7, i, BLACK)
        b.place(0, i, WHITE)
    assert b.winning_line(7, 3) is None


def test_serialization_roundtrip():
    b = Board()
    moves = [(7, 7, BLACK), (7, 8, WHITE), (8, 7, BLACK)]
    for r, c, col in moves:
        b.place(r, c, col)
    s = b.to_string()
    assert len(s) == 15 * 15 + 14
    b2 = Board.from_string(s)
    assert b2.get(7, 7) == BLACK
    assert b2.get(7, 8) == WHITE
    assert b2.get(8, 7) == BLACK
    assert b2.move_count == 3
    assert b2.side_to_move == WHITE


def test_is_full():
    b = Board()
    assert not b.is_full()
    for i in range(225):
        r, c = i // 15, i % 15
        b.place(r, c, BLACK if i % 2 == 0 else WHITE)
    assert b.is_full()


def test_index_helpers():
    assert idx_of(0, 0) == 0
    assert idx_of(14, 14) == 224
    assert idx_of(3, 5) == 3 * 15 + 5
    assert in_bounds(0, 0) and in_bounds(14, 14)
    assert not in_bounds(-1, 0) and not in_bounds(0, 15)
