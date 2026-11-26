from gomoku_ai.game import GameState
from gomoku_ai.search_teacher import SearchTeacher, generate_search_records


def _state_with_four(color: int) -> GameState:
    g = GameState(15)
    for c in range(4):
        g.board[7, c] = color
    g.availables = [i for i in range(225) if g.board[i // 15, i % 15] == 0]
    g.current_player = 1
    return g


def test_teacher_wins_or_blocks():
    t = SearchTeacher(depth=2, width=8, seed=0)
    # 黑有活四：应直接 (7,4)
    g = _state_with_four(1)
    assert t.choose(g) == 7 * 15 + 4
    # 白有活四：黑应封堵 (7,4)
    g2 = _state_with_four(-1)
    assert t.choose(g2) == 7 * 15 + 4


def test_teacher_returns_legal_move():
    g = GameState(15)
    t = SearchTeacher(depth=2, width=6, seed=0)
    loc = t.choose(g)
    assert 0 <= loc < 225
    assert g.board[loc // 15, loc % 15] == 0


def test_generate_records_valid():
    recs = generate_search_records(n_games=1, seed=0, max_moves=80)
    assert len(recs) == 1
    from gomoku_ai.human_data import validate_record
    validate_record(recs[0], 15)
