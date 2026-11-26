from gomoku_ai.game import GameState
from gomoku_ai.human_data import validate_record
from gomoku_ai.knowledge import (
    OPENING_LINES,
    HumanKnowledgeTeacher,
    generate_knowledge_records,
)


def _play(state, moves, n=15):
    for x, y in moves:
        state.move(y * n + x)


def test_opening_lines_legal():
    for name, moves in OPENING_LINES:
        state = GameState(15)
        for x, y in moves:
            assert state.board[y, x] == 0, f"{name} 重复落子"
            state.move(y * 15 + x)
            assert state.game_end() == 0, f"{name} 开局不应提前结束"


def test_teacher_immediate_win():
    state = GameState(15)
    _play(state, [(7, 0), (0, 0), (7, 1), (0, 1), (7, 2), (0, 2), (7, 3), (0, 3)])
    t = HumanKnowledgeTeacher(15, seed=0)
    loc = t.choose(state)
    assert (loc % 15, loc // 15) == (7, 4)


def test_teacher_blocks_opponent_win():
    state = GameState(15)
    _play(state, [(5, 5), (7, 0), (6, 6), (7, 1), (5, 6), (7, 2), (6, 5), (7, 3)])
    t = HumanKnowledgeTeacher(15, seed=0)
    loc = t.choose(state)
    assert (loc % 15, loc // 15) == (7, 4)


def test_generate_records_decisive_and_valid():
    recs = generate_knowledge_records(n_games=3, seed=1)
    assert len(recs) >= 1
    for rec in recs:
        assert rec.winner in (-1, 1)
        assert len(rec.moves) > 0
        validate_record(rec, 15)
