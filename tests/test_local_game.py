from gomoku.constants import BLACK, WHITE
from gomoku.local_game import LocalGame


class FakeAI:
    def __init__(self, move=(7, 7)):
        self.move = move
        self.calls = 0

    def choose(self, board, color, time_ms=0):
        self.calls += 1
        return self.move  # (x, y)


def test_pvp_alternates_and_win():
    g = LocalGame("pvp")
    assert g.current_player == BLACK
    for c in range(5):
        assert g.place(7, c)  # 黑
        if c < 4:
            assert g.place(0, c)  # 白
    assert g.winner == BLACK
    assert g.is_over
    assert g.win_line is not None
    assert g.status_text() == "黑方获胜"


def test_illegal_place():
    g = LocalGame("pvp")
    assert g.place(7, 7)
    assert not g.place(7, 7)      # 已占用
    assert not g.place(-1, 0)     # 越界
    assert not g.place(0, 15)     # 越界


def test_pve_and_ai_move():
    ai = FakeAI((7, 7))
    g = LocalGame("pve", human_color=BLACK, ai=ai)
    assert g.human_turn
    assert g.place(7, 8)          # 人执黑
    assert not g.human_turn       # 轮到 AI
    move = g.ai_move()
    assert move == (7, 7)         # ai.choose 返回 (x,y)，落子 (row=7,col=7)
    assert g.board.get(7, 7) == WHITE
    assert ai.calls == 1


def test_ai_move_not_on_human_turn():
    ai = FakeAI()
    g = LocalGame("pve", human_color=BLACK, ai=ai)
    assert g.ai_move() is None
    assert ai.calls == 0


def test_reset_and_undo():
    g = LocalGame("pvp")
    g.place(7, 7)
    g.place(7, 8)
    assert g.move_count == 2
    assert g.undo()
    assert g.move_count == 1
    g.reset()
    assert g.move_count == 0
    assert not g.is_over


def test_pve_undo_two_moves():
    ai = FakeAI((7, 7))
    g = LocalGame("pve", human_color=BLACK, ai=ai)
    g.place(7, 8)
    g.ai_move()
    assert g.move_count == 2
    assert g.undo()
    assert g.move_count == 0
    assert g.human_turn


def test_pve_human_white():
    ai = FakeAI((7, 7))
    g = LocalGame("pve", human_color=WHITE, ai=ai)
    assert not g.human_turn
    assert g.roles_text() == "你：白　·　AI：黑"
    assert g.status_text() == "AI 思考中…"
    move = g.ai_move()
    assert move == (7, 7)
    assert g.board.get(7, 7) == BLACK
    assert g.current_player == WHITE
    assert g.human_turn


def test_pvp_player1_white():
    g = LocalGame("pvp", player1_color=WHITE)
    assert g.roles_text() == "玩家1：白　·　玩家2：黑"
    assert g.status_text() == "玩家2 落子（黑）"
    g.place(7, 7)
    assert g.status_text() == "玩家1 落子（白）"


def test_winner_text():
    g = LocalGame("pvp", player1_color=WHITE)  # 玩家2执黑先手
    for c in range(5):
        g.place(7, c)          # 玩家2（黑）
        if c < 4:
            g.place(0, c)      # 玩家1（白）
    assert g.winner == BLACK
    assert g.winner_text() == "玩家2 获胜！"
