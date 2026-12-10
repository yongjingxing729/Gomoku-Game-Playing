from gomoku import protocol
from gomoku.game_store import GameStore
from gomoku.local_player import LocalAIPlayer
from gomoku.server import GomokuServer

EMPTY = "/".join(["." * 15] * 15)


class FakeAI:
    def choose(self, board, color, time_ms=0):
        return (7, 7)


def test_local_ai_send_recv():
    p = LocalAIPlayer("p1", "AI", FakeAI())
    p.send({"type": "start", "your_color": "black"})
    p.send({"type": "turn", "board": EMPTY, "your_budget_ms": 5000})
    msg = p.recv(timeout=1)
    assert msg == {"type": "move", "x": 7, "y": 7}
    assert p.recv(timeout=0.01) is None


def test_server_routes_local_player():
    server = GomokuServer()
    pid = server.add_local_player("内置AI", FakeAI())
    assert server.is_connected(pid)
    assert server.player_name(pid) == "内置AI"
    assert any(p["player_id"] == pid for p in server.get_players())

    server.send(pid, protocol.start("g", "black", {"name": "B", "color": "white"}))
    server.send(pid, protocol.turn("g", 1, EMPTY, None, 1_800_000, 1_800_000, 180_000, False))
    msg = server.recv(pid, timeout=1)
    assert msg is not None and msg["type"] == "move"
    server.stop()
    assert not server.is_connected(pid)


def test_game_store_default_path():
    store = GameStore()
    assert store.path.replace("\\", "/").endswith("data/games/tournament.jsonl")
