"""Tkinter 可视化主控。

- 15×15 棋盘 Canvas（木色、星位、坐标、黑白子、最后落子、五连高亮）。
- 侧栏：已连接选手、积分榜、对局日志、当前局状态、控制按钮。
- server 跑在后台线程，GUI 主线程用 `root.after(50, poll)` 轮询事件刷新。
"""

from __future__ import annotations

import subprocess
import sys
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any, Dict, List, Optional

from .board import Board
from .constants import (
    BLACK,
    BLACK_NAME,
    BOARD_SIZE,
    DEFAULT_BYO_YOMI_MS,
    DEFAULT_HOST,
    DEFAULT_MAIN_TIME_MS,
    DEFAULT_MAX_MOVE_TIME_MS,
    DEFAULT_PORT,
    EMPTY,
    WHITE,
)
from .game_store import GameStore
from .server import GomokuServer
from .tournament import TournamentManager


class MasterGUI:
    """主控窗口。"""

    CELL = 34          # 每格像素
    LABEL = 20         # 坐标标签空间
    PAD = 12           # 四周留白
    STONE_R = 15       # 棋子半径

    def __init__(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, start_server: bool = True) -> None:
        self.host = host
        self.port = port
        self.server = GomokuServer(host, port)
        self.tournament: Optional[TournamentManager] = None
        self.bot_procs: List[subprocess.Popen] = []
        self._bot_counter = 0
        self.record_store = GameStore(
            str(Path(__file__).resolve().parents[1] / "data" / "games" / "tournament.jsonl")
        )

        # 当前展示的棋盘状态
        self.board = Board()
        self.last_move: Optional[tuple[int, int]] = None
        self.winning_line: Optional[List[tuple[int, int]]] = None

        self._origin = (self.LABEL + self.PAD, self.LABEL + self.PAD)
        self._canvas_px = self._origin[0] * 2 + self.CELL * (BOARD_SIZE - 1)

        self.root = tk.Tk()
        self.root.title("五子棋主控系统")
        self._build_ui()

        if start_server:
            self.server.start()
            self.port = self.server.port
            self._log(f"server 监听 {self.host}:{self.port}")
            self._add_builtin_ai()

        self.root.after(50, self._poll)

    # ------------------------------------------------------------------ UI 构建
    def _build_ui(self) -> None:
        main = ttk.Frame(self.root, padding=8)
        main.pack(fill="both", expand=True)

        # 左：棋盘
        board_frame = ttk.Frame(main)
        board_frame.pack(side="left", fill="both", expand=True)
        self.canvas = tk.Canvas(
            board_frame,
            width=self._canvas_px,
            height=self._canvas_px,
            background="#DDBB88",
            highlightthickness=0,
        )
        self.canvas.pack(padx=4, pady=4)

        # 右：侧栏
        side = ttk.Frame(main, width=340)
        side.pack(side="right", fill="y", padx=(8, 0))
        side.pack_propagate(False)

        ttk.Label(side, text="已连接选手", font=("", 10, "bold")).pack(anchor="w")
        self.player_list = tk.Listbox(side, height=6)
        self.player_list.pack(fill="x", pady=(2, 8))

        ttk.Label(side, text="积分榜", font=("", 10, "bold")).pack(anchor="w")
        cols = ("rank", "name", "score", "wins", "losses", "draws")
        self.standings_tree = ttk.Treeview(side, columns=cols, show="headings", height=8)
        for c, w in (("rank", 40), ("name", 90), ("score", 50), ("wins", 40), ("losses", 40), ("draws", 40)):
            self.standings_tree.heading(c, text=c)
            self.standings_tree.column(c, width=w, anchor="center")
        self.standings_tree.pack(fill="x", pady=(2, 8))

        ttk.Label(side, text="当前对局", font=("", 10, "bold")).pack(anchor="w")
        self.status_var = tk.StringVar(value="未开始")
        ttk.Label(side, textvariable=self.status_var, wraplength=300).pack(anchor="w", pady=(2, 4))
        # 象棋钟状态（剩余主时 / 读秒）
        self.clock_var = tk.StringVar(value="")
        ttk.Label(side, textvariable=self.clock_var, wraplength=300).pack(anchor="w", pady=(0, 8))

        # 设置
        setf = ttk.LabelFrame(side, text="设置", padding=6)
        setf.pack(fill="x", pady=(0, 8))
        ttk.Label(setf, text="端口").grid(row=0, column=0, sticky="w")
        self.port_var = tk.StringVar(value=str(self.port))
        ttk.Entry(setf, textvariable=self.port_var, width=8).grid(row=0, column=1, padx=4)
        ttk.Label(setf, text="主时(分)").grid(row=1, column=0, sticky="w", pady=2)
        self.main_time_var = tk.StringVar(value=str(DEFAULT_MAIN_TIME_MS // 60_000))
        ttk.Entry(setf, textvariable=self.main_time_var, width=8).grid(row=1, column=1, pady=2)
        ttk.Label(setf, text="每步上限(秒)").grid(row=2, column=0, sticky="w")
        self.max_move_var = tk.StringVar(value=str(DEFAULT_MAX_MOVE_TIME_MS // 1000))
        ttk.Entry(setf, textvariable=self.max_move_var, width=8).grid(row=2, column=1)
        ttk.Label(setf, text="读秒(秒)").grid(row=3, column=0, sticky="w", pady=2)
        self.byo_yomi_var = tk.StringVar(value=str(DEFAULT_BYO_YOMI_MS // 1000))
        ttk.Entry(setf, textvariable=self.byo_yomi_var, width=8).grid(row=3, column=1, pady=2)
        ttk.Button(setf, text="应用设置", command=self._apply_settings).grid(row=4, column=0, columnspan=2, pady=4, sticky="we")

        # 控制按钮
        btns = ttk.Frame(side)
        btns.pack(fill="x", pady=(0, 8))
        ttk.Button(btns, text="开始循环赛", command=self._start_tournament).grid(row=0, column=0, sticky="we", padx=2)
        ttk.Button(btns, text="暂停", command=self._pause).grid(row=0, column=1, sticky="we", padx=2)
        ttk.Button(btns, text="继续", command=self._resume).grid(row=1, column=0, sticky="we", padx=2, pady=2)
        ttk.Button(btns, text="停止", command=self._stop).grid(row=1, column=1, sticky="we", padx=2, pady=2)
        ttk.Button(btns, text="重置", command=self._reset).grid(row=2, column=0, sticky="we", padx=2)
        ttk.Button(btns, text="生成随机bot", command=lambda: self._spawn_bot("random")).grid(row=2, column=1, sticky="we", padx=2)
        ttk.Button(btns, text="生成贪心bot", command=lambda: self._spawn_bot("greedy")).grid(row=3, column=0, sticky="we", padx=2, pady=2)
        for i in range(2):
            btns.columnconfigure(i, weight=1)

        ttk.Label(side, text="对局日志", font=("", 10, "bold")).pack(anchor="w")
        logf = ttk.Frame(side)
        logf.pack(fill="both", expand=True)
        self.log_text = tk.Text(logf, height=10, state="disabled", wrap="word")
        sb = ttk.Scrollbar(logf, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.log_text.pack(side="left", fill="both", expand=True)

        self._draw_board()

    # ------------------------------------------------------------------ 棋盘绘制
    def _px(self, row: int, col: int) -> tuple[int, int]:
        ox, oy = self._origin
        return ox + col * self.CELL, oy + row * self.CELL

    def _draw_board(self) -> None:
        c = self.canvas
        c.delete("all")
        ox, oy = self._origin
        n = BOARD_SIZE

        # 背景
        c.create_rectangle(0, 0, self._canvas_px, self._canvas_px, fill="#DDBB88", outline="")

        # 网格线 + 坐标标签
        for i in range(n):
            x, y = self._px(i, i)
            c.create_line(ox, y, ox + self.CELL * (n - 1), y, fill="#5a4632")
            c.create_line(x, oy, x, oy + self.CELL * (n - 1), fill="#5a4632")
            c.create_text(x, self.PAD, text=str(i), fill="#3a2a1a", font=("", 7))
            c.create_text(self.PAD, y, text=str(i), fill="#3a2a1a", font=("", 7))

        # 星位
        for r, col in ((3, 3), (3, 11), (11, 3), (11, 11), (7, 7)):
            x, y = self._px(r, col)
            c.create_oval(x - 3, y - 3, x + 3, y + 3, fill="#3a2a1a", outline="")

        # 棋子
        for r in range(n):
            for col in range(n):
                color = self.board.get(r, col)
                if color == EMPTY:
                    continue
                self._draw_stone(r, col, color)

        # 最后落子标记
        if self.last_move is not None:
            x, y = self._px(*self.last_move)
            c.create_oval(x - 4, y - 4, x + 4, y + 4, outline="#cc2222", width=2)

        # 五连高亮
        if self.winning_line:
            for r, col in self.winning_line:
                x, y = self._px(r, col)
                c.create_oval(x - self.STONE_R - 2, y - self.STONE_R - 2,
                              x + self.STONE_R + 2, y + self.STONE_R + 2,
                              outline="#e63946", width=3)

    def _draw_stone(self, row: int, col: int, color: int) -> None:
        x, y = self._px(row, col)
        r = self.STONE_R
        if color == BLACK:
            self.canvas.create_oval(x - r, y - r, x + r, y + r, fill="#151515", outline="#000")
            self.canvas.create_oval(x - r + 4, y - r + 4, x - r + 8, y - r + 8, fill="#6a6a6a", outline="")
        else:
            self.canvas.create_oval(x - r, y - r, x + r, y + r, fill="#f7f7f7", outline="#888")
            self.canvas.create_oval(x - r + 3, y - r + 3, x - r + 7, y - r + 7, fill="#ffffff", outline="")

    # ------------------------------------------------------------------ 事件轮询
    def _poll(self) -> None:
        try:
            while True:
                ev = self.server.next_event(timeout=0)
                if ev is None:
                    break
                self._handle_server_event(*ev)
        except Exception:
            pass

        if self.tournament is not None:
            try:
                while True:
                    ev = self.tournament.next_event(timeout=0)
                    if ev is None:
                        break
                    self._handle_tournament_event(*ev)
            except Exception:
                pass

        self._refresh_players()
        self.root.after(50, self._poll)

    def _handle_server_event(self, event_type: str, data: Dict[str, Any]) -> None:
        if event_type == "player_connected":
            self._log(f"选手 {data['name']} ({data['player_id']}) 已连接")
        elif event_type == "player_disconnected":
            self._log(f"选手 {data['name']} ({data['player_id']}) 已断开")
        elif event_type == "log":
            self._log(str(data))

    def _handle_tournament_event(self, event_type: str, data: Any) -> None:
        if event_type == "match_started":
            self.status_var.set(f"{data['game_id']}: {data['black']} (黑) vs {data['white']} (白)")
            self._log(f"开始 {data['game_id']}: {data['black']} vs {data['white']}")
        elif event_type == "move_played":
            self.board = Board.from_string(data["board"])
            lm = data.get("last_move")
            self.last_move = (lm["y"], lm["x"]) if lm else None
            self.winning_line = data.get("winning_line")
            self._draw_board()
        elif event_type == "match_finished":
            r = data["result"]
            w = r.winner_id if r.winner_id else "平局"
            self._log(f"结束 {data['game_id']}: 胜者 {w} ({r.reason}) 共 {r.move_count} 手")
        elif event_type == "standings":
            self._update_standings(data)
        elif event_type == "clock":
            self._update_clock(data)
        elif event_type == "tournament_finished":
            self.status_var.set("循环赛结束")
            self._log("循环赛结束")

    def _refresh_players(self) -> None:
        players = self.server.get_players()
        current = [self.player_list.get(i) for i in range(self.player_list.size())]
        wanted = [f"{p['name']} ({p['player_id']})" for p in players]
        if current != wanted:
            self.player_list.delete(0, tk.END)
            for w in wanted:
                self.player_list.insert(tk.END, w)

    def _update_standings(self, standings: List[Dict[str, Any]]) -> None:
        self.standings_tree.delete(*self.standings_tree.get_children())
        for row in standings:
            self.standings_tree.insert(
                "",
                "end",
                values=(
                    row["rank"],
                    row["name"],
                    f"{row['score']:g}",
                    row["wins"],
                    row["losses"],
                    row["draws"],
                ),
            )

    def _log(self, msg: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert("end", msg + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    # ------------------------------------------------------------------ 时钟
    @staticmethod
    def _fmt_clock(name: str, snap: Dict[str, Any]) -> str:
        ms = max(0, int(snap.get("main_remaining_ms", 0)))
        text = f"{name} {ms // 60_000}:{(ms % 60_000) // 1000:02d}"
        if snap.get("byo_yomi"):
            text += " 读秒"
        return text

    def _update_clock(self, data: Dict[str, Any]) -> None:
        turn = data.get("turn", "")
        turn_name = {"black": "黑", "white": "白"}.get(turn, turn)
        self.clock_var.set(
            f"{self._fmt_clock('黑', data.get('black', {}))}   |   "
            f"{self._fmt_clock('白', data.get('white', {}))}"
            + (f"   （{turn_name} 思考中）" if turn_name else "")
        )

    # ------------------------------------------------------------------ 控制动作
    def _apply_settings(self) -> None:
        try:
            new_port = int(self.port_var.get())
            if new_port != self.port:
                if self.tournament is not None and self.tournament.is_running:
                    messagebox.showwarning("提示", "循环赛运行中，无法更改端口")
                    return
                self.server.stop()
                self.server = GomokuServer(self.host, new_port)
                self.server.start()
                self.port = self.server.port
                self.port_var.set(str(self.port))
                self._log(f"server 重启于 {self.host}:{self.port}")
                self._add_builtin_ai()
        except (ValueError, OSError) as e:
            messagebox.showerror("错误", f"端口设置失败: {e}")
            return
        self._log("设置已应用")

    def _time_settings(self) -> tuple[int, int, int]:
        """读取（主时 ms、每步上限 ms、读秒 ms）。输入单位：分钟 / 秒 / 秒。"""
        try:
            main_ms = int(float(self.main_time_var.get()) * 60_000)
            max_move_ms = int(float(self.max_move_var.get()) * 1_000)
            byo_yomi_ms = int(float(self.byo_yomi_var.get()) * 1_000)
        except ValueError:
            main_ms, max_move_ms, byo_yomi_ms = (
                DEFAULT_MAIN_TIME_MS,
                DEFAULT_MAX_MOVE_TIME_MS,
                DEFAULT_BYO_YOMI_MS,
            )
        if main_ms < 0:
            main_ms = 0
        if max_move_ms <= 0:
            max_move_ms = DEFAULT_MAX_MOVE_TIME_MS
        if byo_yomi_ms <= 0:
            byo_yomi_ms = DEFAULT_BYO_YOMI_MS
        return main_ms, max_move_ms, byo_yomi_ms

    def _add_builtin_ai(self) -> None:
        """把主控内置 AI 注册为选手（与 Socket 选手一起参加循环赛）。"""
        try:
            from gomoku_ai.config import Config
            from gomoku_ai.player import GomokuAI

            model = Path(__file__).resolve().parents[1] / "models" / "current.npz"
            if not model.exists():
                raise FileNotFoundError(str(model))
            cfg = Config()
            cfg.play_engine = "search"
            ai = GomokuAI(str(model), cfg)
            pid = self.server.add_local_player("内置AI", ai, think_ms=2000)
            self._log(f"内置 AI 已加入：{pid}")
        except Exception as exc:
            self._log(f"内置 AI 加载失败：{exc}")

    def _start_tournament(self) -> None:
        players = [p["player_id"] for p in self.server.get_players()]
        if len(players) < 2:
            messagebox.showinfo("提示", "选手不足 2 名，无法开始循环赛")
            return
        main_ms, max_move_ms, byo_yomi_ms = self._time_settings()
        self.tournament = TournamentManager(
            self.server,
            players=players,
            main_time_ms=main_ms,
            max_move_time_ms=max_move_ms,
            byo_yomi_ms=byo_yomi_ms,
            record_store=self.record_store,
        )
        self.status_var.set("循环赛运行中")
        self.clock_var.set("")
        self.tournament.start()

    def _pause(self) -> None:
        if self.tournament:
            self.tournament.pause()

    def _resume(self) -> None:
        if self.tournament:
            self.tournament.resume()

    def _stop(self) -> None:
        if self.tournament:
            self.tournament.stop()

    def _reset(self) -> None:
        if self.tournament:
            self.tournament.reset()
        self.board = Board()
        self.last_move = None
        self.winning_line = None
        self._draw_board()
        self._update_standings([])
        self.status_var.set("未开始")
        self.clock_var.set("")

    def _spawn_bot(self, kind: str) -> None:
        self._bot_counter += 1
        name = ("Random" if kind == "random" else "Greedy") + f"-{self._bot_counter}"
        module = "gomoku.bots.random_bot" if kind == "random" else "gomoku.bots.greedy_bot"
        cmd = [sys.executable, "-m", module, "--name", name, "--host", self.host, "--port", str(self.port)]
        proc = subprocess.Popen(cmd)
        self.bot_procs.append(proc)
        self._log(f"已生成 {kind} bot: {name}")

    def close(self) -> None:
        for p in self.bot_procs:
            try:
                p.terminate()
            except OSError:
                pass
        self.server.stop()

    def mainloop(self) -> None:
        try:
            self.root.mainloop()
        finally:
            self.close()
