"""玩家对弈界面：启动页选择「人机对弈 / 真人对战」，点击棋盘落子。

训练/自我博弈不在本界面提供；开发者训练入口见 README 的「开发者」章节。
"""

from __future__ import annotations

import argparse
import tkinter as tk
from pathlib import Path
from tkinter import messagebox

from .constants import BLACK, BLACK_NAME, BOARD_SIZE, WHITE, WHITE_NAME
from .game_store import GameStore
from .local_game import LocalGame

BG = "#f3ead8"
BOARD_BG = "#ddbb88"
LINE = "#5a4632"
TEXT = "#3a2a1a"


class GomokuApp:
    CELL = 36
    PAD = 44
    STONE_R = 15

    def __init__(self, model_path: str | None = None) -> None:
        self.root = tk.Tk()
        self.root.title("五子棋")
        self.root.configure(bg=BG)
        self.root.resizable(False, False)
        self._canvas_px = self.PAD * 2 + self.CELL * (BOARD_SIZE - 1)

        if model_path is None:
            model_path = str(Path(__file__).resolve().parents[1] / "models" / "current.npz")
        self.model_path = Path(model_path)

        self.container = tk.Frame(self.root, bg=BG)
        self.container.pack(fill="both", expand=True)

        self.game: LocalGame | None = None
        self.ai = None
        self.ai_thinking = False
        self._saved = False
        self.canvas: tk.Canvas | None = None
        self.status_var = tk.StringVar()
        self.info_var = tk.StringVar()

        self.show_start()

    # ------------------------------------------------------------------ 页面
    def _clear(self) -> None:
        for w in self.container.winfo_children():
            w.destroy()

    def show_start(self) -> None:
        self._clear()
        self.game = None
        self.ai_thinking = False
        frame = tk.Frame(self.container, bg=BG)
        frame.pack(fill="both", expand=True)

        tk.Label(frame, text="五 子 棋", font=("Microsoft YaHei", 36, "bold"),
                 bg=BG, fg=TEXT).pack(pady=(78, 6))
        tk.Label(frame, text="15 × 15 · 无禁手 · 黑先", font=("Microsoft YaHei", 12),
                 bg=BG, fg="#7a6a55").pack()

        btns = tk.Frame(frame, bg=BG)
        btns.pack(pady=48)
        tk.Button(btns, text="人机对弈", command=lambda: self.show_color_choice("pve"),
                  font=("Microsoft YaHei", 16), width=12, height=2,
                  bg="#8b5e3c", fg="white", activebackground="#6f4a2f",
                  activeforeground="white", relief="flat", cursor="hand2").pack(side="left", padx=16)
        tk.Button(btns, text="真人对战", command=lambda: self.show_color_choice("pvp"),
                  font=("Microsoft YaHei", 16), width=12, height=2,
                  bg="#4a6fa5", fg="white", activebackground="#3b5a86",
                  activeforeground="white", relief="flat", cursor="hand2").pack(side="left", padx=16)

        tk.Label(frame, text="人机对弈：选择执黑或执白；真人对战：选择玩家1执黑或执白",
                 font=("Microsoft YaHei", 10), bg=BG, fg="#8a7a65").pack(pady=(4, 0))

    def show_color_choice(self, mode: str) -> None:
        """选择黑白子页面。"""
        self._clear()
        self.game = None
        self.ai_thinking = False
        frame = tk.Frame(self.container, bg=BG)
        frame.pack(fill="both", expand=True)

        title = "人机对弈" if mode == "pve" else "真人对战"
        subtitle = "请选择你的执子" if mode == "pve" else "请选择玩家1的执子"
        tk.Label(frame, text=title, font=("Microsoft YaHei", 30, "bold"),
                 bg=BG, fg=TEXT).pack(pady=(90, 8))
        tk.Label(frame, text=subtitle, font=("Microsoft YaHei", 13),
                 bg=BG, fg="#7a6a55").pack(pady=(0, 28))

        btns = tk.Frame(frame, bg=BG)
        btns.pack()
        if mode == "pve":
            black_cmd = lambda: self.start_game("pve", human_color=BLACK)
            white_cmd = lambda: self.start_game("pve", human_color=WHITE)
            black_text, white_text = "我执黑（先手）", "我执白（后手）"
        else:
            black_cmd = lambda: self.start_game("pvp", player1_color=BLACK)
            white_cmd = lambda: self.start_game("pvp", player1_color=WHITE)
            black_text, white_text = "玩家1 执黑（先手）", "玩家1 执白（后手）"

        tk.Button(btns, text=black_text, command=black_cmd,
                  font=("Microsoft YaHei", 14), width=18, height=2,
                  bg="#2b2b2b", fg="white", activebackground="#111",
                  activeforeground="white", relief="flat", cursor="hand2").pack(side="left", padx=12)
        tk.Button(btns, text=white_text, command=white_cmd,
                  font=("Microsoft YaHei", 14), width=18, height=2,
                  bg="#e8e2d6", fg="#333", activebackground="#d6cfc0",
                  activeforeground="#333", relief="flat", cursor="hand2").pack(side="left", padx=12)

        tk.Button(frame, text="返回", command=self.show_start,
                  font=("Microsoft YaHei", 11), width=10,
                  bg="#a08060", fg="white", relief="flat",
                  cursor="hand2").pack(pady=36)

    def start_game(self, mode: str, human_color: int = BLACK,
                   player1_color: int = BLACK) -> None:
        if mode == "pve" and self.ai is None:
            try:
                self.ai = self._load_ai()
            except Exception as exc:  # 模型缺失/依赖缺失
                messagebox.showerror("无法加载 AI", f"{exc}\n\n请确认 models/current.npz 存在，且已安装 numpy。")
                return
        self.game = LocalGame(mode=mode, human_color=human_color, ai=self.ai,
                              player1_color=player1_color)
        self._saved = False
        self._show_game()

    def _load_ai(self):
        from gomoku_ai.config import Config
        from gomoku_ai.player import GomokuAI

        if not self.model_path.exists():
            raise FileNotFoundError(str(self.model_path))
        cfg = Config()
        cfg.play_engine = "search"
        return GomokuAI(str(self.model_path), cfg)

    def _show_game(self) -> None:
        self._clear()
        self.ai_thinking = False
        outer = tk.Frame(self.container, bg=BG)
        outer.pack(fill="both", expand=True, padx=14, pady=14)

        left = tk.Frame(outer, bg=BG)
        left.pack(side="left", fill="both", expand=True)
        self.canvas = tk.Canvas(left, width=self._canvas_px, height=self._canvas_px,
                                bg=BOARD_BG, highlightthickness=0, cursor="hand2")
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self._on_click)

        side = tk.Frame(outer, bg=BG, width=280)
        side.pack(side="right", fill="y", padx=(16, 0))
        side.pack_propagate(False)

        mode_text = "人机对弈" if self.game.mode == "pve" else "真人对战"
        tk.Label(side, text=mode_text, font=("Microsoft YaHei", 18, "bold"),
                 bg=BG, fg=TEXT).pack(anchor="w", pady=(4, 6))
        self.roles_var = tk.StringVar()
        tk.Label(side, textvariable=self.roles_var, font=("Microsoft YaHei", 11),
                 bg=BG, fg="#7a6a55").pack(anchor="w", pady=(0, 10))
        self.roles_var.set(self.game.roles_text())

        tk.Label(side, textvariable=self.status_var, font=("Microsoft YaHei", 14),
                 bg=BG, fg="#5a4632", wraplength=260, justify="left").pack(anchor="w")
        tk.Label(side, textvariable=self.info_var, font=("Microsoft YaHei", 10),
                 bg=BG, fg="#8a7a65").pack(anchor="w", pady=(6, 18))

        tk.Button(side, text="重新开始", command=self._restart,
                  font=("Microsoft YaHei", 12), width=18, bg="#8b5e3c", fg="white",
                  relief="flat", cursor="hand2").pack(pady=4)
        tk.Button(side, text="悔棋", command=self._undo,
                  font=("Microsoft YaHei", 12), width=18, bg="#6f7f5a", fg="white",
                  relief="flat", cursor="hand2").pack(pady=4)
        tk.Button(side, text="返回主菜单", command=self.show_start,
                  font=("Microsoft YaHei", 12), width=18, bg="#a08060", fg="white",
                  relief="flat", cursor="hand2").pack(pady=4)

        self._redraw()
        self._refresh()
        if self.game.mode == "pve" and not self.game.human_turn:
            self._ai_turn()

    # ------------------------------------------------------------------ 交互
    def _on_click(self, event) -> None:
        if self.game is None or self.canvas is None:
            return
        if self.game.is_over or self.ai_thinking:
            return
        if self.game.mode == "pve" and not self.game.human_turn:
            return
        col = int(round((event.x - self.PAD) / self.CELL))
        row = int(round((event.y - self.PAD) / self.CELL))
        if not (0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE):
            return
        x, y = self._px(row, col)
        if abs(event.x - x) > self.CELL * 0.46 or abs(event.y - y) > self.CELL * 0.46:
            return
        if self.game.place(row, col):
            self._after_move()

    def _after_move(self) -> None:
        self._redraw()
        self._refresh()
        if self.game.is_over:
            self._announce()
        elif self.game.mode == "pve" and not self.game.human_turn:
            self._ai_turn()

    def _ai_turn(self) -> None:
        """同步走一步 AI（search 引擎约 40ms，足够快；避免跨线程操作 Tk）。"""
        if self.game is None or self.game.is_over or self.ai_thinking:
            return
        self.ai_thinking = True
        self._refresh()
        self.root.update_idletasks()
        try:
            move = self.game.ai_move()
        except Exception as exc:
            self.ai_thinking = False
            self._refresh()
            messagebox.showerror("AI 出错", str(exc))
            return
        self.ai_thinking = False
        if move is None and not self.game.is_over:
            messagebox.showwarning("提示", "AI 没有给出合法落子")
        self._redraw()
        self._refresh()
        if self.game.is_over:
            self._announce()

    def _restart(self) -> None:
        if self.game is None:
            return
        self.game.reset()
        self._saved = False
        self.ai_thinking = False
        self._redraw()
        self._refresh()
        if self.game.mode == "pve" and not self.game.human_turn:
            self._ai_turn()

    def _undo(self) -> None:
        if self.game is None or self.ai_thinking:
            return
        if self.game.undo():
            self._redraw()
            self._refresh()
            if self.game.mode == "pve" and not self.game.human_turn:
                self._ai_turn()

    def _refresh(self) -> None:
        if self.game is None:
            return
        self.status_var.set(self.game.status_text())
        self.info_var.set(f"手数：{self.game.move_count}")

    def _announce(self) -> None:
        if self.game is None:
            return
        self._save_record()
        messagebox.showinfo("对局结束", self.game.winner_text())

    def _save_record(self) -> None:
        """把本局棋谱追加到 data/games/human.jsonl，供后训练使用。"""
        if self._saved or self.game is None or not self.game.is_over:
            return
        self._saved = True
        try:
            moves = [[c, r] for r, c, _ in self.game.board.history]
            if self.game.winner == 0:
                winner = "draw"
            elif self.game.winner == BLACK:
                winner = "B"
            else:
                winner = "W"
            if self.game.mode == "pve":
                black = "你" if self.game.human_color == BLACK else "内置AI"
                white = "内置AI" if black == "你" else "你"
            else:
                black = "玩家1" if self.game.player1_color == BLACK else "玩家2"
                white = "玩家2" if black == "玩家1" else "玩家1"
            GameStore(str(Path(__file__).resolve().parents[1] / "data" / "games" / "human.jsonl")).add(
                moves, winner, black=black, white=white, source=self.game.mode
            )
        except Exception:
            pass

    # ------------------------------------------------------------------ 绘制
    def _px(self, row: int, col: int) -> tuple[int, int]:
        return self.PAD + col * self.CELL, self.PAD + row * self.CELL

    def _redraw(self) -> None:
        c = self.canvas
        if c is None or self.game is None:
            return
        c.delete("all")
        n = BOARD_SIZE
        c.create_rectangle(0, 0, self._canvas_px, self._canvas_px,
                           fill=BOARD_BG, outline="")

        for i in range(n):
            x, y = self._px(i, i)
            c.create_line(self.PAD, y, self.PAD + self.CELL * (n - 1), y, fill=LINE)
            c.create_line(x, self.PAD, x, self.PAD + self.CELL * (n - 1), fill=LINE)
            c.create_text(x, self.PAD - 20, text=str(i), fill=TEXT,
                          font=("Consolas", 8))
            c.create_text(self.PAD - 20, y, text=str(i), fill=TEXT,
                          font=("Consolas", 8))

        for r, col in ((3, 3), (3, 11), (11, 3), (11, 11), (7, 7)):
            x, y = self._px(r, col)
            c.create_oval(x - 3, y - 3, x + 3, y + 3, fill=LINE, outline="")

        for r in range(n):
            for col in range(n):
                v = self.game.board.get(r, col)
                if v != 0:
                    self._draw_stone(r, col, v)

        if self.game.last_move is not None:
            x, y = self._px(*self.game.last_move)
            c.create_oval(x - 4, y - 4, x + 4, y + 4, outline="#cc2222", width=2)

        if self.game.win_line:
            for r, col in self.game.win_line:
                x, y = self._px(r, col)
                c.create_oval(x - self.STONE_R - 2, y - self.STONE_R - 2,
                              x + self.STONE_R + 2, y + self.STONE_R + 2,
                              outline="#e63946", width=3)

    def _draw_stone(self, row: int, col: int, color: int) -> None:
        x, y = self._px(row, col)
        r = self.STONE_R
        c = self.canvas
        if color == BLACK:
            c.create_oval(x - r, y - r, x + r, y + r, fill="#151515", outline="#000")
            c.create_oval(x - r + 4, y - r + 4, x - r + 8, y - r + 8,
                          fill="#6a6a6a", outline="")
        else:
            c.create_oval(x - r, y - r, x + r, y + r, fill="#f7f7f7", outline="#888")
            c.create_oval(x - r + 3, y - r + 3, x - r + 7, y - r + 7,
                          fill="#ffffff", outline="")

    # ------------------------------------------------------------------ 运行
    def run(self) -> None:
        self.root.mainloop()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="五子棋玩家界面（人机 / 真人）")
    parser.add_argument("--model", default=None, help="AI 模型路径")
    parser.add_argument("--selftest", action="store_true",
                        help="构建界面后立即销毁并打印 APP OK")
    args = parser.parse_args(argv)

    app = GomokuApp(model_path=args.model)
    if args.selftest:
        app.show_color_choice("pve")
        app.root.update_idletasks()
        app.show_color_choice("pvp")
        app.root.update_idletasks()
        app.start_game("pvp")
        app.root.update_idletasks()
        app.root.destroy()
        print("APP OK")
        return 0

    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
