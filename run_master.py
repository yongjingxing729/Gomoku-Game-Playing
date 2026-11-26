"""Tkinter 可视化主控入口。

正常：
    python run_master.py [--host 127.0.0.1] [--port 9527]

冒烟（无人值守，不进入 mainloop）：
    python run_master.py --selftest
"""

from __future__ import annotations

import argparse

from gomoku.constants import DEFAULT_HOST, DEFAULT_PORT
from gomoku.gui import MasterGUI


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="五子棋可视化主控")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--selftest", action="store_true", help="构建 GUI 后立即销毁并打印 GUI OK")
    args = parser.parse_args(argv)

    if args.selftest:
        gui = MasterGUI(host=args.host, port=args.port, start_server=False)
        gui.root.withdraw()
        gui.root.update_idletasks()
        gui.root.destroy()
        print("GUI OK")
        return 0

    gui = MasterGUI(host=args.host, port=args.port)
    gui.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
