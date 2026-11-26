"""玩家入口：启动后进入主菜单，选择「人机对弈」或「真人对战」。

    python run_app.py
    python run_app.py --selftest    # 无人值守构建/销毁界面，打印 APP OK
"""

from __future__ import annotations

from gomoku.app import main

if __name__ == "__main__":
    raise SystemExit(main())
