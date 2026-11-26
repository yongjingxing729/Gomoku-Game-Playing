"""全局常量定义。"""

from __future__ import annotations

# 棋盘规格
BOARD_SIZE = 15
CELL_COUNT = BOARD_SIZE * BOARD_SIZE
WIN_LENGTH = 5  # 连成多少个判胜（freestyle：≥5 即胜）

# 棋子取值
EMPTY = 0
BLACK = 1
WHITE = 2

# 颜色名（协议用）
BLACK_NAME = "black"
WHITE_NAME = "white"

COLOR_TO_NAME = {BLACK: BLACK_NAME, WHITE: WHITE_NAME}
NAME_TO_COLOR = {BLACK_NAME: BLACK, WHITE_NAME: WHITE}

# 棋盘字符（协议 board 字符串用）
CHAR_EMPTY = "."
CHAR_BLACK = "B"
CHAR_WHITE = "W"

COLOR_TO_CHAR = {EMPTY: CHAR_EMPTY, BLACK: CHAR_BLACK, WHITE: CHAR_WHITE}
CHAR_TO_COLOR = {CHAR_EMPTY: EMPTY, CHAR_BLACK: BLACK, CHAR_WHITE: WHITE}

# 四个方向（行增量, 列增量）：横、竖、主对角、副对角
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))

# 网络默认值
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 9527

# 默认时限（主时 + 每步上限 + 读秒）
DEFAULT_MAIN_TIME_MS = 1_800_000      # 每方主时 30 分钟
DEFAULT_MAX_MOVE_TIME_MS = 180_000    # 每步最多思考 3 分钟
DEFAULT_BYO_YOMI_MS = 20_000          # 主时用尽后，每步 20 秒读秒

# 旧时限常量（向后兼容；目前仅旧调用方会用到）
DEFAULT_MOVE_TIME_MS = 5000      # 单步时限
DEFAULT_TOTAL_TIME_MS = 120000   # 每局总时限（0 表示不限）
DEFAULT_GAMES_PER_PAIR = 2       # 循环赛每对选手局数（交换先后手）

PROTOCOL_VERSION = 1
