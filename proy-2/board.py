import numpy as np

BOARD_SIZE = 19
WIN_LEN = 6
EMPTY, BLACK, WHITE = 0, 1, 2

# horizontal, vertical, diagonal, anti-diagonal
DIRECTIONS = [(1, 0), (0, 1), (1, 1), (1, -1)]


def opponent(color):
    return WHITE if color == BLACK else BLACK


class Board:
    def __init__(self, grid=None):
        self.grid = (
            np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8) if grid is None else grid
        )

    @classmethod
    def from_gamestate(cls, state):
        # state.board[x].cells[y]  ->  grid[x, y]  (x = fila, y = columna)
        grid = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
        for x, row in enumerate(state.board):
            for y, cell in enumerate(row.cells):
                grid[x, y] = cell
        return cls(grid)

    def copy(self):
        return Board(self.grid.copy())

    def in_bounds(self, x, y):
        return 0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE

    def is_empty(self, x, y):
        return bool(self.in_bounds(x, y) and self.grid[x, y] == EMPTY)

    def is_legal(self, x, y):
        return self.is_empty(x, y)

    def place(self, x, y, color):
        self.grid[x, y] = color

    def num_stones(self):
        return int(np.count_nonzero(self.grid))

    def _run_length(self, x, y, dx, dy, color):
        cnt = 0
        i, j = x + dx, y + dy
        while self.in_bounds(i, j) and self.grid[i, j] == color:
            cnt += 1
            i += dx
            j += dy
        return cnt

    def makes_win(self, x, y, color):
        for dx, dy in DIRECTIONS:
            total = 1
            total += self._run_length(x, y, dx, dy, color)
            total += self._run_length(x, y, -dx, -dy, color)
            if total >= WIN_LEN:
                return True
        return False

    def would_win(self, x, y, color):
        if not self.is_empty(x, y):
            return False
        self.grid[x, y] = color
        won = self.makes_win(x, y, color)
        self.grid[x, y] = EMPTY
        return won

    def candidates(self, distance=2):
        # casillas vacias a distancia Chebyshev <= distance de alguna ficha;
        # centro si el tablero esta vacio
        if self.num_stones() == 0:
            c = BOARD_SIZE // 2
            return [(c, c)]

        cand = set()
        for x, y in np.argwhere(self.grid != EMPTY):
            for dx in range(-distance, distance + 1):
                for dy in range(-distance, distance + 1):
                    i, j = int(x) + dx, int(y) + dy
                    if self.in_bounds(i, j) and self.grid[i, j] == EMPTY:
                        cand.add((i, j))
        return list(cand)


NUM_PLANES = 5


def encode_planes(board, my_color, stones_required):
    # planos: propias, rival, vacias, color a mover, fichas requeridas
    opp = opponent(my_color)
    planes = np.zeros((NUM_PLANES, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
    planes[0] = (board.grid == my_color)
    planes[1] = (board.grid == opp)
    planes[2] = (board.grid == EMPTY)
    planes[3] = 1.0 if my_color == BLACK else 0.0
    planes[4] = float(stones_required)
    return planes
