import numpy as np

from board import (
    Board,
    EMPTY,
    BLACK,
    WHITE,
    WIN_LEN,
    BOARD_SIZE,
    DIRECTIONS,
    opponent,
)

CENTER = BOARD_SIZE // 2

W_OFENSA = 1.0
W_DEFENSA = 0.9
GANA_YA = 1_000_000


def _line_potential(board, x, y, color):
    total = 0
    for dx, dy in DIRECTIONS:
        a = board._run_length(x, y, dx, dy, color)
        b = board._run_length(x, y, -dx, -dy, color)
        length = 1 + a + b

        if length >= WIN_LEN:
            total += GANA_YA
            continue

        ax, ay = x + dx * (a + 1), y + dy * (a + 1)
        bx, by = x - dx * (b + 1), y - dy * (b + 1)
        open_ends = 0
        if board.is_empty(ax, ay):
            open_ends += 1
        if board.is_empty(bx, by):
            open_ends += 1

        total += (length ** 2) * (1 + open_ends)
    return total


def mejor_potencial(board, player):
    cand = board.candidates()
    if not cand:
        return 0.0
    return max(_line_potential(board, x, y, player) for (x, y) in cand)


def score_cell(board, x, y, my_color):
    opp = opponent(my_color)
    return (
        W_OFENSA * _line_potential(board, x, y, my_color)
        + W_DEFENSA * _line_potential(board, x, y, opp)
    )


def best_single(board, my_color, cand=None):
    if board.num_stones() == 0:
        return (CENTER, CENTER)

    if cand is None:
        cand = board.candidates()

    # ganar
    for (x, y) in cand:
        if board.would_win(x, y, my_color):
            return (x, y)

    # bloquear
    opp = opponent(my_color)
    for (x, y) in cand:
        if board.would_win(x, y, opp):
            return (x, y)

    # mejor puntaje
    return max(cand, key=lambda c: score_cell(board, c[0], c[1], my_color))


def elegir_heuristico(board, my_color, stones_required):
    # el turno de 2 fichas se decide en 2 pasos de 1 ficha sobre el tablero
    # actualizado, lo que garantiza la 2a legal y distinta de la 1a
    work = board.copy()
    moves = []
    for _ in range(stones_required):
        mv = best_single(work, my_color)
        moves.append(mv)
        work.place(mv[0], mv[1], my_color)
    return moves


def candidatas(board, my_color=None):
    return board.candidates()


def politica(board, my_color, stones_required=2):
    cand = candidatas(board, my_color)
    if not cand:
        return []

    scores = np.array(
        [score_cell(board, x, y, my_color) for (x, y) in cand], dtype=np.float64
    )
    scores -= scores.max()
    escala = scores.std() + 1e-9
    pesos = np.exp(scores / escala)
    probs = pesos / pesos.sum()
    return list(zip(cand, probs.tolist()))
