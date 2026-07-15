import numpy as np

from board import (
    Board,
    EMPTY,
    BLACK,
    WHITE,
    BOARD_SIZE,
    encode_planes,
    NUM_PLANES,
)
from heuristics import elegir_heuristico, best_single, CENTER


def _tablero_con(fichas, color):
    b = Board()
    for (x, y) in fichas:
        b.place(x, y, color)
    return b


def test_victoria_horizontal():
    b = _tablero_con([(5, 1), (5, 2), (5, 3), (5, 4), (5, 5)], BLACK)
    assert b.would_win(5, 6, BLACK) is True
    assert b.would_win(5, 6, WHITE) is False


def test_victoria_vertical():
    b = _tablero_con([(1, 7), (2, 7), (3, 7), (4, 7), (5, 7)], WHITE)
    assert b.would_win(6, 7, WHITE) is True


def test_victoria_diagonal_principal():
    b = _tablero_con([(2, 2), (3, 3), (4, 4), (5, 5), (6, 6)], BLACK)
    assert b.would_win(7, 7, BLACK) is True


def test_victoria_diagonal_inversa():
    b = _tablero_con([(2, 10), (3, 9), (4, 8), (5, 7), (6, 6)], BLACK)
    assert b.would_win(7, 5, BLACK) is True


def test_cinco_no_es_victoria_pero_seis_y_siete_si():
    b = _tablero_con([(9, 3), (9, 4), (9, 5), (9, 6)], BLACK)
    assert b.would_win(9, 7, BLACK) is False
    b.place(9, 7, BLACK)
    assert b.would_win(9, 8, BLACK) is True
    b.place(9, 8, BLACK)
    assert b.would_win(9, 9, BLACK) is True


def test_victoria_en_medio_de_un_hueco():
    b = _tablero_con([(4, 1), (4, 2), (4, 3), (4, 5), (4, 6), (4, 7)], BLACK)
    assert b.would_win(4, 4, BLACK) is True


def test_legalidad_dentro_y_vacia():
    b = Board()
    assert b.is_legal(0, 0) is True
    assert b.is_legal(18, 18) is True
    b.place(0, 0, BLACK)
    assert b.is_legal(0, 0) is False


def test_legalidad_fuera_de_tablero():
    b = Board()
    assert b.in_bounds(-1, 0) is False
    assert b.in_bounds(0, BOARD_SIZE) is False
    assert b.is_legal(19, 5) is False


def test_candidatas_tablero_vacio_es_el_centro():
    b = Board()
    assert b.candidates() == [(CENTER, CENTER)]


def test_candidatas_son_vecindario_local_y_solo_vacias():
    b = Board()
    b.place(9, 9, BLACK)
    cand = set(b.candidates(distance=2))
    assert (9, 11) in cand
    assert (7, 7) in cand
    assert (9, 9) not in cand
    assert (9, 12) not in cand
    assert len(cand) == 24


class _FakeRow:
    def __init__(self, cells):
        self.cells = cells


class _FakeState:
    def __init__(self, grid):
        self.board = [_FakeRow(list(grid[x])) for x in range(BOARD_SIZE)]


def test_from_gamestate_respeta_ejes():
    g = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
    g[3, 10] = WHITE
    b = Board.from_gamestate(_FakeState(g))
    assert b.grid[3, 10] == WHITE
    assert b.grid[10, 3] == EMPTY


def test_encode_planes_forma_y_contenido():
    b = Board()
    b.place(9, 9, BLACK)
    b.place(9, 10, WHITE)
    planes = encode_planes(b, my_color=BLACK, stones_required=2)
    assert planes.shape == (NUM_PLANES, BOARD_SIZE, BOARD_SIZE)
    assert planes[0][9, 9] == 1.0
    assert planes[1][9, 10] == 1.0
    assert planes[2][0, 0] == 1.0
    assert np.all(planes[3] == 1.0)
    assert np.all(planes[4] == 2.0)


def test_heuristica_toma_la_victoria_inmediata():
    b = _tablero_con([(5, 1), (5, 2), (5, 3), (5, 4), (5, 5)], BLACK)
    (x, y) = best_single(b, BLACK)
    assert b.would_win(x, y, BLACK)


def test_heuristica_bloquea_al_rival():
    b = _tablero_con([(5, 1), (5, 2), (5, 3), (5, 4), (5, 5)], WHITE)
    (x, y) = best_single(b, BLACK)
    assert b.would_win(x, y, WHITE)


def test_turno_de_dos_fichas_distintas_y_legales():
    b = Board()
    b.place(9, 9, BLACK)
    b.place(9, 10, WHITE)
    jugada = elegir_heuristico(b, BLACK, stones_required=2)
    assert len(jugada) == 2
    assert jugada[0] != jugada[1]
    for (x, y) in jugada:
        assert b.is_legal(x, y)


def test_primer_turno_una_ficha_en_tablero_vacio_es_centro():
    b = Board()
    jugada = elegir_heuristico(b, BLACK, stones_required=1)
    assert jugada == [(CENTER, CENTER)]
