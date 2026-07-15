import math
import time
import random

from board import Board, opponent
from heuristics import score_cell, best_single, mejor_potencial

C_UCB = 1.4
TOPK = 20
MAX_PLAYOUT_PLIES = 16
EVAL_SCALE = 150.0
MIN_VISITS_EXTRACT = 20
DEFAULT_DEADLINE = 8.5


def ordered_candidates(board, player, k=TOPK):
    cand = board.candidates()
    if len(cand) <= k:
        return cand
    cand.sort(key=lambda c: score_cell(board, c[0], c[1], player), reverse=True)
    return cand[:k]


class Node:
    __slots__ = ("board", "player", "stones_left", "terminal",
                 "children", "untried", "N", "W")

    def __init__(self, board, player, stones_left, terminal=False):
        self.board = board
        self.player = player          # a quien le toca la proxima ficha
        self.stones_left = stones_left  # fichas que faltan en el turno actual
        self.terminal = terminal
        self.children = {}
        self.untried = None
        self.N = 0
        self.W = 0.0                  # valor acumulado (perspectiva de la raiz)

    def expand_list(self):
        if self.untried is None:
            self.untried = ordered_candidates(self.board, self.player)
        return self.untried


def _child_after(parent, action):
    x, y = action
    b = parent.board.copy()
    b.place(x, y, parent.player)
    if b.makes_win(x, y, parent.player):
        return Node(b, parent.player, 0, terminal=True)
    if parent.stones_left - 1 == 0:
        return Node(b, opponent(parent.player), 2)   # pasa al rival
    return Node(b, parent.player, parent.stones_left - 1)


def _uct_select(node, root_player):
    # la raiz maximiza el valor; el rival lo minimiza
    log_n = math.log(node.N)
    sign = 1.0 if node.player == root_player else -1.0
    best, best_score = None, -math.inf
    for child in node.children.values():
        q = child.W / child.N
        explore = C_UCB * math.sqrt(log_n / child.N)
        score = sign * q + explore
        if score > best_score:
            best_score, best = score, child
    return best


def _policy_pick(board, player, net, rng):
    cand = board.candidates()
    if not cand:
        return None

    for (x, y) in cand:
        if board.would_win(x, y, player):
            return (x, y)
    opp = opponent(player)
    for (x, y) in cand:
        if board.would_win(x, y, opp):
            return (x, y)

    if net is not None and net.available:
        pesos = net.policy(board, player, cand)
        return rng.choices(cand, weights=pesos, k=1)[0]

    pesos = [max(score_cell(board, x, y, player), 1e-6) for (x, y) in cand]
    return rng.choices(cand, weights=pesos, k=1)[0]


def _heuristic_eval(board, root_player):
    opp = opponent(root_player)
    diff = mejor_potencial(board, root_player) - mejor_potencial(board, opp)
    return math.tanh(diff / EVAL_SCALE)


def _playout(node, root_player, net, rng):
    if node.terminal:
        return 1.0 if node.player == root_player else -1.0

    b = node.board.copy()
    player = node.player
    stones_left = node.stones_left
    for _ in range(MAX_PLAYOUT_PLIES):
        mv = _policy_pick(b, player, net, rng)
        if mv is None:
            return _heuristic_eval(b, root_player)
        x, y = mv
        b.place(x, y, player)
        if b.makes_win(x, y, player):
            return 1.0 if player == root_player else -1.0
        if stones_left - 1 == 0:
            player = opponent(player)
            stones_left = 2
        else:
            stones_left -= 1
    return _heuristic_eval(b, root_player)


def _simulate(root, root_player, net, rng):
    path = [root]
    node = root

    while True:
        if node.terminal:
            break
        untried = node.expand_list()
        if untried:
            action = untried.pop()
            child = _child_after(node, action)
            node.children[action] = child
            path.append(child)
            node = child
            break
        if not node.children:
            break
        node = _uct_select(node, root_player)
        path.append(node)

    value = _playout(node, root_player, net, rng)

    for nd in path:
        nd.N += 1
        nd.W += value


def mcts_turn(board, my_color, stones_required, deadline_s=DEFAULT_DEADLINE, net=None,
              seed=None):
    rng = random.Random(seed)

    if board.num_stones() == 0:
        c = board.grid.shape[0] // 2
        return [(c, c)]

    # si podemos ganar ya, no gastamos tiempo buscando
    for (x, y) in board.candidates():
        if board.would_win(x, y, my_color):
            if stones_required == 1:
                return [(x, y)]
            b2 = board.copy()
            b2.place(x, y, my_color)
            return [(x, y), best_single(b2, my_color)]

    root = Node(board.copy(), my_color, stones_required)
    deadline = time.monotonic() + deadline_s
    while time.monotonic() < deadline:
        _simulate(root, my_color, net, rng)

    # 1a ficha del hijo mas visitado; la 2a por heuristica si su sub-arbol
    # quedo poco explorado. cur sigue el tablero real.
    stones = []
    cur = root.board.copy()
    node = root
    for _ in range(stones_required):
        action, nxt = None, None
        if node is not None and node.children:
            a, ch = max(node.children.items(), key=lambda kv: kv[1].N)
            if ch.N >= MIN_VISITS_EXTRACT:
                action, nxt = a, ch
        if action is None:
            action = best_single(cur, my_color)
        stones.append(action)
        cur.place(action[0], action[1], my_color)
        if cur.makes_win(action[0], action[1], my_color):
            break
        node = nxt

    return stones
