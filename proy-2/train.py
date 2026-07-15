"""Entrena la red por self-play (REINFORCE). Uso: python train.py --games 40 --iters 5"""

import argparse
import random

import numpy as np
import torch
import torch.nn.functional as F

from board import Board, BLACK, opponent, encode_planes, BOARD_SIZE
from net import PolicyNet, cell_index

NUM_CELLS = BOARD_SIZE * BOARD_SIZE
MAX_TURNS = 60


def _pick_move(model, board, player, rng, greedy=False):
    cand = board.candidates()
    if not cand:
        return None, None, None

    for (x, y) in cand:
        if board.would_win(x, y, player):
            return (x, y), cell_index(x, y), cand
    opp = opponent(player)
    for (x, y) in cand:
        if board.would_win(x, y, opp):
            return (x, y), cell_index(x, y), cand

    planes = torch.from_numpy(encode_planes(board, player, 2)).unsqueeze(0)
    with torch.no_grad():
        logits = model(planes)[0]
    idx = torch.tensor([cell_index(x, y) for (x, y) in cand])
    probs = F.softmax(logits[idx], dim=0).numpy()
    if greedy:
        j = int(probs.argmax())
    else:
        j = rng.choices(range(len(cand)), weights=probs.tolist(), k=1)[0]
    (x, y) = cand[j]
    return (x, y), cell_index(x, y), cand


def self_play_game(model, rng):
    board = Board()
    player = BLACK
    stones_left = 1
    registro = []
    winner = None

    for _ in range(MAX_TURNS * 2):
        planes = encode_planes(board, player, stones_left)
        mv, idx, cand = _pick_move(model, board, player, rng)
        if mv is None:
            break
        registro.append((planes, idx, player))
        x, y = mv
        board.place(x, y, player)
        if board.makes_win(x, y, player):
            winner = player
            break
        if stones_left - 1 == 0:
            player = opponent(player)
            stones_left = 2
        else:
            stones_left -= 1

    return registro, winner


def train(games=30, iters=4, lr=1e-3, out="net_weights.pt", seed=0):
    rng = random.Random(seed)
    torch.manual_seed(seed)

    model = PolicyNet()
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    for it in range(1, iters + 1):
        muestras = []
        ganm = 0
        for _ in range(games):
            registro, winner = self_play_game(model, rng)
            if winner is None:
                r_por_jugador = {BLACK: 0.0, opponent(BLACK): 0.0}
            else:
                ganm += 1
                r_por_jugador = {winner: 1.0, opponent(winner): -1.0}
            for (planes, idx, player) in registro:
                muestras.append((planes, idx, r_por_jugador[player]))

        if not muestras:
            continue

        # REINFORCE: subir log-prob de jugadas de partidas ganadas, bajar las perdidas
        planes_b = torch.from_numpy(np.stack([m[0] for m in muestras]))
        idx_b = torch.tensor([m[1] for m in muestras], dtype=torch.long)
        rew_b = torch.tensor([m[2] for m in muestras], dtype=torch.float)

        logits = model(planes_b)
        logp = F.log_softmax(logits, dim=1)
        logp_a = logp.gather(1, idx_b.unsqueeze(1)).squeeze(1)
        loss = -(rew_b * logp_a).mean()

        opt.zero_grad()
        loss.backward()
        opt.step()

        print(
            f"iter {it}/{iters}  partidas={games}  con_ganador={ganm}  "
            f"muestras={len(muestras)}  loss={loss.item():.4f}"
        )
        torch.save(model.state_dict(), out)

    print(f"Pesos guardados en {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Entrena la politica por self-play.")
    ap.add_argument("--games", type=int, default=30)
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", type=str, default="net_weights.pt")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    train(games=args.games, iters=args.iters, lr=args.lr, out=args.out, seed=args.seed)
