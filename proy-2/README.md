# Connect6 — Intelligent game-playing agent

A Python agent that plays **Connect6** on the "Connect6 Arena" platform (gRPC). The core
algorithm is **Monte Carlo Tree Search (MCTS)** with a UCB1 selection policy. Crucially, the
simulation (playout) stage is **not random**: candidate moves are proposed by a small
**deep neural network trained by reinforcement learning (self-play)**, on top of hand-written
Connect6 strategy (openings, and win/block-in-one detection).

**Authors:** William Serrano and Eduardo Rojas — UCAB, Artificial Intelligence: Machine Learning.

`MCTS (UCB1) · PyTorch · gRPC · Docker · NumPy · pytest`

## How it works

MCTS runs the classic loop — **Selection (UCB1) → Expansion → Simulation (network-guided) →
Backpropagation** — and decomposes each 2-stone Connect6 turn into two single-stone
decisions, with a time cutoff (~8.5 s per move; the server limit is 10 s). The policy network
is a small CNN over the 361 board cells; if its weights are missing it degrades gracefully to
the heuristic policy.

## Components

| File | Role |
|---|---|
| `board.py` | 19×19 board (NumPy): legality, six-in-a-row detection, neighborhood pruning, network input planes |
| `heuristics.py` | Connect6 strategy: openings, win/block, threat scoring |
| `mcts.py` | MCTS: selection (UCB1), expansion, network-guided simulation, backpropagation, time cutoff |
| `net.py` | Policy network (small CNN) over the 361 cells; loads `net_weights.pt` |
| `train.py` | Reinforcement learning (self-play, REINFORCE); produces `net_weights.pt` |
| `agent.py` | gRPC client: registration, game loop, reconnection, move-legality validation |
| `test_board.py` | Unit tests (pytest): win, legality, candidate generation |
| `proto/connect6.proto` | gRPC contract of the platform |

## Running (Docker, recommended)

Requires Docker and Docker Compose.

```bash
docker compose up --build          # arena server + test (random) opponent + our agent
# open http://localhost:8080, pick a mode in the lobby, start the match
docker compose logs -f mi-ia       # follow the agent's logs
docker compose down                # stop everything
```

> Note (Windows / Intel Mac): the arena server image is published for arm64 only, so on
> amd64 it runs under emulation — the compose file pins `platform: linux/arm64` for that
> service.

## Training the network (optional)

Weights ship pre-trained in `net_weights.pt`. To retrain / improve:

```bash
docker compose run --rm mi-ia python train.py --games 40 --iters 6
```

More games/iterations → stronger policy, more time. The resulting `net_weights.pt` is loaded
automatically when playing.

## Tests

```bash
docker compose run --rm mi-ia python -m pytest -q
# or locally, with numpy installed:
python -m pytest -q
```

## Configuration

| Variable | Meaning |
|---|---|
| `TEAM_NAME` | Team name (set in `docker-compose.yml`, service `mi-ia`) |
| `SERVER_ADDR` | gRPC server address (default `servidor:50051`) |
| `MCTS_DEADLINE` | Search seconds per move (default 8.5; server limit is 10 s) |
