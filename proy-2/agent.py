import os
import time
import queue
import random
import logging

import grpc

import connect6_pb2 as pb
import connect6_pb2_grpc as pb_grpc

from board import Board
from heuristics import elegir_heuristico
from mcts import mcts_turn
from net import NeuralPolicy


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("agent")

DEADLINE_S = float(os.getenv("MCTS_DEADLINE", "8.5"))

# se carga una sola vez al arrancar
NET = NeuralPolicy()


def casillas_vacias(board):
    vacias = []
    for x, row in enumerate(board):
        for y, cell in enumerate(row.cells):
            if cell == pb.UNKNOWN:
                vacias.append((x, y))
    return vacias


def _jugada_aleatoria_legal(state, n):
    vacias = casillas_vacias(state.board)
    n = min(n, len(vacias))
    return random.sample(vacias, n)


def elegir_jugada(state):
    n = state.stones_required
    board = Board.from_gamestate(state)

    try:
        elegidas = mcts_turn(board, state.my_color, n, deadline_s=DEADLINE_S, net=NET)
    except Exception as e:
        log.warning("MCTS fallo (%s); uso heuristica.", e)
        try:
            elegidas = elegir_heuristico(board, state.my_color, n)
        except Exception as e2:
            log.warning("Heuristica fallo (%s); uso jugada aleatoria legal.", e2)
            elegidas = _jugada_aleatoria_legal(state, n)

    # validacion final de legalidad contra el tablero del servidor
    vistas = set()
    validas = []
    for (fila, col) in elegidas:
        if board.is_legal(fila, col) and (fila, col) not in vistas:
            vistas.add((fila, col))
            validas.append((fila, col))
    while len(validas) < min(n, len(casillas_vacias(state.board))):
        for (fila, col) in _jugada_aleatoria_legal(state, n):
            if (fila, col) not in vistas:
                vistas.add((fila, col))
                validas.append((fila, col))
                break

    return [pb.Point(x=fila, y=col) for (fila, col) in validas[:n]]


def jugar_partida(addr, team_name):
    canal = grpc.insecure_channel(addr)
    stub = pb_grpc.GameServerStub(canal)

    # el stream es bidireccional y cada jugada depende del ultimo estado, asi que
    # los requests se van encolando y un hilo interno de gRPC los consume
    cola_envios = queue.Queue()

    def generador_requests():
        while True:
            accion = cola_envios.get()
            if accion is None:
                return
            yield accion

    respuestas = stub.Play(generador_requests())

    log.info("Registrando equipo: %s", team_name)
    cola_envios.put(pb.PlayerAction(register_team=team_name))

    try:
        for state in respuestas:
            if state.status == pb.GameState.WAITING:
                log.info("Esperando contrincante...")

            elif state.status == pb.GameState.PLAYING:
                if state.is_my_turn:
                    piedras = elegir_jugada(state)
                    cola_envios.put(
                        pb.PlayerAction(move=pb.Move(stones=piedras))
                    )
                    log.info(
                        "Turno (color=%s, requeridas=%d) -> envio %s",
                        pb.PlayerColor.Name(state.my_color),
                        state.stones_required,
                        [(p.x, p.y) for p in piedras],
                    )

            elif state.status == pb.GameState.FINISHED:
                log.info(
                    "Partida finalizada. Ganador=%s Resultado=%s",
                    pb.PlayerColor.Name(state.winner),
                    pb.GameResult.Name(state.result),
                )
                break

    except grpc.RpcError as e:
        log.warning("Stream cerrado por el servidor: %s", e.code())
    finally:
        cola_envios.put(None)
        canal.close()


def main():
    addr = os.getenv("SERVER_ADDR", "servidor:50051")
    team_name = os.getenv("TEAM_NAME", "William Serrano y Eduardo Rojas")

    while True:
        log.info("Conectando a %s como '%s'...", addr, team_name)
        try:
            jugar_partida(addr, team_name)
        except grpc.RpcError as e:
            log.warning("No se pudo conectar/jugar: %s", e)
        log.info("Reconectando en 3 s...")
        time.sleep(3)


if __name__ == "__main__":
    main()
