FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# genera los stubs gRPC desde el contrato
COPY proto/ ./proto/
RUN python -m grpc_tools.protoc \
        -I proto \
        --python_out=. \
        --grpc_python_out=. \
        proto/connect6.proto

COPY agent.py board.py heuristics.py mcts.py net.py ./
COPY net_weights.pt* ./

ENV SERVER_ADDR=servidor:50051
ENV TEAM_NAME="William Serrano y Eduardo Rojas"

CMD ["python", "-u", "agent.py"]
