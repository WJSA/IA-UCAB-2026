#!/usr/bin/env bash
# Genera los stubs gRPC para correr agent.py fuera de Docker.
set -euo pipefail

python -m grpc_tools.protoc \
    -I proto \
    --python_out=. \
    --grpc_python_out=. \
    proto/connect6.proto
