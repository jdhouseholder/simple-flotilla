#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."

uv run --locked python -m grpc_tools.protoc \
    -Isimple_flotilla=src/simple_flotilla/protos \
    --python_out=src --grpc_python_out=src \
    src/simple_flotilla/protos/flotilla.proto
