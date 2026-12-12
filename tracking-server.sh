#!/bin/sh
set -eu
mkdir -p .tracking
export MLFLOW_ENABLE_TELEMETRY=false MLFLOW_DISABLE_AGENT_HINT=1
exec "${MLFLOW_BIN:-.venv-macos/tracker/bin/mlflow}" server --host 127.0.0.1 --port 53217 \
  --workers 1 --backend-store-uri sqlite:///.tracking/mlflow.db \
  --artifacts-destination "$PWD/.tracking/artifacts"
