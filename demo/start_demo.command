#!/bin/zsh
# Double-click to build (first time) and start the TAKA10 attention demo in Docker Desktop.
set -e
cd "$(dirname "$0")"
open -a Docker
echo "Đang chờ Docker Desktop…"
until docker info >/dev/null 2>&1; do sleep 2; done
docker compose -f compose.yaml up -d --build
echo "Đang chờ demo khởi động…"
until curl -fs http://127.0.0.1:8501/_stcore/health >/dev/null 2>&1; do sleep 2; done
open http://127.0.0.1:8501
echo "Demo: http://127.0.0.1:8501 — dừng/chạy lại container 'taka10-attention-demo' trong Docker Desktop."
