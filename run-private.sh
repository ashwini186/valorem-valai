#!/usr/bin/env bash
set -euo pipefail

cd /home/ashwini/apps/valai

while IFS='=' read -r key value; do
    [ -z "$key" ] && continue
    case "$key" in
        \#*) continue ;;
    esac
    export "$key=$value"
done < /home/ashwini/apps/valai/valai.env

exec /home/ashwini/apps/valai/venv/bin/uvicorn \
    api_server:app \
    --host 127.0.0.1 \
    --port 8000 \
    --workers 1
