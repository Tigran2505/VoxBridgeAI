#!/usr/bin/env bash
# Run from the extracted project. Checks never launch long polling.
set -euo pipefail
cd -- "$(dirname -- "$0")"
umask 077

case "${1:-help}" in
  init)
    if [[ -e .env.docker || -L .env.docker ]]; then
      echo "Kept existing .env.docker."
    else
      ( set -C; cat .env.docker.example > .env.docker )
      echo "Created private .env.docker. Edit it on the server."
    fi
    ;;
  bench)
    docker build --target test -t voxbridge-local:test .
    docker run --network none --rm voxbridge-local:test python preflight.py --benchmark
    ;;
  telegram)
    [[ -f .env.telegram && ! -L .env.telegram ]] || { echo "Missing .env.telegram"; exit 1; }
    chmod 600 .env.telegram
    grep -Eq '^TELEGRAM_API_ID=[1-9][0-9]{0,9}$' .env.telegram &&
      grep -Eq '^TELEGRAM_API_HASH=[0-9a-fA-F]{32}$' .env.telegram ||
      { echo "Check the Telegram application credentials."; exit 1; }
    if [[ -e compose.override.yaml || -L compose.override.yaml ]]; then
      cmp -s compose.telegram.yaml compose.override.yaml || { echo "Existing override left intact."; exit 1; }
      exec bash server.sh start
    fi
    bash server.sh check
    docker compose -f compose.yaml -f compose.telegram.yaml up -d --wait --wait-timeout 120 telegram-api
    docker compose stop bot
    # Telegram requires a single cloud logout before switching. Cloud login is
    # unavailable for ten minutes afterwards. Do not repeat on ordinary restarts.
    if ! docker compose run --rm --no-deps -T bot python - <<'PY'
import asyncio
from aiogram import Bot
from bot import load_settings
async def move():
    async with Bot(load_settings()[0]) as api:
        if (await api.get_webhook_info()).url or not await api.log_out():
            raise RuntimeError("Cloud logout not confirmed")
try:
    asyncio.run(move())
except Exception as exc:
    raise SystemExit("Telegram migration stopped: " + type(exc).__name__)
PY
    then
      docker compose up -d --no-build bot
      exit 1
    fi
    (set -C; cat compose.telegram.yaml > compose.override.yaml)
    docker compose up -d --no-build --wait --wait-timeout 150 bot
    ;;
  check|services|start)
    [[ -f .env.docker && ! -L .env.docker ]] || { echo "Run bash server.sh init and edit .env.docker first."; exit 1; }
    chmod 600 .env.docker
    docker compose config --quiet
    docker compose build bot
    if [[ -f compose.override.yaml ]] && cmp -s compose.telegram.yaml compose.override.yaml; then
      docker compose up -d --wait --wait-timeout 120 telegram-api
    fi
    if [[ "$1" == services ]]; then
      docker compose run --rm --no-deps -T bot python preflight.py --services
    else
      docker compose run --rm --no-deps -T bot python preflight.py --settings
    fi
    if [[ "$1" == start ]]; then
      docker compose up -d --no-build --wait --wait-timeout 150 bot
      docker compose ps bot
    fi
    ;;
  status) docker compose ps bot ;;
  stop) docker compose stop bot ;;
  *) echo "Usage: bash server.sh {bench|init|check|services|start|telegram|status|stop}"; exit 2 ;;
esac
