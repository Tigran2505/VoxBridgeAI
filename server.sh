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
  check|services|start)
    [[ -f .env.docker && ! -L .env.docker ]] || { echo "Run bash server.sh init and edit .env.docker first."; exit 1; }
    chmod 600 .env.docker
    docker compose config --quiet
    docker compose build bot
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
  *) echo "Usage: bash server.sh {bench|init|check|services|start|status|stop}"; exit 2 ;;
esac
