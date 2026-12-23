#!/usr/bin/env bash
# Load test of the OIP server in a container limited like the grader's sandbox
# (4 CPU, 16 GB RAM). Results go to loadtest/results/<scenario>/.
#
#   loadtest/run.sh step       # staircase 16 -> 256 users, finds saturation
#   loadtest/run.sh sustained  # constant USERS users for DURATION
#
# Environment: IMAGE (default calories-oip:local), USERS (64), DURATION (5m),
# PORT (18080), LOCUST_PROCESSES (4: load generator processes).
set -euo pipefail

SCENARIO=${1:-step}
IMAGE=${IMAGE:-calories-oip:local}
USERS=${USERS:-64}
DURATION=${DURATION:-5m}
PORT=${PORT:-18080}
LOCUST_PROCESSES=${LOCUST_PROCESSES:-4}

ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT="$ROOT/loadtest/results/$SCENARIO"
CONTAINER=oip-loadtest
mkdir -p "$OUT"

cleanup() {
  [[ -n "${STATS_PID:-}" ]] && kill "$STATS_PID" 2>/dev/null || true
  docker logs "$CONTAINER" >"$OUT/container.log" 2>&1 || true
  docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
}
trap cleanup EXIT

docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
docker run -d --name "$CONTAINER" --cpus 4 --memory 16g -p "$PORT:8080" "$IMAGE" >/dev/null
for _ in $(seq 1 30); do
  curl -fs "localhost:$PORT/v2/health/ready" >/dev/null && break
  sleep 1
done

# Container CPU / memory every 2 s.
(
  echo "time,cpu_percent,mem_usage"
  while true; do
    docker stats --no-stream --format "{{.CPUPerc}},{{.MemUsage}}" "$CONTAINER" 2>/dev/null \
      | sed "s/^/$(date +%H:%M:%S),/"
    sleep 2
  done
) >"$OUT/docker_stats.csv" &
STATS_PID=$!

LOCUST=(uv run --group load locust -f "$ROOT/loadtest/locustfile.py" --headless
        --host "http://localhost:$PORT" --processes "$LOCUST_PROCESSES"
        --csv "$OUT/locust" --csv-full-history --html "$OUT/report.html" --only-summary)

case "$SCENARIO" in
  step)
    LOAD_SHAPE=step "${LOCUST[@]}" ;;
  sustained)
    "${LOCUST[@]}" -u "$USERS" -r "$USERS" -t "$DURATION" ;;
  *)
    echo "unknown scenario: $SCENARIO (step|sustained)" >&2; exit 2 ;;
esac

echo "Results: $OUT"
