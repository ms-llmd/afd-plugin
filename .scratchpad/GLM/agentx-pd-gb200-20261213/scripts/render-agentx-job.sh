#!/usr/bin/env bash
# render-agentx-job.sh NAME CONFIG RUN_ID [KEY=VALUE ...]: print the client Job; extra
# KEY=VALUE pairs become env entries (e.g. CONCURRENCY=4 BENCHMARK_DURATION=900).
set -euo pipefail
T=$(dirname "$0")/../k8s/agentx-job.yaml.tmpl
export NAME=$1 CONFIG=$2 RUN_ID=$3; shift 3
export METRICS_DECODE=${METRICS_DECODE:-http://glm-decode-0-0.glm-decode-0:18303}
EXTRA_ENV=""
for kv in "$@"; do
  EXTRA_ENV+="- {name: ${kv%%=*}, value: \"${kv#*=}\"}"$'\n            '
done
export EXTRA_ENV
envsubst '${NAME} ${CONFIG} ${RUN_ID} ${EXTRA_ENV} ${METRICS_DECODE}' < "$T"
