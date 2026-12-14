#!/usr/bin/env bash
# restart-and-run.sh JOB CONFIG RUN_ID [KEY=VAL...]: cold-restart the 4 engine containers (same pods, same
# trays), wait for both leaders and the proxy to list the model, then launch the client Job.
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd)
export KUBECONFIG=~/.kube/<kubeconfig>
JOB=$1 CONFIG=$2 RUN=$3
T0=${SINCE:-$(date -u +%Y%m%dT%H%M%SZ)}  # engine starts must be newer than this (run-dir name format)
if [[ -z ${SKIP_RESTART:-} ]]; then  # SKIP_RESTART=1: engines are freshly started already
  echo "$(date -u +%T) restarting engines"
  for p in prefill-0-0 prefill-0-1 decode-0-0 decode-0-1; do  # all but PID 1; retry so a tunnel blip cannot skip a pod
    for t in 1 2 3 4 5; do kubectl --request-timeout=30s exec glm-$p -- bash -c 'kill -TERM -1' && break; sleep 15; done
  done
  sleep 120
fi
for i in $(seq 1 60); do
  up=$(kubectl --request-timeout=60s exec glm53pd-stage -- bash -c '
    cd /mnt/lustre/user-afd/pd-agentx/runs; n=0
    for p in glm-prefill-0-0 '"${DECODE_LEADER:-glm-decode-0-0}"'; do
      [[ $(basename $(readlink $p/latest)) > "'"$T0"'" ]] && grep -aq "Application startup complete" $p/latest/*.log && n=$((n+1))
      grep -aqE "Traceback|NIXL_ERR|OutOfMemory" $p/latest/*.log && echo ERR-$p
    done; echo $n
    curl -s -m 10 http://glm-proxy:18305/v1/models | grep -q glm-5.3 && echo PROXY-OK' 2>/dev/null | tr '\n' ' ')
  [[ $up == *ERR-* ]] && { echo "$(date -u +%T) engine error: $up"; exit 1; }
  [[ $up == *"2 PROXY-OK"* ]] && break
  sleep 30
done
[[ $up == *"2 PROXY-OK"* ]] || { echo "$(date -u +%T) engines not up: $up"; exit 1; }
echo "$(date -u +%T) engines up ($(kubectl get pods -l app=glm53-pd -o 'jsonpath={range .items[*]}{.status.containerStatuses[0].restartCount}{","}{end}'))"
bash "$D/render-agentx-job.sh" "$JOB" "$CONFIG" "$RUN" "${@:4}" > "$D/../k8s/$JOB.yaml"
kubectl apply -f "$D/../k8s/$JOB.yaml" && echo "$(date -u +%T) launched $JOB"
