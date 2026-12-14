#!/usr/bin/env bash
# after-job.sh JOB then-args...: wait until JOB ends; on success run restart-and-run.sh with the args.
export KUBECONFIG=~/.kube/<kubeconfig>
JOB=$1; shift
while true; do
  st=$(kubectl get job "$JOB" -o 'jsonpath={.status.succeeded}/{.status.failed}' 2>/dev/null) || { sleep 60; continue; }
  [[ $st == 1/* ]] && { echo "$(date -u +%T) $JOB succeeded"; break; }
  [[ $st == */1 ]] && { echo "$(date -u +%T) $JOB FAILED"; exit 1; }
  sleep 60
done
bash "$(dirname "$0")/restart-and-run.sh" "$@"
