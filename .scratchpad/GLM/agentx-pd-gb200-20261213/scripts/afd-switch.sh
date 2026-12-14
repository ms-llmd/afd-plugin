#!/usr/bin/env bash
# afd-switch.sh [JOB_TO_WAIT]: after JOB_TO_WAIT succeeds, switch the 4 trays to AFD P/D
# (prefill unchanged, decode pods -> LAYOUT 0A4F,4A0F), wait for the engines, run gates 2-7 + coherence.
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); K=$D/../k8s; REPO=$(cd "$D/../../../.." && pwd)
export KUBECONFIG=~/.kube/<kubeconfig>
if [[ -n ${1:-} ]]; then
  while true; do
    st=$(kubectl get job "$1" -o 'jsonpath={.status.succeeded}/{.status.failed}' 2>/dev/null) || { sleep 60; continue; }
    [[ $st == 1/* ]] && { echo "$(date -u +%T) $1 succeeded"; break; }
    [[ $st == */1 ]] && { echo "$(date -u +%T) $1 FAILED"; exit 1; }
    sleep 60
  done
fi
cd "$REPO"
kubectl create configmap glm53pd-recipe --from-file=recipe.sh=$K/recipe-wrapper-afd.sh \
  --from-file=multipod_pd_afd_fp8.sh=recipe/gpu/DeepEPM2NAFDConnector/glm_5_3/prefill_decode_disaggregation/multipod_pd_afd_fp8.sh \
  --from-file=pd_multipod.sh=recipe/gpu/common/pd_multipod.sh --from-file=afd_colocation.sh=recipe/gpu/common/afd_colocation.sh \
  --dry-run=client -o yaml > $K/configmap-afd.yaml && kubectl apply -f $K/configmap-afd.yaml || exit 1
for i in $(seq 1 30); do n=0
  for p in prefill-0-0 prefill-0-1 decode-0-0 decode-0-1; do
    [[ $(kubectl exec glm-$p -- grep -c LAYOUT /recipe/recipe.sh 2>/dev/null) -ge 1 ]] && n=$((n+1)); done
  [[ $n == 4 ]] && break; sleep 10; done
echo "$(date -u +%T) AFD ConfigMap on $n/4 engine pods"
kubectl set env deploy/glm-proxy DECODE_HOSTS=glm-decode-0-1.glm-decode-0 > /dev/null
for p in prefill-0-0 prefill-0-1 decode-0-0 decode-0-1; do kubectl exec glm-$p -- kill -TERM 1; done
echo "$(date -u +%T) engines restarted as AFD P/D"
sleep 150
for i in $(seq 1 80); do
  s=$(kubectl exec glm53pd-stage -- bash -c '
    cd /mnt/lustre/user-afd/pd-agentx/runs
    for p in glm-prefill-0-0 glm-decode-0-1 glm-decode-0-0; do
      f=$(ls $p/latest/*.log 2>/dev/null | head -1); [ -n "$f" ] || { echo "$p:nolog"; continue; }
      grep -aqE "Traceback|NIXL_ERR|OutOfMemory|out of memory" $f && echo "$p:ERR"
      grep -aq "Application startup complete" $f && echo "$p:UP"
    done
    curl -s -m 10 http://glm-proxy:18305/v1/models | grep -q glm-5.3 && echo PROXY-OK' 2>/dev/null | tr '\n' ' ')
  [[ $s == *ERR* ]] && { echo "$(date -u +%T) error: $s"; exit 1; }
  [[ $s == *prefill-0-0:UP* && $s == *decode-0-1:UP* && $s == *PROXY-OK* ]] && break
  sleep 30
done
echo "$(date -u +%T) state: $s"
[[ $s == *decode-0-1:UP* && $s == *PROXY-OK* ]] || exit 1
kubectl exec glm53pd-stage -- bash -c 'mkdir -p /mnt/lustre/user-afd/pd-agentx/gates-afd && cd /mnt/lustre/user-afd/pd-agentx/gates-afd && GATE_DECODE=http://glm-decode-0-1.glm-decode-0:18000 HF_HUB_OFFLINE=1 HF_HOME=/mnt/lustre/user-afd/hf python3 /mnt/lustre/user-afd/pd-agentx/scripts/gates.py . 2>&1 | grep -vi warn | cut -c1-400'
