#!/usr/bin/env bash
# watch-job.sh JOB RUN_ID: one line per change of the client Job state, AgentX errors and
# progress (every ~5 min), and the engine pods' restart counts. Exits when the Job ends.
export KUBECONFIG=~/.kube/<kubeconfig>
JOB=$1 RUN=$2 prev="" n=0
while true; do
  st=$(kubectl get job "$JOB" -o 'jsonpath={.status.active}/{.status.succeeded}/{.status.failed}' 2>/dev/null) || { sleep 30; continue; }
  rs=$(kubectl get pods -l app=glm53-pd -o 'jsonpath={range .items[*]}{.status.containerStatuses[0].restartCount}{","}{end}' 2>/dev/null)
  info=$(kubectl exec glm53pd-stage -- bash -c "f=/mnt/lustre/user-afd/pd-agentx/artifacts/$RUN/agentx.log; [ -f \$f ] || { echo nolog; exit 0; }
    e=\$(tr '\r' '\n' < \$f | grep -aciE '_conversation_cache|Traceback|error' ); echo \"errlines=\$e\"
    tr '\r' '\n' < \$f | grep -aE 'run_agentx|Warmup|Profiling|requests|complete|Error|_conversation_cache' | tail -2 | cut -c1-200" 2>/dev/null | tr '\n' ' ')
  cur="job=$st restarts=$rs | $info"
  n=$((n+1))
  if [[ "${cur%%|*}" != "${prev%%|*}" || $((n % 10)) == 0 ]]; then echo "$(date -u +%H:%M:%S) $cur"; fi
  prev=$cur
  [[ $st == /1/ || $st == //1 || $st == /*/1 || $st =~ ^/[0-9]+/$ || $st =~ ^/[0-9]*/[1-9] ]] && { echo "JOB-END $st"; exit 0; }
  sleep 30
done
