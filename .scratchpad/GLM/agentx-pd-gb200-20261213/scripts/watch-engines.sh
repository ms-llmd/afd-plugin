#!/usr/bin/env bash
# Emit one line per change: pod phases/restarts and, per engine pod, the newest log's state
# (startup complete / KV cache size / errors). Exits when both leaders are up, or on an error.
export KUBECONFIG=~/.kube/<kubeconfig>
prev=""
while true; do
  pods=$(kubectl get pods -l app=glm53-pd -o 'custom-columns=N:.metadata.name,S:.status.phase,R:.status.containerStatuses[0].restartCount' --no-headers 2>/dev/null) || { sleep 30; continue; }
  logs=$(kubectl exec glm53pd-stage -- bash -c '
    cd /mnt/lustre/user-afd/pd-agentx/runs || exit 0
    for p in glm-*; do
      f=$(ls $p/latest/*.log 2>/dev/null | head -1); [ -n "$f" ] || continue
      s=$(grep -aoE "Application startup complete|GPU KV cache size: [0-9,]+ tokens|ValueError: [^(]{0,80}|RuntimeError: .{0,80}|Error: .{0,60}" $f | sort -u | tr "\n" "|")
      echo "$p $(basename $(readlink -f $p/latest)) ${s:-loading}"
    done' 2>/dev/null) || { sleep 30; continue; }
  cur="$(echo "$pods" | tr -s ' ' | tr '\n' ';') || $(echo "$logs" | tr '\n' ';')"
  [[ "$cur" != "$prev" ]] && { echo "$(date -u +%H:%M:%S) $cur"; prev=$cur; }
  up=$(echo "$logs" | grep -E "glm-(prefill|decode)-0-0 " | grep -c "startup complete")
  [[ $up == 2 ]] && { echo BOTH-LEADERS-UP; exit 0; }
  echo "$logs" | grep -qE "ValueError|RuntimeError" && { echo ERROR-SEEN; exit 1; }
  sleep 30
done
