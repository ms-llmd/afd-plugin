#!/usr/bin/env bash
# AFD P/D on the same 4 trays as the native run: the prefill StatefulSet pods run ROLE=prefill
# of the AFD recipe (the same command as the native prefill); the decode StatefulSet's two pods
# become the AFD decode LAYOUT=0A4F,4A0F (pod 0 = 4 FFN ranks + rendezvous, pod 1 = 4 Attention
# ranks, the decode endpoint on 18000). Cluster environment as in recipe-wrapper.sh.
export UCX_NET_DEVICES=${UCX_NET_DEVICES:-mlx5_0:1,mlx5_1:1,mlx5_3:1,mlx5_4:1}
L=/mnt/lustre/user-afd/pd-agentx
case $(hostname) in
  glm-decode-0-*)
    S=glm-decode-0
    export ROLE=afd LAYOUT=${LAYOUT:-0A4F,4A0F} FFN_HEAD_HOST=$S-0.$S ATTN_HEAD_HOST=$S-1.$S
    export PYTHONPATH=$L/afd-site${PYTHONPATH:+:$PYTHONPATH}
    export AFDEP_CACHE_DIR=$L/jit/afdep EP_JIT_CACHE_DIR=$L/jit/deep_ep
    mkdir -p "$AFDEP_CACHE_DIR" "$EP_JIT_CACHE_DIR"
    NCCL=$(python3 -c 'import nvidia.nccl; print(list(nvidia.nccl.__path__)[0])' 2> /dev/null || true)
    [[ -z $NCCL ]] || export AFDEP_NCCL_ROOT=$NCCL LD_LIBRARY_PATH=$NCCL/lib:${LD_LIBRARY_PATH:-}
    unset LEADER_HOST ;;
esac
exec bash /recipe/multipod_pd_afd_fp8.sh "$@"
