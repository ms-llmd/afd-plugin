#!/usr/bin/env bash
# Cluster environment for the unchanged recipe (mounted next to it as multipod_pd_fp8.sh).
# The GB200 trays expose four active 400G InfiniBand ports (mlx5_0/1/3/4) and an Ethernet NIC
# (mlx5_2) that has no RoCE GID inside the pod; UCX failing to open mlx5_2 aborts NIXL backend
# creation (NIXL_ERR_BACKEND), so restrict UCX to the InfiniBand ports.
export UCX_NET_DEVICES=${UCX_NET_DEVICES:-mlx5_0:1,mlx5_1:1,mlx5_3:1,mlx5_4:1}
exec bash /recipe/multipod_pd_fp8.sh "$@"
