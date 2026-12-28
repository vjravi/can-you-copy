#!/bin/sh
# Build and start the app, on an NVIDIA GPU if Docker can use one and on the CPU if not.
#   ./start.sh --cpu   do not use the GPU
# Other arguments go to `docker compose up`, for example: ./start.sh --cpu -d
# The choice is kept in compose.override.yaml, so `docker compose up` repeats it.
set -eu
cd "$(dirname "$0")"

override=compose.override.yaml
mark="# Written by start.sh"
ours() { [ ! -e "$override" ] || grep -q "^$mark" "$override"; }

start_on_cpu() {
    if ours; then rm -f "$override"; fi
    echo "Starting on the CPU."
    CYC_ACCEL=cpu exec docker compose up "$@"
}

if [ "${1:-}" = "--cpu" ]; then
    shift
    docker compose build
    start_on_cpu "$@"
fi

docker compose build

if gpu=$(docker run --rm --gpus all --entrypoint nvidia-smi can-you-copy -L 2>&1); then
    echo "Starting on the GPU: $gpu"
    if ours; then
        { echo "$mark"; cat compose.gpu.yaml; } >"$override"
        exec docker compose up "$@"
    fi
    exec docker compose -f compose.yaml -f compose.gpu.yaml -f "$override" up "$@"
fi

if command -v nvidia-smi >/dev/null 2>&1 || [ -e /proc/driver/nvidia/version ] ||
    lspci 2>/dev/null | grep -qi nvidia; then
    {
        echo
        echo "This computer has an NVIDIA GPU, but Docker cannot use it. Docker said:"
        echo "  $gpu"
        if [ "$(uname -s)" = Linux ] && docker info 2>/dev/null | grep -q "Operating System: Docker Desktop"; then
            echo "Docker Desktop for Linux has no GPU support. Use Docker Engine instead:"
            echo "  https://docs.docker.com/engine/install/"
        else
            echo "Install the NVIDIA Container Toolkit, including the step that configures Docker:"
            echo "  https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html"
        fi
        echo "Then run ./start.sh again."
        echo
    } >&2
fi
start_on_cpu "$@"
