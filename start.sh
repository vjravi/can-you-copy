#!/bin/sh
# Build and start the app, on an NVIDIA GPU if Docker can use one and on the CPU if not.
#   ./start.sh --cpu   do not use the GPU
# Other arguments go to `docker compose up`, for example: ./start.sh --cpu -d
set -eu
cd "$(dirname "$0")"

use_gpu=yes
if [ "${1:-}" = "--cpu" ]; then
    use_gpu=no
    shift
fi

docker compose build

if [ "$use_gpu" = no ]; then
    echo "Starting on the CPU, as asked."
    exec docker compose up "$@"
fi

gpu_error=$(docker run --rm --gpus all --entrypoint nvidia-smi can-you-copy -L 2>&1 >/dev/null) && {
    echo "Starting on the NVIDIA GPU."
    exec docker compose -f compose.yaml -f compose.gpu.yaml up "$@"
}

if command -v nvidia-smi >/dev/null 2>&1; then
    echo "There is an NVIDIA GPU, but Docker cannot use it:" >&2
    echo "$gpu_error" >&2
    echo "Install or repair the NVIDIA Container Toolkit, then run this again:" >&2
    echo "https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html" >&2
fi
echo "Starting on the CPU."
exec docker compose up "$@"
