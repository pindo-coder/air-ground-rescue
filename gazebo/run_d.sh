#!/usr/bin/env bash
set -euo pipefail

bundle_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export GZ_SIM_SYSTEM_PLUGIN_PATH="${bundle_dir}${GZ_SIM_SYSTEM_PLUGIN_PATH:+:${GZ_SIM_SYSTEM_PLUGIN_PATH}}"
export GZ_SIM_RESOURCE_PATH="${bundle_dir}${GZ_SIM_RESOURCE_PATH:+:${GZ_SIM_RESOURCE_PATH}}"
wsl_display=/mnt/wslg/.X11-unix/X0
if [[ -S "$wsl_display" ]]; then
    export DISPLAY="${DISPLAY:-:0}"
    export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}"
    d3d12_core=/usr/lib/wsl/lib/libd3d12core.so
    if [[ -e /dev/dxg && -r "$d3d12_core" ]]; then
        # Use WSLg's hardware renderer even when the caller has a software override.
        unset LIBGL_ALWAYS_SOFTWARE LIBGL_ALWAYS_INDIRECT MESA_LOADER_DRIVER_OVERRIDE
        export GALLIUM_DRIVER=d3d12
        if [[ -x /usr/lib/wsl/lib/nvidia-smi ]]; then
            export MESA_D3D12_DEFAULT_ADAPTER_NAME="${MESA_D3D12_DEFAULT_ADAPTER_NAME:-NVIDIA}"
        fi
        # Keep the WSL graphics runtime loaded while Ogre releases its sensors.
        export LD_PRELOAD="$d3d12_core${LD_PRELOAD:+:$LD_PRELOAD}"
    fi
fi

world="${GZ_WORLD_SDF:-}"
if [[ -z "$world" ]]; then
    if [[ -f "$bundle_dir/search_d.sdf" ]]; then
        world="$bundle_dir/search_d.sdf"
    else
        shopt -s nullglob
        sdfs=("$bundle_dir"/search_*.sdf)
        shopt -u nullglob
        world="${sdfs[0]:-$bundle_dir/search_d.sdf}"
    fi
fi
if [[ $# -ne 0 || ! -S "$wsl_display" ]]; then
    exec gz sim -r "$world" "$@"
fi

# A second D instance can exhaust WSLg's graphics allocations. Hold the lock
# until both processes have exited, including after a renderer crash.
exec 9>"$bundle_dir/.launch.lock"
if ! flock -n 9; then
    exit 0
fi

children=()
cleanup() {
    if (( ${#children[@]} == 0 )); then
        return
    fi
    kill -TERM "${children[@]}" 2>/dev/null || true
    for _ in {1..60}; do
        if [[ -z "$(jobs -pr)" ]]; then
            break
        fi
        sleep 0.1
    done
    kill -KILL "${children[@]}" 2>/dev/null || true
    wait "${children[@]}" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP

gz sim -s -r "$world" &
children+=("$!")
gz sim -g --render-engine-gui ogre2 "$world" &
children+=("$!")
wait -n "${children[@]}"
