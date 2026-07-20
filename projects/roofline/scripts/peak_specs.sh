#!/bin/bash
# peak_specs.sh
# theoretical peak FP32 FLOP/s and peak HBM bandwidth for the GPU, derived from rocminfo/rocm-smi.
# Printed in a form plot_roofline.py can consume directly:
#   PEAK_FLOPS_GFLOPS=<value>
#   PEAK_BW_GBPS=<value>
#
# - rocminfo/rocm-smi's text output format varies across ROCm versions and GPU generations,
# - HBM bus width isn't reported by either tool at all
# - Every input below can be overridden manually if auto-detection gets it wrong on this box, e.g.:
#   CU_COUNT=104 CLOCK_MHZ=1700 MEM_CLOCK_MHZ=1600 BUS_WIDTH_BITS=4096 ./peak_specs.sh
#
# If the card's real peak bandwidth is known (e.g. MI300X = 5300 GB/s per AMD's datasheet),
# skip the derivation entirely:
#   PEAK_BW_GBPS=5300 ./peak_specs.sh

set -euo pipefail

# --- FP32 peak: CU_count * 64 FP32 lanes/CU * 2 FLOPs/FMA * clock_Hz --------
# Skipped entirely if PEAK_FLOPS_GFLOPS is already supplied directly.

if [ -z "${PEAK_FLOPS_GFLOPS:-}" ]; then
    if [ -z "${CU_COUNT:-}" ] || [ -z "${CLOCK_MHZ:-}" ]; then
        if ! command -v rocminfo &>/dev/null; then
            echo "Error: rocminfo not found, and CU_COUNT/CLOCK_MHZ not set manually." >&2
            exit 1
        fi

        # - Walks rocminfo's per-agent blocks
        # - Remembers whether the block declared a GPU
        # - Grabs the Compute Unit / Max Clock Freq fields from that block
        read -r AUTO_CU AUTO_CLOCK < <(rocminfo | awk '
            /^Agent [0-9]+/          { if (is_gpu && cu != "" && clk != "") { print cu, clk; exit }
                                        is_gpu=0; cu=""; clk="" }
            /Device Type:/ && /GPU/  { is_gpu=1 }
            /Compute Unit:/         { cu=$NF }
            /Max Clock Freq/        { clk=$NF }
            END                      { if (is_gpu && cu != "" && clk != "") print cu, clk }
        ' || true)

        CU_COUNT="${CU_COUNT:-${AUTO_CU:-}}"
        CLOCK_MHZ="${CLOCK_MHZ:-${AUTO_CLOCK:-}}"
    fi

    if [ -z "${CU_COUNT:-}" ] || [ -z "${CLOCK_MHZ:-}" ]; then
        echo "Error: could not determine CU_COUNT/CLOCK_MHZ from rocminfo." >&2
        echo "Set them manually, e.g.: CU_COUNT=104 CLOCK_MHZ=1700 $0" >&2
        exit 1
    fi

    echo "==> FLOP/s inputs used: CU_COUNT=${CU_COUNT} CLOCK_MHZ=${CLOCK_MHZ}" >&2
    PEAK_FLOPS_GFLOPS=$(awk -v cu="$CU_COUNT" -v clk="$CLOCK_MHZ" \
        'BEGIN { printf "%.1f", cu * 64 * 2 * clk * 1e6 / 1e9 }')
else
    echo "==> PEAK_FLOPS_GFLOPS supplied directly, skipping rocminfo derivation" >&2
fi

# HBM bandwidth: mem_clock_Hz * bus_width_bytes * 2 (DDR)
# Skipped entirely if PEAK_BW_GBPS is already supplied directly

if [ -z "${PEAK_BW_GBPS:-}" ]; then
    if [ -z "${MEM_CLOCK_MHZ:-}" ]; then
        AUTO_MEM_CLOCK=""
        if command -v rocm-smi &>/dev/null; then
            AUTO_MEM_CLOCK=$(rocm-smi --showclocks 2>/dev/null \
                | grep -i mclk | grep -oP '\d+(?=Mhz)' | head -1 || true)
        elif command -v amd-smi &>/dev/null; then
            # amd-smi's layout differs by ROCm version; this is best-effort.
            # Prefer setting MEM_CLOCK_MHZ manually if this doesn't match.
            AUTO_MEM_CLOCK=$(amd-smi metric --clock 2>/dev/null \
                | grep -i mem | grep -oP '\d+(?=\s*[Mm][Hh][Zz])' | head -1 || true)
        fi
        MEM_CLOCK_MHZ="${MEM_CLOCK_MHZ:-$AUTO_MEM_CLOCK}"
    fi

    if [ -z "${MEM_CLOCK_MHZ:-}" ]; then
        echo "Error: could not determine MEM_CLOCK_MHZ from rocm-smi/amd-smi." >&2
        echo "Set it manually, e.g.: MEM_CLOCK_MHZ=1600 $0" >&2
        exit 1
    fi

    if [ -z "${BUS_WIDTH_BITS:-}" ]; then
        echo "Error: BUS_WIDTH_BITS is not set. Neither rocminfo nor rocm-smi reports HBM" >&2
        echo "bus width — look it up on this card's datasheet and pass it explicitly:" >&2
        echo "  BUS_WIDTH_BITS=4096 $0" >&2
        echo "(known values: MI210/MI250X per-GCD ~= 4096, MI300X ~= 8192 — confirm for your card)" >&2
        exit 1
    fi

    echo "==> Bandwidth inputs used: MEM_CLOCK_MHZ=${MEM_CLOCK_MHZ} BUS_WIDTH_BITS=${BUS_WIDTH_BITS}" >&2
    PEAK_BW_GBPS=$(awk -v mclk="$MEM_CLOCK_MHZ" -v bits="$BUS_WIDTH_BITS" \
        'BEGIN { printf "%.1f", mclk * 1e6 * (bits / 8) * 2 / 1e9 }')
else
    echo "==> PEAK_BW_GBPS supplied directly, skipping rocm-smi derivation" >&2
fi

echo "PEAK_FLOPS_GFLOPS=${PEAK_FLOPS_GFLOPS}"
echo "PEAK_BW_GBPS=${PEAK_BW_GBPS}"
