#!/bin/bash
# profile.sh — drives rocprof over gemm_bench and bandwidth_bench, producing:
#   projects/roofline/results/gemm_timing.csv        (clean timing, no profiler)
#   projects/roofline/results/bandwidth_timing.csv   (clean timing, no profiler)
#   projects/roofline/results/gemm_counters.*        (rocprof --pmc output)
#   projects/roofline/results/bandwidth_counters.*   (rocprof --pmc output)
#
# first run: no profiler for clean timing/GFLOPs
# second run: rocprof for actual HBM bytes moved

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

BUILD_DIR="build"
RESULTS_DIR="projects/roofline/results"
mkdir -p "$RESULTS_DIR"

GEMM_BIN="$BUILD_DIR/projects/roofline/gemm_bench"
BW_BIN="$BUILD_DIR/projects/roofline/bandwidth_bench"

for bin in "$GEMM_BIN" "$BW_BIN"; do
    if [ ! -x "$bin" ]; then
        echo "Error: $bin not found or not executable — build it first with ./scripts/build.sh" >&2
        exit 1
    fi
done

# Detect installed profiler
if command -v rocprofv3 &>/dev/null; then
    ROCPROF=rocprofv3
elif command -v rocprof &>/dev/null; then
    ROCPROF=rocprof
elif command -v rocprofv2 &>/dev/null; then
    ROCPROF=rocprofv2
else
    echo "Error: no rocprof tool found in PATH (tried rocprofv3, rocprof, rocprofv2)." >&2
    exit 1
fi
echo "==> Using profiler: $ROCPROF"

# Pass 1: plain runs, clean timing/GFLOPs

echo "==> Plain timing run: gemm_bench"
"$GEMM_BIN" | tee "$RESULTS_DIR/gemm_timing.csv"

echo "==> Plain timing run: bandwidth_bench"
"$BW_BIN" | tee "$RESULTS_DIR/bandwidth_timing.csv"

# Pass 2: rocprof counter runs for actual HBM bytes moved

COUNTERS="${ROOFLINE_PMC_COUNTERS:-TCC_EA_RDREQ_32B_sum TCC_EA_WRREQ_64B_sum}"
echo "pmc: $COUNTERS" > "$RESULTS_DIR/gemm.pmc.txt"
cp "$RESULTS_DIR/gemm.pmc.txt" "$RESULTS_DIR/bandwidth.pmc.txt"

echo "==> Counter run: gemm_bench (pmc: $COUNTERS)"
if ! "$ROCPROF" --pmc $COUNTERS -o "$RESULTS_DIR/gemm_counters" -- "$GEMM_BIN"; then
    echo "WARNING: rocprof counter run failed for gemm_bench — likely wrong CLI" >&2
    echo "flags/counter names for $ROCPROF on this ROCm version. Check" >&2
    echo "'$ROCPROF --help' and '$ROCPROF --list-counters', then update this script." >&2
fi

echo "==> Counter run: bandwidth_bench (pmc: $COUNTERS)"
if ! "$ROCPROF" --pmc $COUNTERS -o "$RESULTS_DIR/bandwidth_counters" -- "$BW_BIN"; then
    echo "WARNING: rocprof counter run failed for bandwidth_bench — see note above." >&2
fi

echo ""
echo "Done. Raw results in $RESULTS_DIR/."
echo "NOTE: also run ./scripts/peak_specs.sh to get theoretical peak FLOP/s and"
echo "bandwidth for plot_roofline.py."
