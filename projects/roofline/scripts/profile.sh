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
#
# FETCH_SIZE / WRITE_SIZE are rocprofv3's built-in derived metrics for total
# KB read/written "with all extra fetches and any cache or memory effects
# taken into account" (confirmed via `rocprofv3 -L` on gfx942/MI300X) — this
# is exactly the measured-bytes number the roofline analysis wants, and it
# already accounts for cache reuse so we don't have to blend the underlying
# TCC_EA0_RDREQ*/TCC_EA0_WRREQ* 32B/64B-granularity counters ourselves.
# Counter/metric names are architecture-specific in general — reconfirm with
# `rocprofv3 -L` (a.k.a. --list-avail) if this ever moves to a different GPU.

COUNTERS="${ROOFLINE_PMC_COUNTERS:-FETCH_SIZE WRITE_SIZE}"
echo "pmc: $COUNTERS" > "$RESULTS_DIR/gemm.pmc.txt"
cp "$RESULTS_DIR/gemm.pmc.txt" "$RESULTS_DIR/bandwidth.pmc.txt"

# rocprofv3's CLI (rocprofiler-sdk-based) differs from older rocprof/rocprofv2:
# it needs -d for the output directory (its own default is
# %hostname%/%pid%, not predictable from this script) and -f to request a
# parseable format. Older rocprof/rocprofv2 use -o as the full output path
# directly instead — that branch is unverified against real hardware.
#
# Each counter in COUNTERS gets its OWN --pmc flag (rather than one --pmc
# with all of them space-separated) so rocprofv3 collects them in separate
# passes, rerunning the binary once per counter. FETCH_SIZE and WRITE_SIZE
# each expand to several underlying TCC_EA0_* hardware counters, and
# requesting both derived metrics in a single pass exceeds the GPU's
# simultaneously-programmable counter-slot limit (confirmed on gfx942/
# MI300X: rocprofv3 aborts with "Could not construct profile cfg ... error
# code 38: Request exceeds the capabilities of the hardware to collect").
run_counter_pass() {
    local bin="$1"
    local out_name="$2"
    local pmc_args=()
    for counter in $COUNTERS; do
        pmc_args+=(--pmc "$counter")
    done

    if [ "$ROCPROF" = "rocprofv3" ]; then
        "$ROCPROF" "${pmc_args[@]}" -d "$RESULTS_DIR" -o "$out_name" -f csv -- "$bin"
    else
        "$ROCPROF" "${pmc_args[@]}" -o "$RESULTS_DIR/$out_name" -- "$bin"
    fi
}

echo "==> Counter run: gemm_bench (pmc: $COUNTERS)"
if ! run_counter_pass "$GEMM_BIN" "gemm_counters"; then
    echo "WARNING: rocprof counter run failed for gemm_bench. If using rocprofv3," >&2
    echo "run 'rocprofv3 -L' to confirm these counter names exist on this GPU;" >&2
    echo "otherwise check '$ROCPROF --help'. Update COUNTERS/this script accordingly." >&2
fi

echo "==> Counter run: bandwidth_bench (pmc: $COUNTERS)"
if ! run_counter_pass "$BW_BIN" "bandwidth_counters"; then
    echo "WARNING: rocprof counter run failed for bandwidth_bench — see note above." >&2
fi

echo ""
echo "Done. Raw results in $RESULTS_DIR/."
echo "NOTE: also run ./scripts/peak_specs.sh to get theoretical peak FLOP/s and"
echo "bandwidth for plot_roofline.py."
