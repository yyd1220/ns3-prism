#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PRISM_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
NS3_ROOT="${NS3_ROOT:-${PRISM_ROOT}/simmoe_retrans-master}"
TRACE="${TRACE:-${SCRIPT_DIR}/traces/sample_prism_trace.csv}"
MODE="${MODE:-PRISM}"
MAX_JOBS="${MAX_JOBS:-8}"
TIME_SCALE="${TIME_SCALE:-1.0}"
RATE_SCALE="${RATE_SCALE:-1.0}"

python3 "${SCRIPT_DIR}/tools/install_into_ns3.py" --ns3-root "${NS3_ROOT}"

cd "${NS3_ROOT}"
./ns3 configure --enable-examples --enable-tests
./ns3 build
./ns3 run prism-macrobenchmark -- \
  --trace="${TRACE}" \
  --mode="${MODE}" \
  --maxJobs="${MAX_JOBS}" \
  --timeScale="${TIME_SCALE}" \
  --rateScale="${RATE_SCALE}" \
  --verbosePlan=true

