# Fleet definitions shared by fixed.sh, join.sh and leave.sh (sourced, not run).
# Override worker URLs with environment variables, e.g. T4=http://10.0.0.5:8080.
# The embedding server (used by ro-g, ro-s, ep-*) is pinned inside each bundle (data/bundles/).
C1=${C1:-http://172.31.61.18:8080}; C2=${C2:-http://172.31.41.144:8080}; C3=${C3:-http://172.31.55.63:8080}
T4=${T4:-http://172.31.11.54:8080}; L4A=${L4A:-http://172.31.56.6:8080}; L4B=${L4B:-http://172.31.48.197:8080}

FROZEN=(--models data/baseline-models/shared-and-sota.json --capability-model data/baseline-models/capability.json
        --ro-pool data/ro-pool.json --ro-beta 0.25 --timeout 5400)

oracle_args() {  # oracle_args POLICY...  ->  sets ORACLE (measured lengths of $fleet, only for ro-s-oracle)
  ORACLE=()
  for p in "$@"; do [ "$p" = ro-s-oracle ] && ORACLE=(--true-lengths "data/true-lengths/$fleet-fleet.json"); done
  return 0
}

fleet_args() {   # fleet_args FLEET TRACE  ->  sets ARGS
  local fleet=$1 trace=$2
  case $fleet in
    cpu)   if [ "$trace" = trace2 ]; then   # trace 1 is the earlier cpu-chat plan
             ARGS=(--data data/workloads/gpu-test-holdout --plan data/plans/cpu-trace2.json
                   --ep-bundle "${EP_BUNDLE:-data/bundles/cpu-trace2.json}")   # EP_BUNDLE: another embedding server
           else
             ARGS=(--data data/workloads/cpu-test-chat --plan data/plans/cpu-chat.json --ep-bundle data/bundles/cpu-chat.json)
           fi
           ARGS+=(--endpoint C1=$C1 --endpoint C2=$C2 --endpoint C3=$C3
                 --anchor data/anchors/cpu-C1-C2.json --anchor data/anchors/cpu-C3-C4.json) ;;
    gpu)   ARGS=(--data data/workloads/gpu-test-holdout --plan data/plans/gpu-$trace.json --ep-bundle data/bundles/gpu-$trace.json
                 --endpoint T4=$T4 --endpoint L4A=$L4A --endpoint L4B=$L4B
                 --anchor data/anchors/T4.json --anchor data/anchors/L4A.json --anchor data/anchors/L4B.json) ;;
    mixed) ARGS=(--data data/workloads/gpu-test-holdout --plan data/plans/mixed-$trace.json --ep-bundle data/bundles/mixed-$trace.json
                 --endpoint C2=$C2 --endpoint C3=$C3 --endpoint T4=$T4
                 --anchor data/anchors/cpu-C1-C2.json --anchor data/anchors/cpu-C3-C4.json --anchor data/anchors/T4.json) ;;
    six)   ARGS=(--data data/workloads/gpu-test-holdout --plan data/plans/six-$trace.json --ep-bundle data/bundles/six-$trace.json
                 --endpoint C1=$C1 --endpoint C2=$C2 --endpoint C3=$C3 --endpoint T4=$T4 --endpoint L4A=$L4A --endpoint L4B=$L4B
                 --anchor data/anchors/cpu-C1-C2.json --anchor data/anchors/cpu-C3-C4.json
                 --anchor data/anchors/T4.json --anchor data/anchors/L4A.json --anchor data/anchors/L4B.json) ;;
    *) echo "unknown fleet $fleet (cpu|gpu|mixed|six)" >&2; return 1 ;;
  esac
}
