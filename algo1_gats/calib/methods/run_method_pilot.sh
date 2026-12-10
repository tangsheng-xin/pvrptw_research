#!/bin/bash
# Method-parameter pilot (calibration, NOT production): equal tuning effort per method.
# 3 settings x 2 tuning instances (pr03, pr09) x 1 seed, W=10, 30 s; A has no method parameter (1 setting).
cd "$(dirname "$0")/../.."
run() { name=$1; inst=$2; shift 2; out=calib/methods/${inst}_$name; rm -rf $out
  ./build/pvsolve solve --instance ../data/instances/cordeau2001_pvrptw/$inst.txt --config configs/base.json --set workers=10 --set time_limit=30 \
    --set bank_file=scratch/${inst}_b1.bank --set out_dir=$out --set run_id=$name "$@" >/dev/null 2>&1
  python3 -c "
import json;s=json.load(open('$out/run_summary.json'))
print('$inst','$name', s['best_feasible']['cost'], 'tasks', s['tasks']['results'], 'integrate_s', round(s['tasks']['total_t_integrate'],3), 'idle', s['tasks']['mean_worker_idle_between_tasks'], 'dup', s['population']['duplicates'], 'novel', s['population']['novel_returns'])"; }
for inst in pr03 pr09; do
  run A $inst --set method=A
  for it in 1000 2000 4000; do run B_noimp$it $inst --set method=B --set restart.noimp_iters=$it; done
  for it in 500 1500 4000; do run C_task$it $inst --set method=C --set ts.task_iters=$it; done
  for it in 500 1500 4000; do run D_task$it $inst --set method=D --set ts.task_iters=$it; done
done
