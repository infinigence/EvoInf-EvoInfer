#!/usr/bin/env python3
"""scripts/bench/kimik3_steps.py <dir> <name> [<name> ...] -- DSPARK per-step GPU times from a mixed-node bench run.

The records are in /server_info -> internal_states[0].dspark_info_record.records (SGLANG_DSPARK_DEBUG_DUMP);
<name>.info.post.json minus <name>.info.pre.json is this run's window. Grouped by running requests, as
docs/RESULTS.md 1.4.2 reports them (20-23, 28-31, 40).
"""
import json
import statistics
import sys
from pathlib import Path

BUCKETS = [(20, 23), (24, 27), (28, 31), (32, 35), (36, 39), (40, 40)]


def records(path):
    d = json.load(open(path))['internal_states'][0]['dspark_info_record']['records']
    return {r['forward_ct']: r for r in d}


def run(d, name):
    pre, post = Path(d) / f'{name}.info.pre.json', Path(d) / f'{name}.info.post.json'
    if not post.exists():
        print(f'{name}: -- (not run yet)')
        return
    a = records(pre) if pre.exists() else {}
    recs = [r for ct, r in records(post).items() if ct not in a]
    print(f'\n{name}: {len(recs)} decode steps in this window')
    print(f'{"running":>9s} {"steps":>6s} {"verify ms":>10s} {"draft ms":>9s} {"step ms":>9s}')
    for lo, hi in BUCKETS:
        rs = [r for r in recs if lo <= r['num_running_reqs'] <= hi]
        if not rs:
            continue
        v = statistics.mean(r['target_verify_gpu_ms'] for r in rs)
        dr = statistics.mean(r['draft_gpu_ms'] for r in rs)
        st = statistics.mean(r['step_gpu_ms'] for r in rs)
        print(f'{f"{lo}-{hi}":>9s} {len(rs):6d} {v:10.2f} {dr:9.2f} {st:9.2f}')


if __name__ == '__main__':
    d, names = sys.argv[1], sys.argv[2:]
    for n in names:
        run(d, n)
