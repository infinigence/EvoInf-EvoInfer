#!/usr/bin/env python3
"""Decode-only report for the out/sglang0523 fake-PD AgentX runs (CUDA-graph steps only; eager steps are counted and
dropped).

usage: report.py glm <run_dir> <name> [<name> ...]     per DP rank, buckets of 4 running requests 1..32
       report.py k3  <run_dir> <name> [<name> ...]     buckets 20-23 .. 36-39, 40

GLM (DP attention, EAGLE): from the server log's "Decode batch" lines (every 10 steps per DP rank), only the pure-decode
intervals (no Prefill line of that rank in between) that ran the CUDA graph: step ms = running x accept / gen tok/s;
tok/s per rank (mean of the lines' gen throughput) and x4 for the node.
K3 (DSPARK): step time from DSPARK's own CUDA events (info.post minus info.pre records) grouped by the step's batch;
accept from the TP0 log lines of the same batches; tok/s = bs x accept / step.
The first name is the baseline: speedup columns are baseline step / this step and this tok/s / baseline tok/s.
"""
import json
import re
import statistics
import sys
from pathlib import Path

LINE = re.compile(r'^\[(\d{4}-\d\d-\d\d) (\d\d:\d\d:\d\d)(?: (DP\d+) TP\d+| TP0)[^\]]*\] (Decode|Prefill) batch')
DEC = re.compile(r'#running-req: (\d+),.*accept len: ([0-9.]+),.*cuda graph: (True|False), gen throughput \(token/s\): '
                 r'([0-9.]+)')


def log_lines(path):
    out, pending = [], {}
    for line in Path(path).read_text(errors='replace').splitlines():
        m = LINE.match(line)
        if not m:
            continue
        rank = m.group(3) or 'TP0'
        if m.group(4) == 'Prefill':
            pending[rank] = True
            continue
        d = DEC.search(line)
        if not d:
            continue
        out.append({'rank': rank, 'bs': int(d.group(1)), 'accept': float(d.group(2)), 'graph': d.group(3) == 'True',
                    'tput': float(d.group(4)), 'clean': not pending.get(rank, True)})
        pending[rank] = False
    return out


def glm(d, name, buckets):
    ls = log_lines(Path(d) / f'{name}.server.log')
    ranks = sorted({x['rank'] for x in ls})
    eager = sum(1 for x in ls if not x['graph'])
    rows = {}
    for lo, hi in buckets + [(1, buckets[-1][1])]:
        xs = [x for x in ls if x['clean'] and x['graph'] and lo <= x['bs'] <= hi and x['tput'] > 0]
        if not xs:
            rows[(lo, hi)] = None
            continue
        step = statistics.fmean(x['bs'] * x['accept'] / x['tput'] * 1000 for x in xs)
        tput = statistics.fmean(x['tput'] for x in xs)
        rows[(lo, hi)] = {'n': len(xs), 'bs': statistics.fmean(x['bs'] for x in xs),
                          'accept': statistics.fmean(x['accept'] for x in xs), 'step': step, 'tput': tput,
                          'node': tput * len(ranks)}
    return rows, {'lines': len(ls), 'eager': eager, 'ranks': len(ranks)}


def k3(d, name, buckets):
    def load(tag):
        p = Path(d) / f'{name}.info.{tag}.json'
        if not p.exists():
            return []
        st = (json.loads(p.read_text()).get('internal_states') or [{}])[0]
        return (st.get('dspark_info_record') or {}).get('records') or []
    pre, post = load('pre'), load('post')
    last = max((r['forward_ct'] for r in pre), default=-1)
    rec = [r for r in post if r['forward_ct'] > last and r.get('step_gpu_ms')]
    ls = log_lines(Path(d) / f'{name}.server.log')
    eager_lines = sum(1 for x in ls if not x['graph'])
    modes = {}
    for r in rec:
        modes[r.get('mode')] = modes.get(r.get('mode'), 0) + 1
    rows = {}
    for lo, hi in buckets + [(21, 40)]:
        st = [r for r in rec if lo <= r['bs'] <= hi]
        ac = [x['accept'] for x in ls if x['graph'] and lo <= x['bs'] <= hi]
        if not st:
            rows[(lo, hi)] = None
            continue
        step = statistics.fmean(r['step_gpu_ms'] for r in st)
        bs = statistics.fmean(r['bs'] for r in st)
        acc = statistics.fmean(ac) if ac else None
        rows[(lo, hi)] = {'n': len(st), 'bs': bs, 'accept': acc, 'step': step,
                          'verify': statistics.fmean(r['target_verify_gpu_ms'] for r in st),
                          'draft': statistics.fmean(r['draft_gpu_ms'] for r in st),
                          'tput': bs * acc / step * 1000 if acc else None}
    return rows, {'steps': len(rec), 'modes': modes, 'eager_log_lines': eager_lines}


def main():
    kind, d, names = sys.argv[1], sys.argv[2], sys.argv[3:]
    if kind == 'glm':
        top = int(__import__('os').environ.get('GLM_MAX_BS', '32'))
        buckets = [(lo, min(lo + 3, top)) for lo in range(1, top + 1, 4)]
        f = glm
    else:
        buckets = [(21, 24), (25, 28), (29, 32), (33, 36), (37, 40)]   # user 2026-11-11: 21-24 .. 37-40
        f = k3
    res = {n: f(d, n, buckets) for n in names}
    for n, (rows, meta) in res.items():
        print(f'{n}: {meta}')
    base = res[names[0]][0]
    allb = buckets + [(1, buckets[-1][1]) if kind == 'glm' else (21, 40)]
    hdr = f'{"bs":>6}'
    for n in names:
        hdr += f' | {n[:14]:>14} {"steps":>6} {"acc":>5} {"step ms":>8} {"tok/s":>7}'
        if n != names[0]:
            hdr += f' {"step x":>6} {"tput x":>6}'
    print(hdr)
    for b in allb:
        lab = 'all' if b == allb[-1] else (f'{b[0]}-{b[1]}' if b[0] != b[1] else f'{b[0]}')
        s = f'{lab:>6}'
        for n in names:
            r = res[n][0][b]
            if not r:
                s += f' | {"":>14} {"-":>6} {"":>5} {"":>8} {"":>7}' + ('' if n == names[0] else f' {"":>6} {"":>6}')
                continue
            tp = r['node'] if kind == 'glm' else r['tput']
            acc = f'{r["accept"]:.2f}' if r['accept'] else '-'
            steps = r['n'] * 10 if kind == 'glm' else r['n']    # GLM: one log line per 10 steps per DP rank
            s += f' | {"":>14} {steps:6d} {acc:>5} {r["step"]:8.2f} {tp or 0:7.0f}'
            if n != names[0]:
                b0 = base[b]
                if b0:
                    tp0 = b0['node'] if kind == 'glm' else b0['tput']
                    s += f' {b0["step"] / r["step"]:6.3f} {(tp / tp0 if tp and tp0 else 0):6.3f}'
                else:
                    s += f' {"-":>6} {"-":>6}'
        print(s)
    Path(d, f'report_{"_".join(names)}.json').write_text(json.dumps(
        {n: {'meta': m, 'rows': {f'{k[0]}-{k[1]}': v for k, v in rows.items()}} for n, (rows, m) in res.items()},
        indent=1))


if __name__ == '__main__':
    main()
