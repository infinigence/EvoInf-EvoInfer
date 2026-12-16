#!/usr/bin/env python3
"""scripts/bench/collect.py [section ...] -- gather every 2026-12-07 re-run number next to the README's value.

Sections: ab bs1 dp4 k3 k3mixed pd gpqa mem   (default: all that have data)
Reads only what the chain has produced; a missing run is reported as "-- (not run yet)".
"""
import json
import re
import subprocess
import sys
from pathlib import Path

W = Path(__file__).resolve().parents[2]
R = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None      # the run directory chain.sh wrote
REPORT = str(W / 'scripts/bench/fakepd_report.py')


def decode_only(log, buckets=None):
    """scripts/decode_only.py as a dict {bucket: row}."""
    if not Path(log).exists():
        return None
    cmd = [sys.executable, str(W / 'scripts/decode_only.py'), str(log)]
    if buckets:
        cmd += ['--buckets', buckets]
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    rows = {}
    for line in out.splitlines():
        f = line.split()
        if len(f) >= 8 and re.match(r'^\d+-\d+$', f[0]):
            rows[f[0]] = dict(n=int(f[1]), bs=float(f[2]), accept=float(f[3]), round_ms=float(f[4]),
                              user=float(f[5]), rank=float(f[6]), node=float(f[7]))
    return rows or None


def report_py(kind, d, names):
    """the shared fake-PD report (per-bucket step ms) for the names present in d."""
    names = [n for n in names if (Path(d) / f'{n}.server.log').exists()]
    if not names:
        return None, []
    out = subprocess.run([sys.executable, REPORT, kind, str(d), *names], capture_output=True, text=True)
    return out.stdout, names


def gpqa(path):
    if not Path(path).exists():
        return None
    ok = tot = 0
    rounds = {}
    for line in open(path):
        try:
            r = json.loads(line)
        except Exception:
            continue
        c = bool(r.get('correct'))
        rd = r.get('round', 0)
        rounds.setdefault(rd, [0, 0])
        rounds[rd][0] += c
        rounds[rd][1] += 1
        ok += c
        tot += 1
    return ok, tot, {k: (v[0], v[1]) for k, v in sorted(rounds.items())}


def ab():
    print('\n## ab.sh single prompts (ms / round = decode_ms / spec_verify_ct, k = 4)\n')
    old = {('ours', 'probe'): 5.076, ('ours', '1k'): 5.130, ('ours', '1k-b'): 5.120, ('ours', '10k'): 5.295,
           ('stock', 'probe'): 7.326, ('stock', '1k'): 7.619, ('stock', '1k-b'): 7.619, ('stock', '10k'): 7.566}
    print(f'{"run":6s} {"prompt":6s} {"old ms/r":>9s} {"new ms/r":>9s} {"tok/round":>9s} {"tpot ms":>8s} {"ttft ms":>8s}')
    new = {}
    for route in ('ours', 'stock'):
        for p in ('probe', '1k', '1k-b', '10k'):
            f = R / 'ab' / f'{route}-{p}.json'
            if not f.exists():
                continue
            j = json.load(open(f))
            v = j['meta_info']['spec_verify_ct']
            ms = j['decode_ms'] / v
            new[(route, p)] = ms
            print(f'{route:6s} {p:6s} {old[(route, p)]:9.3f} {ms:9.3f} '
                  f'{j["completion_tokens"] / v:9.2f} {j["tpot_ms"]:8.3f} {j["ttft_ms"]:8.0f}')
    for p in ('1k', '10k'):
        if ('ours', p) in new and ('stock', p) in new:
            print(f'  {p}: speed-up {new[("stock", p)] / new[("ours", p)]:.3f}x '
                  f'(README {old[("stock", p)] / old[("ours", p)]:.3f}x)')


def bs1():
    print('\n## NV-GLM-5.3-TP8 AgentX, conc 1, k = 3, simulated accept 2.99 (README: 7.82 / 5.11, 1.531x)\n')
    res = {}
    for n in ('bs1ours', 'bs1stock'):
        rows = decode_only(R / 'bs1' / f'{n}.server.log')
        if not rows:
            print(f'{n}: -- (not run yet)')
            continue
        r = rows['1-8']
        res[n] = r
        print(f'{n:9s} rounds {r["n"]:5d} accept {r["accept"]:.3f} ms/round {r["round_ms"]:6.2f} '
              f'tok/s/user {r["user"]:6.1f}')
    if len(res) == 2:
        s, o = res['bs1stock'], res['bs1ours']
        print(f'  speed-up {s["round_ms"] / o["round_ms"]:.3f}x '
              f'({s["user"]:.0f} -> {o["user"]:.0f} tok/s/user)')


def dp4():
    print('\n## NV-GLM-5.3-DP4TP4 fake-PD decode node, AgentX, bs 1-32 / rank (README: 41.09 / 26.88, 1.529x)\n')
    txt, names = report_py('glm', R / 'dp4', ['dp4stock', 'dp4opsoff', 'dp4ours'])
    print(txt or 'dp4: -- (not run yet)')
    print('  baselines: dp4stock = stock SGLang 0.5.23; dp4opsoff = our route, every operator off '
          '(the README number\'s baseline)')


def k3():
    print('\n## NV-Kimi-K3-TP8DCP8EP8 fake-PD decode node, AgentX, bs 20-40 (README: 69.89 / 45.62, 1.532x)\n')
    txt, names = report_py('k3', R / 'k3', ['k3stock', 'k3ours'])
    print(txt or 'k3: -- (not run yet)')


def k3mixed():
    print('\n## NV-Kimi-K3-TP8DCP8EP8 mixed node, bs 40 decode bench (README: 60.73 / 49.30, 1.23x)\n')
    for n in ('stock', 'ours'):
        f = R / 'k3mixed' / f'{n}.bench.jsonl'
        if not f.exists():
            print(f'{n}: -- (not run yet)')
            continue
        j = [json.loads(l) for l in open(f)][-1]
        print(f'{n:6s} output tok/s {j.get("output_throughput", 0):8.1f} '
              f'median TPOT {j.get("median_tpot_ms", 0):6.2f} ms  total {j.get("completed", 0)} reqs')
    rep = R / 'k3mixed' / 'steps.json'
    print(f'  DSPARK step times per running batch: python3 scripts/bench/kimik3_steps.py {R / "k3mixed"} stock ours')
    for n in ('stock', 'ours'):
        f = R / 'k3mixed' / f'{n}.greedy.jsonl'
        if f.exists():
            print(f'  {n} greedy: {sum(1 for _ in open(f))} questions')


def pd():
    print('\n## NV-GLM-5.3-DP4TP4 real 1P1D PD (README: 42.26 / 28.84, 1.465x; GPQA 92.93 vs 91.41)\n')
    d = R / 'pd'
    for n in ('ours', 'stock'):
        src, dst = d / f'{n}.decode.log', d / f'{n}.server.log'
        if src.exists() and not dst.exists():
            frm = d / f'{n}.agentx.from'
            lines = open(src, errors='replace').readlines()
            start = int(open(frm).read().strip()) - 1 if frm.exists() and frm.read_text().strip() else 0
            dst.write_text(''.join(lines[start:]))
    txt, names = report_py('glm', d, ['stock', 'ours'])
    print(txt or 'pd: -- (not run yet)')
    for n in ('ours', 'stock'):
        g = gpqa(d / f'{n}.gpqa.jsonl')
        if g:
            print(f'  GPQA {n}: {g[0]}/{g[1]} = {100 * g[0] / g[1]:.2f} %')


def gpqa_all():
    print('\n## GPQA-Diamond (128k, effort max, T 1.0 / top_p 0.95)\n')
    readme = {'bs1ours': '92.42 % (183/198)', 'bs1stock': '(README has none)',
              'dp4ours': '92.26 % (548/594)', 'dp4stock': '91.25 % (542/594)',
              'k3ours': '92.09 % (547/594)', 'k3stock': '93.94 % (another day)'}
    for n in ('bs1ours', 'bs1stock', 'dp4ours', 'dp4stock', 'k3ours', 'k3stock'):
        g = gpqa(R / 'gpqa' / f'{n}.gpqa.jsonl')
        if not g:
            print(f'{n:9s} -- (not run yet)            README {readme[n]}')
            continue
        per = ' / '.join(f'{100 * a / b:.1f}' for a, b in g[2].values())
        print(f'{n:9s} {100 * g[0] / g[1]:6.2f} % ({g[0]}/{g[1]})  rounds {per:22s} README {readme[n]}')


def mem():
    print('\n## Memory per GPU (rank 0, from this run\'s server logs)\n')
    logs = {'NV-GLM-5.3-TP8 mixed': R / 'gpqa/bs1ours.server.log',
            'NV-GLM-5.3-TP8 mixed (stock)': R / 'gpqa/bs1stock.server.log',
            'DP4 mixed': R / 'gpqa/dp4ours.server.log', 'DP4 mixed (stock)': R / 'gpqa/dp4stock.server.log',
            'DP4 D node': R / 'dp4/dp4ours.server.log', 'DP4 D node (stock)': R / 'dp4/dp4stock.server.log',
            'K3 mixed': R / 'k3mixed/ours.server.log', 'K3 mixed (stock)': R / 'k3mixed/stock.server.log',
            'K3 D node': R / 'k3/k3ours.server.log', 'K3 D node (stock)': R / 'k3/k3stock.server.log'}
    pool = re.compile(r'KV Cache is allocated[^#]*#tokens: (\d+)')
    avail = re.compile(r'avail mem=([0-9.]+) GB')
    for name, log in logs.items():
        if not Path(log).exists():
            print(f'{name:26s} -- (not run yet)')
            continue
        toks, last = None, None
        for line in open(log, errors='replace'):
            if ' TP0' not in line and ' DP0 TP0' not in line:
                continue
            m = pool.search(line)
            if m and toks is None:
                toks = int(m.group(1))
            m = avail.search(line)
            if m:
                last = float(m.group(1))
        print(f'{name:26s} KV pool {toks if toks else "?":>10} tokens   free after capture {last if last else "?"} GiB')


SECTIONS = {'ab': ab, 'bs1': bs1, 'dp4': dp4, 'k3': k3, 'k3mixed': k3mixed, 'pd': pd, 'gpqa': gpqa_all, 'mem': mem}

if __name__ == '__main__':
    assert R and R.is_dir(), 'usage: collect.py <run dir> [section ...]'
    want = sys.argv[2:] or list(SECTIONS)
    print(f'# {R} (HEAD '
          f'{subprocess.run(["git", "-C", str(W), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()})')
    for s in want:
        try:
            SECTIONS[s]()
        except Exception as e:
            print(f'\n## {s}: collect failed: {type(e).__name__}: {e}')
