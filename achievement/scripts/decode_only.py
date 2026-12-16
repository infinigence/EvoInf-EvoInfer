#!/usr/bin/env python3
"""Decode-only speed from SGLang server logs: the "Decode batch" lines (every 10 decode steps, one per DP rank or the
TP0 rank) whose interval since the same rank's previous decode line holds no "Prefill batch" line of that rank --
the pure-decode intervals, where "gen throughput" is decode tokens over decode wall time only.

usage: python3 scripts/decode_only.py <server.log> [--name N] [--from HH:MM:SS] [--to HH:MM:SS] [--buckets 1-8,9-16,..]
       [--json out.json]

Per bucket of running requests (per DP rank on a DP-attention server): the pure intervals, mean running requests,
mean accept length, decode tok/s per rank (mean of the intervals' gen throughput), the round time
(running x accept / tok/s), and the node's decode tok/s (per rank x ranks in the log). Lines with "cuda graph: False"
are counted apart (eager decode).
"""
import argparse
import json
import re
import statistics

LINE = re.compile(r'^\[(\d{4}-\d\d-\d\d) (\d\d:\d\d:\d\d)(?: (DP\d+) TP\d+| TP0)[^\]]*\] (Decode|Prefill) batch')
DEC = re.compile(r'#running-req: (\d+),.*accept len: ([0-9.]+),.*cuda graph: (True|False), gen throughput \(token/s\): '
                 r'([0-9.]+)')


def parse(path, t0=None, t1=None):
    out, pending = [], {}
    for raw in open(path, errors='replace'):
        m = LINE.match(raw)
        if not m:
            continue
        date, hms, dp, kind = m.groups()
        rank = dp or 'TP0'
        if (t0 and hms < t0) or (t1 and hms > t1):
            pending[rank] = True          # outside the window: the next interval is not clean
            continue
        if kind == 'Prefill':
            pending[rank] = True
            continue
        d = DEC.search(raw)
        if not d:
            continue
        clean = not pending.get(rank, True)
        pending[rank] = False
        out.append({'rank': rank, 't': hms, 'bs': int(d.group(1)), 'accept': float(d.group(2)),
                    'graph': d.group(3) == 'True', 'tput': float(d.group(4)), 'clean': clean})
    return out


def buckets(spec):
    out = []
    for part in spec.split(','):
        lo, hi = part.split('-')
        out.append((int(lo), int(hi)))
    return out


def summarize(lines, spec):
    ranks = sorted({x['rank'] for x in lines})
    rows = []
    for lo, hi in buckets(spec):
        xs = [x for x in lines if x['clean'] and x['graph'] and lo <= x['bs'] <= hi and x['tput'] > 0]
        if not xs:
            rows.append({'bucket': f'{lo}-{hi}', 'n': 0})
            continue
        bs = statistics.fmean(x['bs'] for x in xs)
        acc = statistics.fmean(x['accept'] for x in xs)
        tput = statistics.fmean(x['tput'] for x in xs)
        rnd = statistics.fmean(x['bs'] * x['accept'] / x['tput'] * 1000 for x in xs)
        rows.append({'bucket': f'{lo}-{hi}', 'n': len(xs), 'bs': bs, 'accept': acc, 'tok_s_rank': tput,
                     'round_ms': rnd, 'tok_s_user': acc / rnd * 1000, 'tok_s_node': tput * len(ranks)})
    allc = [x for x in lines if x['clean'] and x['graph'] and x['tput'] > 0]
    return {'ranks': ranks, 'lines': len(lines), 'clean': len(allc),
            'eager': sum(1 for x in lines if not x['graph']), 'rows': rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('log')
    ap.add_argument('--name', default='')
    ap.add_argument('--from', dest='t0')
    ap.add_argument('--to', dest='t1')
    ap.add_argument('--buckets', default='1-8,9-16,17-24,25-32,33-40,41-48')
    ap.add_argument('--json')
    a = ap.parse_args()
    s = summarize(parse(a.log, a.t0, a.t1), a.buckets)
    print(f'{a.name or a.log}: {len(s["ranks"])} rank(s), {s["lines"]} decode lines, {s["clean"]} pure-decode '
          f'(graph), {s["eager"]} eager')
    print(f'{"running":>8} {"n":>6} {"bs":>6} {"accept":>7} {"round ms":>9} {"tok/s/user":>11} {"tok/s/rank":>11} '
          f'{"tok/s/node":>11}')
    for r in s['rows']:
        if not r['n']:
            print(f'{r["bucket"]:>8} {0:6d}')
            continue
        print(f'{r["bucket"]:>8} {r["n"]:6d} {r["bs"]:6.1f} {r["accept"]:7.3f} {r["round_ms"]:9.2f} '
              f'{r["tok_s_user"]:11.1f} {r["tok_s_rank"]:11.1f} {r["tok_s_node"]:11.1f}')
    if a.json:
        json.dump(s, open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
