#!/usr/bin/env python3
"""Compare scripts/gpqa.py result files question by question.

usage: python3 scripts/compare.py A.jsonl B.jsonl [C.jsonl ...]

Each later file against the first: questions in both, identical texts (reasoning + answer), the median / min
position of the first differing character among the rest, and each file's accuracy over the common questions.
"""
import json
import statistics
import sys


def load(path):
    return {r['index']: r for r in map(json.loads, open(path))}


def first_diff(a, b):
    n = min(len(a), len(b))
    return next((i for i in range(n) if a[i] != b[i]), n)


def main():
    files = sys.argv[1:]
    base = load(files[0])
    for path in files[1:]:
        other = load(path)
        common = sorted(set(base) & set(other))
        same, diffs = 0, []
        for i in common:
            a = base[i]['reasoning'] + '\x00' + base[i]['content']
            b = other[i]['reasoning'] + '\x00' + other[i]['content']
            if a == b:
                same += 1
            else:
                diffs.append(first_diff(a, b))
        acc = lambda d: sum(d[i]['correct'] for i in common) / max(len(common), 1)
        agree = sum(base[i]['answer'] == other[i]['answer'] for i in common)
        line = (f'{files[0]} vs {path}: {len(common)} common, identical {same}, same answer {agree}, '
                f'accuracy {acc(base):.3f} vs {acc(other):.3f}')
        if diffs:
            line += f', first difference at char median {statistics.median(diffs):.0f} min {min(diffs)}'
        print(line)


if __name__ == '__main__':
    main()
