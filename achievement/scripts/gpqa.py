#!/usr/bin/env python3
"""GPQA-Diamond against a running server, greedy, for checking a route against stock SGLang.

usage (inside the container): python3 scripts/gpqa.py --port 30000 --out out/check/r1/ours.jsonl
                                  [--limit N] [--concurrency 128] [--max-tokens 8192] [--thinking off] [--repeat N]
                                  [--temperature 0] [--top-p P] [--rounds R]

198 questions (the evalscope 0-shot template: the options shuffled per question with a fixed seed, "ANSWER: X" on
the last line), temperature 0, ``--concurrency`` requests in flight (128 = 4 DP ranks x 32: the verify batches run at graph bs 32 x
6 rows per rank). GLM-5.3 thinks unless ``--thinking off`` (chat_template_kwargs enable_thinking false). One JSON line per question: the reasoning and the answer text,
finish reason, completion tokens, the extracted letter and whether it is right. ``--repeat N`` then sends the first
N questions once more into <out>.rep.jsonl: the server's own run-to-run spread (batch composition changes the
numerics), the yardstick for comparing two servers' texts (scripts/compare.py).
"""
import argparse
import concurrent.futures as cf
import json
import os
import random
import re
import time
import urllib.request

TEMPLATE = ("Answer the following multiple choice question. The last line of your response should be of the "
            "following format: 'ANSWER: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step "
            "before answering.\n\n{question}\n\nA) {A}\nB) {B}\nC) {C}\nD) {D}")
ANSWER = re.compile(r'ANSWER\s*:\s*\(?([ABCD])\b')


def questions(data_path):
    if not data_path:
        raise SystemExit('pass --data <gpqa_diamond-train.arrow> or set GPQA_DATA')
    import pyarrow as pa
    with pa.memory_map(data_path) as f:
        try:
            table = pa.ipc.open_stream(f).read_all()
        except pa.ArrowInvalid:
            table = pa.ipc.open_file(f).read_all()
    rows = table.to_pylist()
    out = []
    for i, r in enumerate(rows):
        opts = [r['Correct Answer'], r['Incorrect Answer 1'], r['Incorrect Answer 2'], r['Incorrect Answer 3']]
        opts = [o.strip() for o in opts]
        order = list(range(4))
        random.Random(42 + i).shuffle(order)
        letters = dict(zip('ABCD', (opts[j] for j in order)))
        gold = 'ABCD'[order.index(0)]
        out.append({'index': i, 'prompt': TEMPLATE.format(question=r['Question'].strip(), **letters), 'gold': gold})
    return out


def ask(port, q, args):
    body = {'model': args.model, 'messages': [{'role': 'user', 'content': q['prompt']}], 'temperature': args.temperature,
            'max_tokens': args.max_tokens}
    if args.top_p is not None:
        body['top_p'] = args.top_p
    if args.effort != 'default':
        body['reasoning_effort'] = args.effort
    if args.thinking == 'off':
        body['chat_template_kwargs'] = {'enable_thinking': False}
    req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=36000) as r:
        resp = json.load(r)
    c = resp['choices'][0]
    msg = c['message']
    text = msg.get('content') or ''
    m = ANSWER.findall(text)
    letter = m[-1] if m else None
    return {'index': q['index'], 'round': q.get('round', 0), 'gold': q['gold'], 'answer': letter, 'correct': letter == q['gold'],
            'finish': c.get('finish_reason'), 'tokens': resp['usage']['completion_tokens'],
            'seconds': round(time.time() - t0, 2), 'reasoning': msg.get('reasoning_content') or '', 'content': text}


def run(port, qs, args, path):
    t0 = time.time()
    with cf.ThreadPoolExecutor(args.concurrency) as pool:
        res = list(pool.map(lambda q: ask(port, q, args), qs))
    wall = time.time() - t0
    with open(path, 'w') as f:
        for r in res:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    n, ok = len(res), sum(r['correct'] for r in res)
    tok = sum(r['tokens'] for r in res)
    print(f'{path}: {ok}/{n} = {ok / n:.3f}, {tok} tokens, {wall:.0f} s, {tok / wall:.0f} tok/s, '
          f'finish {dict((k, sum(r["finish"] == k for r in res)) for k in {r["finish"] for r in res})}', flush=True)
    rounds = sorted({r['round'] for r in res})
    if len(rounds) > 1:
        per = [sum(r['correct'] for r in res if r['round'] == k) for k in rounds]
        m = n // len(rounds)
        print(f'  per round: ' + ', '.join(f'{k}: {c}/{m} = {c / m:.3f}' for k, c in zip(rounds, per))
              + f'; mean {sum(per) / len(per) / m:.4f}', flush=True)


def wait(port, seconds):
    t0 = time.time()
    while time.time() - t0 < seconds:
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/health_generate', timeout=60) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(10)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=30000)
    ap.add_argument('--out', required=True)
    ap.add_argument('--data', default=os.environ.get('GPQA_DATA', ''), help='path to gpqa_diamond-train.arrow')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--concurrency', type=int, default=128)
    ap.add_argument('--model', default='glm-5.3')
    ap.add_argument('--thinking', choices=('on', 'off'), default='on')
    ap.add_argument('--max-tokens', type=int, default=8192)
    ap.add_argument('--effort', default='default', help='reasoning_effort: low / high / max / default (not sent)')
    ap.add_argument('--repeat', type=int, default=0)
    ap.add_argument('--temperature', type=float, default=0.0)
    ap.add_argument('--top-p', type=float, default=None)
    ap.add_argument('--rounds', type=int, default=1, help='each question this many times, all submitted at once')
    ap.add_argument('--wait', type=int, default=0, help='seconds to wait for the server first')
    args = ap.parse_args()
    if args.wait and not wait(args.port, args.wait):
        raise SystemExit('server not up')
    qs = questions(args.data)
    if args.limit:
        qs = qs[:args.limit]
    if args.rounds > 1:
        qs = [dict(q, round=k) for k in range(args.rounds) for q in qs]
    run(args.port, qs, args, args.out)
    if args.repeat:
        run(args.port, qs[:args.repeat], args, args.out.replace('.jsonl', '') + '.rep.jsonl')


if __name__ == '__main__':
    main()
