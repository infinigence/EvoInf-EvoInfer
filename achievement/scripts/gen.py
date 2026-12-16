#!/usr/bin/env python3
"""One request against a running server (greedy unless --temperature), output ids to a JSON file.

    python3 scripts/gen.py --port 30000 --prompt bench/prompt-1k.json --output 256 --out out/m1/ours.json
    python3 scripts/gen.py --compare out/m1/stock.json out/m1/ours.json      # first differing position

The prompt file is OMOE-all's: a list with one list of token ids. The request is temperature 0 with ignore_eos, so
two engines that agree emit the same ids for the whole length; the comparison prints the common prefix length and
the first difference. meta_info (completion tokens, spec accept counts if the server reports them) is kept.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import requests

_SYNTHETIC_SEED_TEXT = (
    "Speculative decoding accelerates autoregressive large language model inference by "
    "drafting candidate tokens with a lightweight predictor and verifying them in parallel "
    "with the target model in a single forward pass. When the target model accepts multiple "
    "draft tokens per verification step, memory-bandwidth bound decoding latency drops "
    "proportionally while preserving exact target-model output quality. "
)


def load_prompt_ids(prompt_path: str | None, prompt_len: int | None, tokenizer_path: str | None = None) -> list[int]:
    """Load prompt token IDs from JSON (`[[id, ...]]`), or synthesize deterministic IDs if missing."""
    if prompt_path and Path(prompt_path).is_file():
        return json.load(open(prompt_path))[0]
    if prompt_len is None or prompt_len <= 0:
        raise FileNotFoundError(
            f"prompt file not found: {prompt_path!r} (pass an existing --prompt JSON or set --prompt-len N)"
        )
    if tokenizer_path and Path(tokenizer_path).exists():
        try:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
            base = tok.encode(_SYNTHETIC_SEED_TEXT, add_special_tokens=False)
            if base:
                reps = (prompt_len + len(base) - 1) // len(base)
                return (base * reps)[:prompt_len]
        except Exception:
            pass
    # Deterministic fallback in a safe mid-vocabulary ID range when no local tokenizer is available.
    return [1000 + (((i * 1103515245 + 12345) >> 16) % 30000) for i in range(prompt_len)]


def one_request(port, ids, output, sampling=None):
    """``sampling``: extra sampling_params (temperature, top_p, top_k); default greedy."""
    params = {'temperature': 0.0, 'max_new_tokens': output, 'ignore_eos': True}
    params.update(sampling or {})
    payload = {'input_ids': ids, 'stream': True, 'sampling_params': params}
    t_start, t_first, text, meta, ids_out = time.perf_counter(), None, '', {}, []
    with requests.post(f'http://127.0.0.1:{port}/generate', json=payload, stream=True, timeout=3600) as response:
        response.raise_for_status()
        for line in response.iter_lines(decode_unicode=True):
            if not line or not line.startswith('data:'):
                continue
            body = line[len('data:'):].strip()
            if body == '[DONE]':
                break
            chunk = json.loads(body)
            if t_first is None:
                t_first = time.perf_counter()
            text = chunk.get('text') or text
            meta = chunk.get('meta_info', meta)
            if chunk.get('output_ids'):
                ids_out = list(chunk['output_ids'])
    t_end = time.perf_counter()
    emitted = meta.get('completion_tokens', 0)
    return {'ttft_ms': (t_first - t_start) * 1000, 'decode_ms': (t_end - t_first) * 1000,
            'tpot_ms': (t_end - t_first) * 1000 / max(emitted - 1, 1), 'completion_tokens': emitted,
            'text': text, 'output_ids': ids_out, 'meta_info': meta}


def wait_up(port, deadline_s):
    t0 = time.time()
    while time.time() - t0 < deadline_s:
        try:
            if requests.get(f'http://127.0.0.1:{port}/health', timeout=5).status_code == 200:
                return True
        except requests.RequestException:
            pass
        time.sleep(5)
    return False


def compare(a_path, b_path):
    a, b = json.load(open(a_path))['output_ids'], json.load(open(b_path))['output_ids']
    n = min(len(a), len(b))
    same = next((i for i in range(n) if a[i] != b[i]), n)
    print(f'{len(a)} vs {len(b)} ids, common prefix {same}' + ('' if same == n else f', first diff at {same}: {a[same]} vs {b[same]}'))
    return same == n == len(a) == len(b)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--port', type=int, default=30000)
    p.add_argument('--prompt', default='bench/prompt-1k.json')
    p.add_argument('--prompt-len', type=int, default=None,
                   help='fallback deterministic prompt length when --prompt file does not exist')
    p.add_argument('--tokenizer', default=os.environ.get('MODEL_PATH', ''),
                   help='optional local tokenizer path for realistic synthetic fallback prompts')
    p.add_argument('--output', type=int, default=256)
    p.add_argument('--out')
    p.add_argument('--repeat', type=int, default=1, help='requests; the last one is written')
    p.add_argument('--wait', type=int, default=0, help='seconds to wait for /health first')
    p.add_argument('--compare', nargs=2, metavar=('A', 'B'))
    p.add_argument('--temperature', type=float, default=0.0)
    p.add_argument('--top-p', type=float, default=None)
    p.add_argument('--top-k', type=int, default=None)
    args = p.parse_args(argv)
    sampling = {'temperature': args.temperature}
    if args.top_p is not None:
        sampling['top_p'] = args.top_p
    if args.top_k is not None:
        sampling['top_k'] = args.top_k
    if args.compare:
        return 0 if compare(*args.compare) else 1
    if args.wait and not wait_up(args.port, args.wait):
        print('server not up', file=sys.stderr)
        return 2
    ids = load_prompt_ids(args.prompt, args.prompt_len, args.tokenizer)
    for _ in range(args.repeat):
        r = one_request(args.port, ids, args.output, sampling)
        print(f'{r["completion_tokens"]} tokens, ttft {r["ttft_ms"]:.0f} ms, tpot {r["tpot_ms"]:.3f} ms')
    if args.out:
        json.dump(r, open(args.out, 'w'), ensure_ascii=False, indent=1)
    return 0


if __name__ == '__main__':
    sys.exit(main())
