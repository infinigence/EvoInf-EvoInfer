#!/usr/bin/env python3
"""Session-sticky DP proxy for a fake-PD decode node (replaces sglang-router --dp-aware --policy manual here).

usage: stickyproxy.py <listen_port> <backend_url> <dp_size>

Why: sglang-router 0.3.2 rebuilds the chat request and drops bootstrap_host, and SGLang 0.5.23's fake-transfer decode
node crashes on a request without one (_bootstrap_addr(None)). This proxy does what the router's manual policy does
for us -- every request carrying the same X-SMG-Routing-Key (aiperf: the conversation id) goes to the same DP rank,
via the request's data_parallel_rank (the field the router sets) -- and keeps bootstrap_host = 2.2.2.2
(FAKE_BOOTSTRAP_HOST) on every request. Responses, streaming included, are passed through unchanged.
Requests without the header are spread round-robin. Counts per rank go to stderr every 60 s.
"""
import asyncio
import itertools
import json
import sys
import time
import zlib

from aiohttp import ClientSession, ClientTimeout, TCPConnector, web

PORT, BACKEND, DP = int(sys.argv[1]), sys.argv[2].rstrip('/'), int(sys.argv[3])
FAKE_HOST = '2.2.2.2'
HOP = {'host', 'content-length', 'transfer-encoding', 'connection', 'keep-alive'}
rr = itertools.count()
per_rank = [0] * DP
keys = {}


def rank_of(key):
    if not key:
        return next(rr) % DP
    if key not in keys:
        keys[key] = zlib.crc32(key.encode()) % DP
    return keys[key]


async def handle(req: web.Request):
    body = await req.read()
    headers = {k: v for k, v in req.headers.items() if k.lower() not in HOP}
    if req.method == 'POST' and req.path in ('/v1/chat/completions', '/v1/completions', '/generate'):
        try:
            j = json.loads(body)
            j.setdefault('bootstrap_host', FAKE_HOST)
            r = j.get('data_parallel_rank')          # an explicit rank (the per-rank smoke) is kept
            if not isinstance(r, int) or not 0 <= r < DP:
                r = rank_of(req.headers.get('X-SMG-Routing-Key'))
            j['data_parallel_rank'] = r
            per_rank[r] += 1
            body = json.dumps(j).encode()
            headers['Content-Type'] = 'application/json'
        except ValueError:
            pass
    sess: ClientSession = req.app['sess']
    async with sess.request(req.method, BACKEND + req.path_qs, data=body, headers=headers) as up:
        resp = web.StreamResponse(status=up.status,
                                  headers={k: v for k, v in up.headers.items() if k.lower() not in HOP})
        await resp.prepare(req)
        async for chunk in up.content.iter_any():
            await resp.write(chunk)
        await resp.write_eof()
        return resp


async def report(app):
    while True:
        await asyncio.sleep(60)
        print(f'{time.strftime("%H:%M:%S")} requests per DP rank {per_rank}, sessions {len(keys)}',
              file=sys.stderr, flush=True)


async def start(app):
    app['sess'] = ClientSession(timeout=ClientTimeout(total=None, sock_read=None),
                                connector=TCPConnector(limit=0), auto_decompress=False)
    app['rep'] = asyncio.create_task(report(app))


async def stop(app):
    app['rep'].cancel()
    await app['sess'].close()


app = web.Application(client_max_size=1 << 30)
app.router.add_route('*', '/{tail:.*}', handle)
app.on_startup.append(start)
app.on_cleanup.append(stop)
web.run_app(app, host='127.0.0.1', port=PORT, access_log=None)
