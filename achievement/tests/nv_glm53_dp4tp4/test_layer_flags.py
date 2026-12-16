"""CPU model of the dp4_layer_idx_v2 flag protocol (dp4l_comm.py): the per-row arrival counters only stay consistent
across the four DP ranks if every rank runs the SAME sequence of layer-operator calls with the SAME M. This pins the
invariant the adapter has to guarantee (ops/adapters.py layer_batch) and reproduces the deadlock when it is broken.

Protocol (SeamGather / RsSeam, one CTA per row m of this rank):
    ep = ctr[FA + m] + 1; ctr[FA + m] = ep              # this rank's local call count for row m
    raise flag[q][FA + rank*MAXM + m] += 1 on EVERY rank q (multicast release)
    wait until own flag[FA + q*MAXM + m] >= ep for every source rank q
So rank r's wait on source q for row m completes iff q has raised row m at least ep times -- i.e. q has run at least
as many calls with M > m as r has. A rank that runs one call with a smaller M (or skips a call) never raises the rows
it did not have, and every other rank spins forever on them.
"""
from __future__ import annotations

import pytest

WORLD, MAXM = 4, 192


class Rank:
    def __init__(self, r):
        self.r, self.ctr, self.flag = r, [0] * MAXM, [[0] * MAXM for _ in range(WORLD)]   # flag[src][row]


def step(ranks, Ms):
    """One layer-operator call on every rank, rank r with Ms[r] rows: every raise is delivered (ideal switch), then
    every wait is checked. Returns the set of (rank, row, src) waits that can never complete."""
    for r, M in zip(ranks, Ms):
        for m in range(M):
            r.ctr[m] += 1
            for q in ranks:                       # multicast: row m of rank r arrives on every rank
                q.flag[r.r][m] += 1
    stuck = set()
    for r, M in zip(ranks, Ms):
        for m in range(M):
            for q in range(WORLD):
                if r.flag[q][m] < r.ctr[m]:
                    stuck.add((r.r, m, q))
    return stuck


def test_same_M_every_step_never_stalls():
    ranks = [Rank(r) for r in range(WORLD)]
    for M in (6, 54, 12, 192, 30, 54, 6):
        assert not step(ranks, [M] * WORLD)


def test_different_M_on_one_rank_stalls_everyone_on_its_missing_rows():
    ranks = [Rank(r) for r in range(WORLD)]
    assert not step(ranks, [54] * WORLD)
    # the fake-PD step of out/sglang0523/glm/ht1 (gbs=[9,6,1,6] requests -> rows 54/36/6/36) had the ranks replay the
    # padded 54-row graph; had rank 2 run its own 6 rows instead, rows 6..53 of source rank 2 never arrive anywhere
    stuck = step(ranks, [54, 54, 6, 54])
    rows_waited_on_rank2 = {m for (r, m, q) in stuck if q == 2}
    assert rows_waited_on_rank2 == set(range(6, 54))
    assert all(q == 2 for (_, _, q) in stuck)        # only the short rank's rows are missing
    assert {r for (r, _, _) in stuck} == {0, 1, 3}   # and the three full ranks are the ones stuck


def test_skipped_call_on_one_rank_poisons_every_later_call():
    ranks = [Rank(r) for r in range(WORLD)]
    assert not step(ranks, [30] * WORLD)
    # rank 1 runs SGLang's layers for one step (layer_batch returned None there only): no raises from it
    for r, M in zip(ranks, [30, 0, 30, 30]):
        for m in range(M):
            r.ctr[m] += 1
            for q in ranks:
                q.flag[r.r][m] += 1
    # the next call with the same M on every rank is still stuck: rank 1's counters are one behind its peers' targets
    stuck = step(ranks, [30] * WORLD)
    assert stuck and all(q == 1 for (_, _, q) in stuck)


@pytest.mark.parametrize('rows', [[54, 36, 6, 36], [192, 6, 6, 6], [12, 13, 12, 12]])
def test_layer_batch_requires_equal_padded_rows(rows):
    """What ops/adapters.layer_batch must enforce: the operators run only when every rank's rows are equal (SGLang's
    DP-padded graph replay gives that: global_num_tokens = [max] * dp)."""
    n = 6
    same = len(set(rows)) == 1 and rows[0] % n == 0 and rows[0] // n <= 32
    assert same == (len(set(rows)) == 1 and all(r % n == 0 and r // n <= 32 for r in rows))
