"""The whole MTP draft step of the GLM-5.3-NVFP4 checkpoint (the BF16 NextN layer 78, TP8) as one operator: the
embedding and eh glue, the input seam, the attention block with its indexer, the post-attention seam, the BF16 MoE
and the output seam with shared_head.norm -- 17 PDL-chained CuTe-DSL launches, the three all-reduces as lamport
one-shots over NVLS multicast (comm.py, torch symmetric memory), M = 1..6.

    prepare(draft)                                  once per rank, all ranks together: weights re-laid out, buffers,
                                                    symmetric seam memory, kernels compiled
    run(draft, ids, positions, prev_hidden) -> hidden [M, 6144] BF16, both cache rows written at ``positions``
    selection(draft, M) -> the rows' top-2048 selection [M, 2048] int32 (-1 padded) the last ``run`` made: a view of
                                                    the operator's own buffer, which only the next ``run`` overwrites
                                                    (engine-side, as ffn_verify.rearm: the MTP index share hands it
                                                    to the round's chain steps, glm52/draft.py)

``DraftModel.decode_forward`` at batch 1 is what it replaces, row for row (the per-row gate of its task: relative L2
<= 2 %, not bit-exact; the eh_proj product and the input seam are bit-exact by construction).
"""
from .kernel import _get, prepare, run  # noqa: F401

ROWS_M = tuple(range(1, 7))          # the row counts one call serves (kernel.run asserts 1 <= M <= 6)


def selection(draft, M):
    return _get(draft).sel[:M]
