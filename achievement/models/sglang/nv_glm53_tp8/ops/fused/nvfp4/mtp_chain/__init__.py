"""The MTP chain step of the GLM-5.3-NVFP4 checkpoint (the BF16 NextN layer 78, TP8) under the index share as one
operator: a draft step handed the refresh row's top-2048 (``index_share_for_mtp_iteration``) -- the eh glue, the three
seams as lamport one-shots over NVLS multicast, the MLA over exactly the handed selection (no indexer: no index query,
key, key store, score or top-k), the BF16 MoE and shared_head.norm.

    prepare(draft)                                           once per rank, all ranks together: weights re-laid out,
                                                             buffers, symmetric seam memory, kernels compiled
    run(draft, ids, positions, prev_hidden, selection) -> hidden [1, 6144] BF16; the MLA row written at ``positions``,
                                                             the index cache left alone (as the reuse branch does)

``DraftModel.decode_forward(..., selection=seed)`` at one row is what it replaces (the per-row gate of its task:
relative L2 against that baseline, not bit-exact).
"""
from .kernel import prepare, run  # noqa: F401

ROWS_M = (1,)
