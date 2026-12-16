"""The batch-1 route (GLM53_KV_ROUTE=identity, the default): one running request, its token p at KV slot BASE + p,
so the fused operators (nv_glm53_tp8/ops/fused/nvfp4) address the caches by position. Up to a 1M context: attn_full's
contiguous plan to 128k, attn_full_1m's rank-sliced plan past it (mem/layout.op_capacity, route.modes).

  hooks.py        what the plugin entry point installs into SGLang: the KV hooks (mem/hooks.py), the graph gate,
                  the long-plan graphs, the one-graph round
  route.py        which forwards are the route's (batch1), the capacity limit, the short / long indexer mode
  loop.py         TargetRoute (the layer loop) and DraftRoute (mtp_draft / mtp_chain), built by model/glm_dsa.py
  spec_round.py   a whole EAGLE v2 decode round as one CUDA graph
  paged/          the paged multi-request route (GLM53_KV_ROUTE=paged)

The operators it binds are in ops/; the KV slot layout, the allocator and the prefix cache in mem/.
Launch with ``--max-running-requests 1 --cuda-graph-bs 1`` (scripts/nv_glm53_tp8/launch.sh); everything else goes to SGLang.
"""
