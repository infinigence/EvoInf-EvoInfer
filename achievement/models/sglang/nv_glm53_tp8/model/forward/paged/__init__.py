"""The paged route for multi-request batches (GLM53_KV_ROUTE=paged): SGLang's own PagedTokenToKVPoolAllocator, radix
cache and HiCache, operators that take the page table and per-request lengths (selections as physical slots,
SGLang's format), up to a 1M context. With GLM53_FUSED=0 the model classes bind nothing: the stock A/B baseline.

Route-independent glue (nv_glm53_tp8/ops: weights, pools, moe / ffn wrappers) is shared with bs1.
"""
