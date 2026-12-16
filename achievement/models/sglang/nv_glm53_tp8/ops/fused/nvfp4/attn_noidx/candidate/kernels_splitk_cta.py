"""CTA-coherent split-K publication, shared by qkv and its isolated witness."""
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32
from cutlass.cute import experimental as cx


@cute.jit
def cta_arrive(sem: cute.Tensor, tile: Int32, tid: Int32, vote: cute.Tensor):
    # Each participant publishes its own preceding global partial stores.
    # Barrier 1 has exactly the four epilogue warps, never the DMA/MMA warps.
    cute.arch.fence_acq_rel_gpu()
    cute.arch.barrier(barrier_id=1, number_of_threads=128)
    if tid == 0:
        vote[0] = cute.arch.atomic_add(sem.iterator + tile * 128, Int32(1),
                                       sem="acq_rel", scope="gpu")
    # The leader's acquire sees the entire chain of split publications.
    # This barrier broadcasts both the election and that acquired visibility.
    cute.arch.barrier(barrier_id=1, number_of_threads=128)
    cute.arch.fence_acq_rel_gpu()
    return vote[0]


@cute.jit
def cta_rearm(sem: cute.Tensor, tile: Int32, tid: Int32):
    # Only the winning CTA enters; finish every output store before reset.
    cute.arch.barrier(barrier_id=1, number_of_threads=128)
    if tid == 0:
        sem[tile * 128] = Int32(0)


class SplitKPublicationWitness:
    """Same helpers and epilogue warp IDs; cross-thread reads test publication.

    The source contains exact integer-valued FP32 partials from the CPU.
    A permutation sends every consumer to another producer's payload.
    Counts and per-element split IDs expose duplicate/mixed output writers.
    """
    def __init__(self, tiles=41, splits=3, elements=1024, delayed_split=-1):
        self.tiles, self.splits, self.elements = tiles, splits, elements
        self.delayed_split = delayed_split
        assert elements % 128 == 0

    @cute.experimental.jit
    def __call__(self, source: cute.Tensor, part: cute.Tensor, sem: cute.Tensor,
                 output: cute.Tensor, counts: cute.Tensor, owners: cute.Tensor,
                 stream):
        self.kernel(source, part, sem, output, counts, owners).launch(
            grid=(self.tiles, self.splits, 1), block=(256, 1, 1),
            smem=1024, stream=stream)

    @cute.experimental.kernel
    def kernel(self, source: cute.Tensor, part: cute.Tensor, sem: cute.Tensor,
               output: cute.Tensor, counts: cute.Tensor, owners: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        tile, split, _ = cute.arch.block_idx()
        vote = cx.allocate(Int32, cute.AddressSpace.smem, cute.make_layout(1), alignment=4)
        if tid >= 128:
            epi = tid - 128
            if cutlass.const_expr(self.delayed_split >= 0):
                if split == self.delayed_split:
                    # A bounded local delay, never a wait on another CTA.
                    # Warp-dependent arrival skew tests all four participants.
                    start = cute.arch.globaltimer()
                    now = cute.arch.globaltimer()
                    delay = (epi // 32 + 1) * 5000
                    while now - start < delay:
                        now = cute.arch.globaltimer()
            for i in cutlass.range_constexpr(self.elements // 128):
                j = epi + i * 128
                offset = (tile * self.splits + split) * self.elements + j
                part[offset] = source[offset]
            old = cta_arrive(sem, tile, epi, vote)
            if old == self.splits - 1:
                for i in cutlass.range_constexpr(self.elements // 128):
                    j = (epi + 17) % 128 + i * 128
                    value = part[(tile * self.splits) * self.elements + j]
                    for s in cutlass.range_constexpr(self.splits - 1):
                        value = value + part[(tile * self.splits + s + 1) * self.elements + j]
                    offset = tile * self.elements + j
                    output[offset] = value
                    owners[offset] = split
                    cute.arch.atomic_add(counts.iterator + offset, Int32(1), sem="relaxed", scope="gpu")
                cta_rearm(sem, tile, epi)
