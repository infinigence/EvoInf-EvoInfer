import cutlass
import cutlass.cute as cute
from cutlass import Int32

from .idx_scores import nspans


class ScorePlan:
    def __init__(self, multiprocessors: int, rows: int = 6):
        self.multiprocessors = multiprocessors
        self.rows = rows

    @cute.jit
    def __call__(self, lengths: cute.Tensor, schedule: cute.Tensor, requests: Int32, stream):
        self.kernel(lengths, schedule, requests).launch(grid=[1, 1, 1], block=[256, 1, 1], stream=stream)

    @cute.kernel
    def kernel(self, lengths: cute.Tensor, schedule: cute.Tensor, requests: Int32):
        thread, _, _ = cute.arch.thread_idx()
        lane = cute.arch.lane_idx()
        allocator = cutlass.utils.SmemAllocator()
        prefix = allocator.allocate_tensor(Int32, cute.make_layout((64,)), 16)
        if thread < 64:
            spans = Int32(0)
            if thread < requests:
                spans = nspans(lengths[thread] + self.rows)
            for step in cutlass.range_constexpr(5):
                previous = cute.arch.shuffle_sync_up(spans, offset=1 << step, mask=-1, mask_and_clamp=0)
                if lane >= 1 << step:
                    spans = spans + previous
            prefix[thread] = spans
        cute.arch.barrier()
        if thread < self.multiprocessors:
            first_total = prefix[31]
            total = first_total + prefix[63]
            start = thread * total // self.multiprocessors
            stop = (thread + 1) * total // self.multiprocessors
            request = Int32(0)
            span = Int32(0)
            count = Int32(0)
            if start < stop:
                lower = Int32(0)
                upper = requests
                while lower < upper:
                    middle = (lower + upper) // 2
                    cumulative = prefix[middle]
                    if middle >= 32:
                        cumulative = cumulative + first_total
                    if cumulative <= start:
                        lower = middle + 1
                    else:
                        upper = middle
                request = lower
                prior = Int32(0)
                if request > 0:
                    prior = prefix[request - 1]
                    if request > 32:
                        prior = prior + first_total
                cumulative = prefix[request]
                if request >= 32:
                    cumulative = cumulative + first_total
                span = start - prior
                count = cumulative - prior
            work = cute.make_rmem_tensor((4,), Int32)
            work[0], work[1], work[2], work[3] = request, span, count, stop - start
            cute.autovec_copy(work, cute.make_tensor((schedule.iterator + thread * 4).align(16),
                                                    cute.make_layout((4,))))
