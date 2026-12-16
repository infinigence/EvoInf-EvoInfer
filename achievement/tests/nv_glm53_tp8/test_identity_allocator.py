"""CPU checks of the identity allocator: slot == BASE + position for one request, the paged interface SGLang's
scheduler uses (alloc_extend / alloc_decode / free / alloc), and the single-request guard."""
import torch

from nv_glm53_tp8.mem.layout import BASE
from nv_glm53_tp8.config import PAGE_SIZE
from nv_glm53_tp8.mem.identity_allocator import IdentityAllocator


class _NoPool:
    pass


def make(capacity=8 * PAGE_SIZE):
    return IdentityAllocator(capacity, PAGE_SIZE, torch.uint8, torch.device('cpu'), _NoPool())


def t(*v):
    return torch.tensor(v, dtype=torch.int64)


def test_extend_then_decode_is_identity():
    a = make()
    slots = a.alloc_extend(t(0), t(0), t(100), t(100), t(-1), 100)
    assert torch.equal(slots, BASE + torch.arange(100))
    assert a.held == {1, 2}
    s = a.alloc_decode(t(101), t(101), t(BASE + 99))
    assert torch.equal(s, t(BASE + 100))
    # verify of k + 1 = 5 rows past the committed length, as eagle_prepare_for_verify asks
    s = a.alloc_extend(t(101), t(101), t(106), t(106), t(BASE + 100), 5)
    assert torch.equal(s, BASE + torch.arange(101, 106))
    assert a.available_size() == (8 - 2) * PAGE_SIZE


def test_free_releases_pages_and_alloc_restarts_at_page_one():
    a = make()
    slots = a.alloc_extend(t(0), t(0), t(130), t(130), t(-1), 130)
    a.free(slots)
    assert a.held == set() and a.available_size() == 8 * PAGE_SIZE
    # HiCache load-back of a 128-row prefix into the empty active segment lands on BASE + arange
    assert torch.equal(a.alloc(2 * PAGE_SIZE), BASE + torch.arange(2 * PAGE_SIZE))


def test_segment_frees_of_a_chunked_request():
    """ChunkCache frees a finished request through free_kv_row -> free_segments -> free_segment; the row's ranges
    may split inside a page, and a page shared by two segments is freed once."""
    a = make()
    slots = a.alloc_extend(t(0), t(0), t(200), t(200), t(-1), 200)
    a.free_segments([(slots[:100], 0), (slots[100:], 100)])
    assert a.held == set()


def test_spec_decode_over_allocation_extends_page_aligned():
    """eagle_prepare_for_decode extends the allocation from the page-aligned allocated length to the next one."""
    a = make()
    a.alloc_extend(t(0), t(0), t(100), t(100), t(-1), 100)            # pages 1, 2 (positions 0..127)
    s = a.alloc_extend(t(128), t(128), t(192), t(192), t(BASE + 127), 64)
    assert torch.equal(s, BASE + torch.arange(128, 192)) and a.held == {1, 2, 3}


def test_capacity_is_the_active_segment():
    a = make()
    assert a.alloc_extend(t(0), t(0), t(8 * PAGE_SIZE + 1), t(8 * PAGE_SIZE + 1), t(-1), 8 * PAGE_SIZE + 1) is None


def test_a_second_request_is_refused():
    a = make()
    a.alloc_extend(t(0), t(0), t(10), t(10), t(-1), 10)
    try:
        a.alloc_extend(t(0), t(0), t(10), t(10), t(-1), 10)
    except AssertionError as e:
        assert 'second request' in str(e)
    else:
        raise AssertionError('two requests on the identity allocator')
