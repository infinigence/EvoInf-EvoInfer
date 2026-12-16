"""Virtual-address windows over symmetric memory (CUDA VMM), built once in ``prepare``.

A window is one reserved VA range cut into eight chunks of ``span`` bytes; chunk p maps ``size`` bytes of some
rank's physical allocation.  The DCP send window of rank r maps chunk p onto block r of rank p's receive buffer, so
a kernel that writes the classic [8 peers, ...] send layout with a peer stride of ``span`` bytes stores every
record straight into its owner's memory over NVLink (no all-to-all pass).  The receive window maps chunk s onto
block s of this rank's own buffer, giving the receiver the same peer stride.

The physical allocations are torch symmetric-memory buffers (rendezvoused over the benchmark's group); every peer
buffer is already mapped into this process, so ``cuMemRetainAllocationHandle`` on its address yields the handle to
map again.  A buffer's address is the start of its allocation (torch maps each block whole, from offset 0).
"""
from __future__ import annotations

import ctypes
import os

import cuda.bindings.driver as drv

GRANULE = 2 << 20


def _ok(result):
    if isinstance(result, tuple):
        err, rest = result[0], result[1:]
    else:
        err, rest = result, ()
    if err != drv.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA driver call failed: {err}")
    if len(rest) == 1:
        return rest[0]
    return rest


class Window:
    """``chunks[p] = (source, offset, size)``: chunk p of the window maps ``size`` bytes starting ``offset`` bytes
    into an allocation: ``source`` is an address previously mapped in this process (the start of its allocation;
    its handle is retained) or ``("handle", h)`` for an allocation handle the caller holds."""

    def __init__(self, device_index: int, span: int, chunks):
        assert span % GRANULE == 0
        self.span = span
        self.count = len(chunks)
        self.size = span * self.count
        self.base = int(_ok(drv.cuMemAddressReserve(self.size, GRANULE, 0, 0)))
        self.mapped = []
        access = drv.CUmemAccessDesc()
        access.location.type = drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        access.location.id = device_index
        access.flags = drv.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        for p, (source, offset, size) in enumerate(chunks):
            assert offset % GRANULE == 0 and size % GRANULE == 0
            target = self.base + p * span
            if isinstance(source, tuple):
                _ok(drv.cuMemMap(target, size, offset, source[1], 0))
            else:
                handle = _ok(drv.cuMemRetainAllocationHandle(source))
                try:
                    _ok(drv.cuMemMap(target, size, offset, handle, 0))
                finally:
                    _ok(drv.cuMemRelease(handle))
            _ok(drv.cuMemSetAccess(target, size, [access], 1))
            self.mapped.append((target, size))

    def close(self):
        for target, size in self.mapped:
            drv.cuMemUnmap(target, size)
        self.mapped = []
        if self.base:
            drv.cuMemAddressFree(self.base, self.size)
            self.base = 0


def _exchange_fds(rank, world, cpu_group, fd, tag):
    """Every rank's file descriptor (SCM_RIGHTS over abstract Unix sockets; names exchanged on ``cpu_group``)."""
    import socket
    import torch.distributed as dist
    name = f"\0k3vmm-{tag}-{os.getpid()}"
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(name)
    srv.listen(world)
    names = [None] * world
    dist.all_gather_object(names, name, group=cpu_group)
    for p in range(world):
        if p != rank:
            c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            c.connect(names[p])
            socket.send_fds(c, [rank.to_bytes(4, "little")], [fd])
            c.close()
    got = {rank: fd}
    for _ in range(world - 1):
        conn, _ = srv.accept()
        msg, fds, _, _ = socket.recv_fds(conn, 16, 1)
        got[int.from_bytes(msg[:4], "little")] = fds[0]
        conn.close()
    srv.close()
    dist.barrier(group=cpu_group)
    return [got[p] for p in range(world)]


def _alltoall_fds(rank, world, cpu_group, fds_out, tag):
    """``fds_in[p]`` = the descriptor rank p sent to this rank (``fds_out[q]`` goes to rank q; SCM_RIGHTS over
    abstract Unix sockets, the socket names exchanged on ``cpu_group``)."""
    import socket
    import torch.distributed as dist
    name = f"\0k3vmm-{tag}-{os.getpid()}"
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(name)
    srv.listen(world)
    names = [None] * world
    dist.all_gather_object(names, name, group=cpu_group)
    for q in range(world):
        if q != rank:
            c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            c.connect(names[q])
            socket.send_fds(c, [rank.to_bytes(4, "little")], [fds_out[q]])
            c.close()
    got = {rank: fds_out[rank]}
    for _ in range(world - 1):
        conn, _ = srv.accept()
        msg, fds, _, _ = socket.recv_fds(conn, 16, 1)
        got[int.from_bytes(msg[:4], "little")] = fds[0]
        conn.close()
    srv.close()
    dist.barrier(group=cpu_group)
    return [got[p] for p in range(world)]


def _device_prop(dev):
    prop = drv.CUmemAllocationProp()
    prop.type = drv.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = dev
    prop.requestedHandleTypes = drv.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
    return prop


class PosixBlocks:

    def __init__(self, target, block_bytes, tag="blocks"):
        dev = target.device.index
        fd_type = drv.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
        prop = _device_prop(dev)
        gran = int(_ok(drv.cuMemGetAllocationGranularity(
            prop, drv.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM)))
        self.size = -(-block_bytes // gran) * gran
        self.mine = [_ok(drv.cuMemCreate(self.size, prop, 0)) for _ in range(8)]
        out = [int(_ok(drv.cuMemExportToShareableHandle(h, fd_type, 0))) for h in self.mine]
        fds_in = _alltoall_fds(target.rank, 8, target.cpu_group, out, tag)
        self.theirs = [self.mine[p] if p == target.rank else
                       _ok(drv.cuMemImportFromShareableHandle(fds_in[p], fd_type)) for p in range(8)]
        for p in range(8):
            if p != target.rank:
                os.close(fds_in[p])
        for q in range(8):
            os.close(out[q])


class PosixBuffer:
    """A receive buffer allocated here (cuMemCreate, POSIX-FD exportable) and every rank's imported, without torch
    symmetric memory: ``handles[p]`` maps rank p's allocation; ``base`` is this rank's own mapping."""

    def __init__(self, target, nbytes, tag="recv"):
        dev = target.device.index
        fd_type = drv.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
        prop = drv.CUmemAllocationProp()
        prop.type = drv.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location.type = drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        prop.location.id = dev
        prop.requestedHandleTypes = fd_type
        self.size = -(-nbytes // GRANULE) * GRANULE
        own = _ok(drv.cuMemCreate(self.size, prop, 0))
        fd = int(_ok(drv.cuMemExportToShareableHandle(own, fd_type, 0)))
        fds = _exchange_fds(target.rank, 8, target.cpu_group, fd, tag)
        self.handles = [own if p == target.rank else _ok(drv.cuMemImportFromShareableHandle(fds[p], fd_type))
                        for p in range(8)]
        for p in range(8):
            if p != target.rank:
                os.close(fds[p])
        os.close(fd)
        self.local = Window(dev, self.size, [(("handle", own), 0, self.size)])
        self.base = self.local.base


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int), ("device_id", ctypes.c_int)]


class _DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class _DLTensor(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("device", _DLDevice), ("ndim", ctypes.c_int),
                ("dtype", _DLDataType), ("shape", ctypes.POINTER(ctypes.c_int64)),
                ("strides", ctypes.POINTER(ctypes.c_int64)), ("byte_offset", ctypes.c_uint64)]


class _DLManagedTensor(ctypes.Structure):
    pass


_DELETER = ctypes.CFUNCTYPE(None, ctypes.POINTER(_DLManagedTensor))
_DLManagedTensor._fields_ = [("dl_tensor", _DLTensor), ("manager_ctx", ctypes.c_void_p), ("deleter", _DELETER)]
_NOOP = _DELETER()           # NULL: torch skips a null deleter
_KEEP = []          # the DLPack structures stay alive with the process (the windows never move)


def tensor(address: int, elements: int, dtype, device_index: int):
    """A flat torch tensor on ``cuda:device_index`` over raw device memory (a DLPack capsule; no ownership).
    torch would take the device of a window from its first physical page (a peer's) through
    ``__cuda_array_interface__``; the capsule names it."""
    import torch
    from torch.utils.dlpack import from_dlpack
    code, bits = {torch.bfloat16: (4, 16), torch.float32: (2, 32), torch.int32: (0, 32), torch.uint8: (1, 8),
                  torch.int64: (0, 64)}[dtype]
    shape = (ctypes.c_int64 * 1)(elements)
    managed = _DLManagedTensor()
    managed.dl_tensor.data = address
    managed.dl_tensor.device = _DLDevice(2, device_index)          # kDLCUDA
    managed.dl_tensor.ndim = 1
    managed.dl_tensor.dtype = _DLDataType(code, bits, 1)
    managed.dl_tensor.shape = shape
    managed.dl_tensor.strides = None
    managed.dl_tensor.byte_offset = 0
    managed.manager_ctx = None
    managed.deleter = _NOOP
    _KEEP.append((shape, managed))
    capsule_new = ctypes.pythonapi.PyCapsule_New
    capsule_new.restype = ctypes.py_object
    capsule_new.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    capsule = capsule_new(ctypes.addressof(managed), b"dltensor", None)
    return from_dlpack(capsule)
