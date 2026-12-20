"""Opt-in Linux acceleration. The server never imports CUDA or chooses a GPU.

One short-lived process owns one explicitly allowed GPU. Host and device
requests are bounded independently of dataset size. A failed worker can be
discarded without losing the HTTP server, its reviews or the CPU caches.
"""
import json
import mmap
import os
from pathlib import Path
import re
import select
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

MiB = 1 << 20
POOL = 128 * MiB
SHARED = 24 * MiB
IDLE = 10
MAX_ROWS = 8192
MAX_PAIRS = 65536
MAX_PLANE = 16 * MiB
MAX_CROPS = 128
CROP_SIDE = 96
MIN_FREE = 4096  # MiB, in addition to checking the free fraction
PCI = re.compile(r'(?:0000)?[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]', re.I)


def address(value):
    if not isinstance(value, str) or not PCI.fullmatch(value):
        raise ValueError('Use the physical PCI bus ID from nvidia-smi, such as 0000:01:00.0.')
    return value[-12:].lower()


def _probe(bus):
    """Fail closed on missing telemetry, a hot or busy card, or a device mask."""
    if sys.platform != 'linux':
        raise RuntimeError('CUDA helper requires Linux')
    fields = 'pci.bus_id,uuid,memory.free,memory.total,utilization.gpu,temperature.gpu'
    out = subprocess.check_output(['nvidia-smi', '--query-gpu=' + fields,
                                   '--format=csv,noheader,nounits'], timeout=2,
                                  stderr=subprocess.DEVNULL, text=True)
    for row in out.splitlines():
        pci, uuid, free, total, usage, temp = (part.strip() for part in row.split(','))
        if address(pci) != bus:
            continue
        if not re.fullmatch(r'GPU-[a-f0-9-]{36}', uuid, re.I):
            raise RuntimeError('Invalid GPU ID')
        if os.environ.get('CUDA_VISIBLE_DEVICES', uuid) != uuid:
            raise RuntimeError('The requested device is not explicitly visible')
        if (not max(MIN_FREE, int(total) // 4) <= int(free) <= int(total)
                or not 0 <= int(usage) < 25 or not 0 <= int(temp) < 78):
            raise RuntimeError('GPU busy or low on memory')
        return uuid
    raise RuntimeError('GPU not found')


# One warp evaluates one (candidate, example) pair. Fuse normalization,
# radial inner products, the 64-angle inverse Fourier series and the maximum.
# No particle-by-example-by-angle allocation and no cuFFT or BLAS workspaces.
_KERNEL = r"""
#include <cuda_fp16.h>
extern "C" __global__
void similarity(const half2 *z, const float2 *ref, const float2 *phase,
                float *out, int n) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= n) return;
    int lane = threadIdx.x & 31;
    int ex = blockIdx.y;
    float a = 0, b = 0, norm = 0;
    #pragma unroll
    for(int j=0; j<8; ++j) {
        int offset = j*32 + lane;
        float2 x = __half22float2(z[i*256 + offset]);
        float2 r = ref[ex*256 + offset];
        float re = x.x*r.x + x.y*r.y;
        float im = x.y*r.x - x.x*r.y;
        norm += x.x*x.x + x.y*x.y;
        #pragma unroll
        for(int k=8; k>0; k/=2) {
            re += __shfl_xor_sync(0xffffffff, re, k);
            im += __shfl_xor_sync(0xffffffff, im, k);
        }
        #pragma unroll
        for(int h=0; h<2; ++h) {
            int m = 2*j+h;
            float u = __shfl_sync(0xffffffff, re, 16*h);
            float v = __shfl_sync(0xffffffff, im, 16*h);
            float2 p = phase[m*32 + lane];
            float value = u*p.x + v*p.y;
            a += value;
            b += h ? -value : value;
        }
    }
    float best = fmaxf(a,b);
    #pragma unroll
    for(int k=16; k>0; k/=2) {
        norm += __shfl_xor_sync(0xffffffff, norm, k);
        best = fmaxf(best, __shfl_xor_sync(0xffffffff, best, k));
    }
    if (!lane) {
        float score = norm > 0 ? best / sqrtf(norm) : 0;
        out[ex*n+i] = isfinite(norm) ? fminf(1.f,fmaxf(-1.f,score)) : norm;
    }
}
"""


class _Kernel:
    def __init__(self, cp):
        self.cp = cp
        theta = -2 * np.pi * np.outer(np.arange(16), np.arange(32)) / 64
        self.phase = cp.asarray(np.stack([np.cos(theta), np.sin(theta)], axis=-1).astype('f4'))
        self.fn = cp.RawKernel(_KERNEL, 'similarity', backend='nvcc' if shutil.which('nvcc') else 'nvrtc')

    def __call__(self, vectors, refs):
        cp = self.cp
        n, m = len(vectors), len(refs)
        out = cp.empty((m, n), dtype=cp.float32)
        # Copy from the existing contiguous mapping directly. cp.asarray
        # allocates an extra pinned staging buffer for these host arrays.
        v = cp.empty(vectors.shape, dtype=vectors.dtype)
        r = cp.empty(refs.shape, dtype=refs.dtype)
        v.set(vectors)
        r.set(refs)
        self.fn(((n+3)//4, m), (128,), (v, r, self.phase, out, np.int32(n)))
        return out.get()


def _validate(op, n, m):
    if type(n) is not int or type(m) is not int:
        raise ValueError('Invalid batch dimensions')
    if op == 'score' and 1 <= n <= MAX_ROWS and 1 <= m <= 64 and n*m <= MAX_PAIRS:
        return
    if op == 'crop' and 1 <= n <= MAX_PLANE//4 and 1 <= m <= MAX_CROPS:
        return
    if op == 'bin' and 1 <= n <= MAX_PLANE//2 and 2 <= m <= 8:
        return
    raise ValueError('Batch exceeds GPU limits')


def _worker(bus, fd):
    """Private fixed-size memory and control pipe inherited from Inspector."""
    bus = address(bus)
    uuid = _probe(bus)
    with socket.socket(socket.AF_UNIX) as lock, mmap.mmap(fd, SHARED) as buf:
        # Linux abstract sockets disappear on exit, including abnormal exit.
        lock.bind('\0particle-inspector-' + uuid)
        os.environ['CUDA_VISIBLE_DEVICES'] = uuid
        os.environ['CUPY_GPU_MEMORY_LIMIT'] = str(POOL)
        # Prefer a driver-compatible local toolkit to a newer bundled NVRTC.
        toolkit = os.environ.get('INSPECTOR_CUDA_PATH') or os.environ.get('CUDA_PATH')
        if toolkit and (Path(toolkit) / 'bin/nvcc').is_file():
            os.environ['CUDA_PATH'] = toolkit
            os.environ['PATH'] = str(Path(toolkit)/'bin') + os.pathsep + os.environ.get('PATH', '')
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() != 1 or address(cp.cuda.Device(0).pci_bus_id) != bus:
            raise RuntimeError('Unexpected CUDA mapping')
        cp.get_default_memory_pool().set_limit(size=POOL)
        cp.cuda.set_pinned_memory_allocator(None)
        engine = _Kernel(cp)
        refreshed = time.monotonic()
        print('ready', flush=True)
        while select.select([sys.stdin], [], [], IDLE)[0]:
            line = sys.stdin.readline(256)
            if not line:
                break
            op, n, m, width, stride = json.loads(line)
            _validate(op, n, m)
            if time.monotonic()-refreshed >= 1:
                if _probe(bus) != uuid:
                    raise RuntimeError('Device changed')
                refreshed = time.monotonic()
            free, total = cp.cuda.runtime.memGetInfo()
            if free < max(MIN_FREE * MiB, total // 4):
                raise RuntimeError('Low device memory')
            start = time.monotonic()
            if op == 'score':
                x = np.ndarray((n, 16, 16, 2), 'f2', buffer=buf)
                refs = np.ndarray((m, 16, 16, 2), 'f4', buffer=buf, offset=n*1024)
                out = engine(x, refs)
            elif op == 'bin':
                from inspector_cuda_prep import bin_strip
                if type(stride) is not int or stride < 2*m or n % (stride*m):
                    raise ValueError('Invalid strip stride')
                x = np.ndarray((n//stride, stride), 'f2', buffer=buf)
                out = bin_strip(cp, x, m)
            else:
                from inspector_cuda_prep import crop_batch
                if type(stride) is not int or stride <= 0 or n % stride:
                    raise ValueError('Invalid plane stride')
                x = np.ndarray((n//stride, stride), 'f4', buffer=buf)
                centers = np.ndarray((m, 2), 'f8', buffer=buf, offset=n*4)
                out = crop_batch(cp, x, centers, width)
                if out is None or out.shape != (m, CROP_SIDE, CROP_SIDE):
                    raise ValueError('Unsupported crop')
            elapsed = time.monotonic()-start
            np.ndarray(out.shape, 'f4', buffer=buf)[:] = out
            # Synchronous transfer already completed. Never queue future batches.
            # Rest for twice the time of a typical burst, capped for compilation.
            time.sleep(min(.02, elapsed * 2))
            print(cp.get_default_memory_pool().total_bytes(), flush=True)


class Accelerator:
    """One shared helper per server. Contending requests use CPU immediately."""

    def __init__(self, bus, *, prepare=False):
        self.bus = address(bus)
        self.prepare = prepare
        self._lock = threading.Lock()
        self._proc = self._buf = None
        self._retry = 0.
        self._closed = False
        self.peak_pool = self.score_rows = self.crop_rows = self.bin_fields = 0

    def _read(self, timeout):
        if not select.select([self._proc.stdout], [], [], timeout)[0]:
            raise TimeoutError('CUDA helper timeout')
        line = self._proc.stdout.readline(128)
        if not line:
            raise RuntimeError('CUDA helper unavailable')
        return line.strip()

    def _stop(self):
        p, self._proc = self._proc, None
        if self._buf is not None:
            self._buf.close()
            self._buf = None
        if p is not None:
            p.stdin.close()
            try:
                p.wait(timeout=.4)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(timeout=2)
            finally:
                p.stdout.close()

    def _reap(self, proc):
        # An idle exit must also release the parent's shared RAM, pipes and
        # child process table entry, even if no subsequent search is made.
        proc.wait()
        with self._lock:
            if proc is self._proc:
                self._stop()

    def close(self):
        with self._lock:
            self._closed = True
            self._stop()

    def _start(self):
        if self._closed:
            raise RuntimeError('CUDA helper is closed')
        if self._proc and self._proc.poll() is None:
            return
        self._stop()
        # Anonymous RAM-backed mapping, never a shared file in a project.
        with tempfile.TemporaryFile(dir='/dev/shm') as storage:
            fd = storage.fileno()
            os.posix_fallocate(fd, 0, SHARED)
            self._buf = mmap.mmap(fd, SHARED)
            env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
            self._proc = subprocess.Popen([sys.executable, '-IB', str(Path(__file__).resolve()),
                                           self.bus, str(fd)], pass_fds=(fd,), env=env,
                                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        if self._read(10) != b'ready':
            raise RuntimeError('CUDA startup failed')
        threading.Thread(target=self._reap, args=(self._proc,), daemon=True,
                         name='inspector-cuda-reap').start()

    def _request(self, op, x, refs, width=0.):
        n = len(x) if op == 'score' else x.size
        m = refs if op == 'bin' else len(refs)
        _validate(op, n, m)
        if op == 'score':
            if (x.shape != (n,16,16,2) or x.dtype != np.float16 or
                    refs.shape != (m,16,16,2) or refs.dtype != np.float32):
                raise ValueError('Invalid score input')
            shape = (m, n)
        elif op == 'bin':
            if (x.ndim != 2 or x.dtype != np.float16 or x.shape[0] % m or x.shape[1] < 2*m):
                raise ValueError('Invalid bin input')
            shape = (x.shape[0] // m, x.shape[1] // m)
        elif (x.ndim != 2 or x.dtype != np.float32 or refs.shape != (m,2)
              or refs.dtype != np.float64 or not 0 < width <= 768):
            raise ValueError('Invalid crop input')
        else:
            shape = (m, CROP_SIDE, CROP_SIDE)
        self._start()
        size = x.nbytes
        np.ndarray(x.shape, x.dtype, buffer=self._buf)[:] = x
        if op != 'bin':
            np.ndarray(refs.shape, refs.dtype, buffer=self._buf, offset=size)[:] = refs
        self._proc.stdin.write((json.dumps([op, n, m, width, x.shape[1]])+'\n').encode())
        self.peak_pool = max(self.peak_pool, int(self._read(10)))
        out = np.ndarray(shape, 'f4', buffer=self._buf).copy()
        if not np.isfinite(out).all():
            raise ValueError('Nonfinite device result')
        return out

    def _fallback(self, error):
        self._stop()
        self._retry = time.monotonic()+60.
        print(f'Inspector CUDA unavailable ({type(error).__name__}). Continuing on CPU.', file=sys.stderr)

    def _active(self):
        proc = self._proc
        return proc is not None and proc.poll() is None

    def _warm(self, op):
        """Called with the lock held. Compile off the request and loader threads."""
        def start():
            try:
                if self._closed or time.monotonic() < self._retry:
                    return
                if op == 'score':
                    self._request(op, np.zeros((1, 16, 16, 2), 'f2'), np.zeros((1, 16, 16, 2), 'f4'))
                else:
                    self._request(op, np.zeros((128, 128), 'f4'), np.full((1, 2), 64., 'f8'), 112.)
            except Exception as exc:
                self._fallback(exc)
            finally:
                self._lock.release()
        try:
            threading.Thread(target=start, daemon=True, name='inspector-cuda-start').start()
        except RuntimeError:
            self._lock.release()

    def ranker(self, rows):
        """Let the first small query run on CPU while warming up for feedback."""
        import inspector_rank as rank
        if rows < 16384 or self._closed or time.monotonic() < self._retry:
            return rank.rank
        if rows < 262144 and not self._active():
            if self._lock.acquire(False):
                self._warm('score')
            return rank.rank
        return self.rank

    def status(self):
        return dict(active=self._active(), cooling_down=time.monotonic() < self._retry,
                    preparation=self.prepare, pool_peak_bytes=self.peak_pool,
                    scored=self.score_rows, cropped=self.crop_rows, binned=self.bin_fields)

    def bin_raw(self, plane, factor):
        """Never stage a whole native micrograph. Drop partial bins at both edges."""
        if (not self.prepare or self._closed or time.monotonic() < self._retry
                or not isinstance(factor, (int, np.integer)) or not 2 <= factor <= 8
                or plane.ndim != 2 or plane.dtype != np.float16 or not plane.flags.c_contiguous):
            return None
        factor = int(factor)
        h, w = plane.shape
        bh, bw = h // factor, w // factor
        if not bh or bw < 2:
            return None
        rows = MAX_PLANE // (w * 2 * factor)
        if not rows or not self._lock.acquire(False):
            return None
        if not self._active():
            self._warm('crop')  # Same compiled module as binning.
            return None
        try:
            out = np.empty((bh, bw), np.float32)
            for i in range(0, bh, rows):
                end = min(i + rows, bh)
                out[i:end] = self._request('bin', plane[i*factor:end*factor], factor)
            self.bin_fields += 1
            return out
        except Exception as exc:
            self._fallback(exc)
            return None
        finally:
            self._lock.release()

    def crops(self, plane, entries, width):
        if not self.prepare or self._closed or time.monotonic() < self._retry:
            return None
        from inspector_cuda_prep import eligible
        if not eligible(plane, len(entries), width) or not self._lock.acquire(False):
            return None
        if not self._active():
            self._warm('crop')
            return None
        try:
            if self._closed or time.monotonic() < self._retry:
                return None
            xy = np.asarray([center for _, center in entries], dtype='f8')
            result = self._request('crop', plane, xy, float(width))
            self.crop_rows += len(entries)
            return result
        except Exception as exc:
            self._fallback(exc)
            return None
        finally:
            self._lock.release()

    def rank(self, descriptors, positive, negative, *, on_batch=None):
        """CPU feedback fit, streaming GPU similarities, bounded host outputs."""
        import inspector_rank as rank
        z = rank._checked(descriptors)
        ids, p = rank.example_indices(len(z), positive, negative)
        if (z.dtype != np.float16 or self._closed or time.monotonic() < self._retry
                or not self._lock.acquire(False)):
            return rank.rank(z, positive, negative, on_batch=on_batch)
        try:
            scorer = rank.Scorer(z[ids], p)
            refs = rank._decode(z[ids]).view('f4').reshape(len(ids),16,16,2)
            result = np.empty(len(z), dtype='f4')
            step = min(MAX_ROWS, MAX_PAIRS // len(ids))
            for start in range(0, len(z), step):
                sl = slice(start, min(len(z), start+step))
                try:
                    values = self._request('score', z[sl], refs)
                    self.score_rows += len(z[sl])
                except Exception as exc:
                    self._fallback(exc)
                    # Keep progress monotonic and avoid reporting any row twice.
                    for part, values in rank._blocks(z[start:], scorer._refs):
                        ix = slice(start+part.start, start+part.stop)
                        result[ix] = rank._score(values, scorer._weights, p)
                        if on_batch is not None:
                            on_batch(ix, result[ix])
                    return result
                result[sl] = rank._score(values, scorer._weights, p)
                if on_batch is not None:
                    on_batch(sl, result[sl])
            return result
        finally:
            self._lock.release()


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        _worker(sys.argv[1], int(sys.argv[2]))
    except Exception as exc:
        print(f'Inspector GPU worker stopped ({type(exc).__name__}).', file=sys.stderr)
        sys.exit(1)
