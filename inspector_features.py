"""Resumable, source-specific feature cache for Particle Inspector (macOS/Linux)."""
from collections import OrderedDict, deque
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import fcntl
from hashlib import sha256
import json
import math
from pathlib import Path
from shutil import disk_usage
from threading import Condition, Event, Lock, Thread
from time import monotonic

import numpy as np

from inspector_images import checked_center
from inspector_rank import DEFAULT_RADII, DESCRIPTOR_DTYPE, DESCRIPTOR_SHAPE, METRICS, describe


# Bump when the crop sampling, preprocessing or descriptor algorithm changes.
_VERSION = 3
_BATCH = 128
_FIRST_BATCH = 8
_FIELDS_PER_BATCH = 4
_EDIT_LIMIT = 16384  # 16 MiB of vectors, plus keys and metrics.
_MEASUREMENT_LIMIT = 16384
_MAX_MEASUREMENTS = 131072  # Up to 4.5 MiB of binary rows and metrics to catch up.
_ROW = np.dtype([('vector', DESCRIPTOR_DTYPE, DESCRIPTOR_SHAPE),
                 ('metrics', np.float32, (len(METRICS),)), ('problem', np.uint32)])


def _load(path, n, mode):
    """Reject incomplete, wrong-sized and outdated caches without using pickle."""
    if not path.exists():
        return None
    try:
        data = np.lib.format.open_memmap(path, mode='r')
        if (data.dtype == _ROW and data.shape == (n,)
                and data.offset + data.nbytes == path.stat().st_size):
            # Opening directly with r+ would extend a truncated file.
            return data if mode == 'r' else np.lib.format.open_memmap(path, mode=mode)
    except (OSError, EOFError, ValueError, TypeError):
        pass
    return None


def _checkpoint_count(marker, n):
    try:
        count = int(marker.read_text())
    except (OSError, ValueError):
        return -1
    return count if 0 <= count <= n else -1


def _stream_rows(fields, order, start, stop):
    """Bound latency for sparse sources without breaking stable field order."""
    while start < stop:
        limit = min(_FIRST_BATCH, _BATCH) if start == 0 else _BATCH
        rows = order[start:min(start + limit, stop)]
        if len(rows) > _FIELDS_PER_BATCH:
            ids = fields[rows]
            changes = np.flatnonzero(ids[1:] != ids[:-1])
            if len(changes) >= _FIELDS_PER_BATCH:
                rows = rows[:changes[_FIELDS_PER_BATCH - 1] + 1]
        yield rows
        start += len(rows)


class _YieldBuild(Exception):
    """Checkpoint the background pass and release the cache for a search."""


def _edited_stream(on_batch, edits):
    """Substitute vectors in a private batch, including checkpoint replays."""
    def emit(rows, vectors):
        patched = None
        for index, row in enumerate(rows):
            if row in edits:
                if patched is None:
                    patched = vectors.copy()
                patched[index] = edits[row][0]
        on_batch(rows, vectors if patched is None else patched)
    return emit


class Features:
    def __init__(self, src, images, directory):
        self.src, self.images = src, images
        self.directory = Path(directory)
        self.lock = Lock()
        self._edit_lock = Lock()
        self._edits = OrderedDict()
        self._order = np.argsort(src['fields'], kind='stable').astype(np.int32)
        self._order.flags.writeable = False
        fields = np.asarray(src['fields'])[self._order]
        self._starts = np.flatnonzero(np.r_[True, fields[1:] != fields[:-1]]) if len(fields) else np.empty(0, int)
        self._restored = set()
        self._publishing = None

    def _diameter(self, kind, diameter):
        diameter = float(diameter)
        if kind not in self.src['sources'] or not math.isfinite(diameter) or diameter <= 0:
            raise ValueError('Choose an available image source and a positive finite diameter.')
        return diameter

    def first_rows(self):
        """One pick per occupied field, in source field order."""
        return self._order[self._starts]

    def _target(self, kind, diameter):
        params = [_VERSION, self.src['identity'], self.src.get('source_revision'), len(self._order), kind, diameter.hex(),
                  _ROW.descr, METRICS, DEFAULT_RADII]
        digest = sha256(json.dumps(params).encode()).hexdigest()
        return self.directory / f'features-{digest}.npy'

    def _restore(self, data, kind, count):
        """A problem covers a whole field. Read one committed row per field."""
        if not count or kind in self._restored:
            return
        first = self._order[self._starts[:np.searchsorted(self._starts, count)]]
        codes = data['problem'][first]
        for j in np.flatnonzero(codes):
            self.images.remember_problem(int(self.src['fields'][first[j]]), kind, int(codes[j]))
        if count == len(self._order):
            self._restored.add(kind)

    def _describe(self, rows, kind, diameter, centers=None):
        """Describe only usable crops, retaining every particle's source row."""
        codes = np.zeros(len(rows), dtype=np.uint8)
        crops = self.images.crops(rows, kind, diameter=diameter, centers=centers, problems=codes)
        if not codes.any():
            return (*describe(crops), codes)
        usable = codes == 0
        # The scoring kernels require finite input. The separate problem
        # code masks these placeholders from all scores and exemplars.
        vectors = np.zeros((len(rows), *DESCRIPTOR_SHAPE), dtype=DESCRIPTOR_DTYPE)
        metrics = {name: np.full(len(rows), np.nan, dtype=np.float32) for name in METRICS}
        if usable.any():
            good, values = describe(crops[usable])
            vectors[usable] = good
            for name in METRICS:
                metrics[name][usable] = values[name]
        return vectors, metrics, codes

    def _snapshot(self, target, done):
        """Pin a readable prefix without waiting for a build or starting one."""
        n = len(self._order)
        marker = target.with_suffix('.count')
        active = self._publishing
        if active is not None and active[0] == target:
            # This tuple is published only after all columns have been written.
            # Never apply an old progress count to a newly created staging file.
            _, data, committed = active
            return data, min(committed, max(done, _checkpoint_count(marker, n)))
        # Another process may be preparing this source. Its marker is replaced
        # atomically after flushing. The writer never rewrites this prefix.
        count = _checkpoint_count(marker, n)
        if count > 0:
            data = _load(target.with_suffix('.partial'), n, 'r')
            if data is not None and _checkpoint_count(marker, n) >= count:
                return data, count
        # Check the final name last in case the writer renamed it while opening.
        data = _load(target, n, 'r')
        return data, n if data is not None else 0

    def available(self, kind, diameter):
        """How many rows can a newly opened review read without starting work?"""
        data, count = self._snapshot(self._target(kind, float(diameter)), 0)
        self._restore(data, kind, count)
        return count

    def measurements(self, kind, diameter, start, *, done=0, centers=None, limit=None):
        """Read the next bounded slice in stable field order. Return source row IDs.

        done is local preparation progress for this bank. A reader in a separate
        server can only advance to published checkpoints or the finished file.
        """
        diameter = self._diameter(kind, diameter)
        if any(type(value) is not int or not 0 <= value <= len(self._order) for value in (start, done)):
            raise ValueError('Invalid measurement offset.')
        if limit is None:
            limit = _MEASUREMENT_LIMIT
        if type(limit) is not int or not 1 <= limit <= _MAX_MEASUREMENTS:
            raise ValueError('Invalid measurement batch size.')
        data, available = self._snapshot(self._target(kind, diameter), done)
        if start > available:
            start = 0
        rows = self._order[start:min(available, start + limit)]
        if len(rows) and self.src.get('verify_images'):
            self.images.verify(kind, np.unique(self.src['fields'][rows]))
        # Advanced indexing copies only metrics, keeping edits private and
        # allowing the writer to finish or rename its map during serialization.
        values = data['metrics'][rows] if len(rows) else np.empty((0, len(METRICS)), np.float32)
        if centers:
            moved = {int(row): j for j, row in enumerate(rows) if row in centers}
            if moved:
                changes = self.edits(kind, diameter, {row: centers[row] for row in moved})
                for row, (_, stats) in changes.items():
                    values[moved[row]] = [stats[name] for name in METRICS]
        return dict(start=start, done=available, rows=rows,
                    metrics={name: values[:, j] for j, name in enumerate(METRICS)})

    def edits(self, kind, diameter, centers):
        """Return {row: (vector, metric values)} for the requested moved centers.

        This cache belongs to this source only. A background build never holds
        its lock. Retaining recent positions lets undo reuse the previous crop.
        """
        diameter = self._diameter(kind, diameter)
        if not isinstance(centers, Mapping):
            raise ValueError('Expected particle centers keyed by source row.')
        positions = {}
        for row, center in centers.items():
            xy = checked_center(self.src, row, center)
            positions[int(row)] = xy
        if self.src.get('verify_images'):
            self.images.verify(kind, {int(self.src['fields'][i]) for i in positions})
        result, missing = {}, []
        with self._edit_lock:
            for row, xy in positions.items():
                key = kind, diameter, row, xy
                if key in self._edits:
                    self._edits.move_to_end(key)
                    vector, stats = self._edits[key]
                    result[row] = vector, stats.copy()
                else:
                    missing.append(row)
            missing.sort(key=lambda row: self.src['fields'][row])
            for start in range(0, len(missing), _BATCH):
                rows = missing[start:start + _BATCH]
                vectors, metrics, _ = self._describe(rows, kind, diameter, positions)
                for i, row in enumerate(rows):
                    # Own a single vector so one LRU entry cannot pin the batch.
                    vector = vectors[i].copy()
                    vector.flags.writeable = False
                    stats = {name: float(metrics[name][i]) for name in METRICS}
                    self._edits[kind, diameter, row, positions[row]] = vector, stats
                    if len(self._edits) > _EDIT_LIMIT:
                        self._edits.popitem(last=False)
                    result[row] = vector, stats.copy()
        return result

    def get(self, kind, diameter, progress=None, *, on_batch=None, stop=None, edits=None):
        """Return read-only descriptors and metric columns in input row order.

        On a cache miss, on_batch(rows, vectors) sees each row once in stable
        field order, including a replay of any checkpointed prefix. A completed
        cache skips this callback so the caller can score it in larger blocks.
        Pass edits() for this source and diameter to overlay moved rows on
        both the stream and the returned arrays, leaving the base cache intact.
        """
        diameter = self._diameter(kind, diameter)
        n = len(self.src['fields'])
        if not n:
            raise ValueError('No particles to score.')
        if edits:
            if any(type(row) is not int or not 0 <= row < n for row in edits):
                raise ValueError('Unknown edited particle row.')
            if on_batch is not None:
                on_batch = _edited_stream(on_batch, edits)
        mode = 'c' if edits else 'r'
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        target = self._target(kind, diameter)
        # The file lock also covers separate local servers sharing this directory.
        with self.lock, target.with_suffix('.lock').open('ab') as lock:
            if stop is None:
                fcntl.flock(lock, fcntl.LOCK_EX)
            else:
                reported = 0
                while not stop.is_set():
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        if progress is not None:
                            count = _checkpoint_count(target.with_suffix('.count'), n)
                            if count > reported:
                                progress(count, n)
                                reported = count
                        stop.wait(.2)
                if stop.is_set():
                    raise _YieldBuild
            # One metadata check per search or pass, after waiting for any
            # other writer. Avoid a network request for every field or tile.
            if self.src.get('verify_revision'):
                self.src['verify_revision']()
            data = _load(target, n, mode)
            if data is None:
                try:
                    self._build(target, kind, diameter, n, progress, on_batch, stop)
                finally:
                    self._publishing = None
                data = _load(target, n, mode)
                if data is None:
                    raise ValueError('Could not verify the completed descriptor cache.')
            else:
                self.images.verify(kind)
                self._restore(data, kind, n)
        if edits:
            # A private copy-on-write mapping copies only pages touched here.
            for row, (vector, stats) in edits.items():
                data['vector'][row] = vector
                data['metrics'][row] = [stats[name] for name in METRICS]
            data.flags.writeable = False
        if progress is not None:
            progress(n, n)
        return data['vector'], {k: data['metrics'][:, i] for i, k in enumerate(METRICS)}

    def _prepare(self, batches, kind, diameter, stop, commit):
        """Compute ahead on CPU threads. Only the coordinator advances the cache."""
        abort = Event()

        def check_stop():
            if abort.is_set() or (stop is not None and stop.is_set()):
                raise _YieldBuild

        def compute(rows, initial=False):
            check_stop()
            # Check cancellation between fields. A shared in-flight image load
            # must still complete for any gallery requests waiting for it.
            with self.images.preparing(None if initial else check_stop):
                return self._describe(rows, kind, diameter)

        first = next(batches, None)
        if first is None:
            return
        # Deliver the first preview before speculative reads can compete with
        # exemplar crops. Always checkpoint this batch if a search takes over.
        commit(first, compute(first, initial=True))
        pending = deque()
        # Threads are created lazily. Read the current limit at each refill
        # so the browser can change it without reopening or invalidating a bank.
        with ThreadPoolExecutor(max_workers=8, thread_name_prefix='inspector-crop') as pool:
            try:
                while True:
                    while len(pending) < self.images.workers:
                        rows = next(batches, None)
                        if rows is None:
                            break
                        check_stop()
                        pending.append((rows, pool.submit(compute, rows)))
                    if not pending:
                        return
                    check_stop()
                    rows, result = pending.popleft()
                    commit(rows, result.result())
            finally:
                abort.set()
                for _, future in pending:
                    future.cancel()

    def _build(self, target, kind, diameter, n, progress, on_batch, stop):
        staging = target.with_suffix('.partial')
        marker = target.with_suffix('.count')
        data = _load(staging, n, 'r+')
        done = _checkpoint_count(marker, n)
        if data is None or done < 0:
            marker.unlink(missing_ok=True)
            staging.unlink(missing_ok=True)
            if disk_usage(self.directory).free < n * _ROW.itemsize + 4096:
                raise OSError(f'Insufficient disk space for {n:,} particle descriptors.')
            data = np.lib.format.open_memmap(staging, 'w+', dtype=_ROW, shape=(n,))
            done = 0
        elif done:
            self.images.verify(kind)
            self._restore(data, kind, done)

        def checkpoint():
            data.flush()
            pending = marker.with_suffix('.tmp')
            pending.write_text(str(done))
            pending.replace(marker)

        # One row permutation, no all-particle crop stack or pairwise matrix.
        fields = np.asarray(self.src['fields'])
        order = self._order
        saved, last_flush = done, monotonic()
        self._publishing = (target, data, done)

        def commit(rows, result):
            nonlocal done, saved, last_flush
            vectors, metrics, codes = result
            data['vector'][rows] = vectors
            data['problem'][rows] = codes
            for i, name in enumerate(METRICS):
                data['metrics'][rows, i] = metrics[name]
            done += len(rows)
            self._publishing = (target, data, done)
            if on_batch is not None:
                on_batch(rows, vectors)
            if done - saved >= 4096 or monotonic() - last_flush >= 30:
                checkpoint()
                saved, last_flush = done, monotonic()
            if progress is not None and done < n:
                progress(done, n)

        try:
            if on_batch is not None:
                for rows in _stream_rows(fields, order, 0, done):
                    on_batch(rows, data['vector'][rows])
            if on_batch is not None or stop is not None or n > _BATCH:
                batches = _stream_rows(fields, order, done, n)
            else:
                batches = iter([order[done:]] if done < n else [])
            if progress is not None and done < n:
                progress(done, n)
            self._prepare(batches, kind, diameter, stop, commit)
        except BaseException:
            # Keep only fully scored blocks, including on user cancellation.
            checkpoint()
            raise
        self.images.verify(kind)
        if self.src.get('verify_revision'):
            self.src['verify_revision']()
        data.flush()
        del data
        staging.replace(target)
        self._restored.add(kind)
        marker.unlink(missing_ok=True)


@dataclass
class _Pass:
    kind: str
    state: str = 'queued'
    done: int = 0
    error: str = ''


class Preparation:
    """One coordinator prepares search first, then any other statistics source."""

    def __init__(self, features, kind, diameter, *, stats_kind=None, paused=False, centers=None):
        self.features = features
        self.centers = centers or {}
        self.total = len(features.src['fields'])
        self.diameter = float(diameter)
        self.descriptors = _Pass(kind)
        self.statistics = self.descriptors if stats_kind in (None, kind) else _Pass(stats_kind)
        self.paused = paused
        if paused:
            # Reopening a paused review should report the same prefix as the plots,
            # without starting a build or reading any micrographs.
            steps = [self.descriptors]
            if self.statistics is not self.descriptors:
                steps.append(self.statistics)
            for step in steps:
                step.done = features.available(step.kind, self.diameter)
                if step.done == self.total and not self.centers:
                    step.state = 'ready'
        self.foreground = self.closed = False
        self.condition = Condition()
        self.stop = Event()
        self.thread = Thread(target=self._run, name='inspector-descriptors', daemon=True)
        self.thread.start()

    def _next(self):
        return self.statistics if self.descriptors.state == 'ready' else self.descriptors

    def _state(self, step):
        if step.state in ('ready', 'error'):
            return step.state
        if step is not self._next():
            return 'waiting'
        if self.paused:
            return 'paused'
        if self.foreground:
            return 'searching'
        return step.state

    @property
    def state(self):
        return self._state(self.descriptors)

    def status(self):
        with self.condition:
            def progress(step):
                info = dict(kind=step.kind, state=self._state(step), done=step.done, total=self.total)
                problems = self.features.images.unavailable(step.kind)
                if problems:
                    info['unavailable'] = problems
                if step.state == 'error' and step.error:
                    info['error'] = step.error
                return info

            result = progress(self.descriptors)
            result.update(diameter=self.diameter, workers=self.features.images.workers,
                          paused=self.paused, statistics=progress(self.statistics))
            # A CSV export can publish measurements while preparation is
            # paused, or while the statistics pass still says "waiting".
            if self.foreground:
                result['foreground'] = True
            if self.features.src.get('alignment'):
                result['alignment'] = self.features.src['alignment']
            return result

    def _interrupt(self, step):
        self.stop.set()
        if step.state == 'preparing':
            step.state = 'queued'

    def select(self, kind, diameter, centers=None, *, features=None, stats_kind=None):
        with self.condition:
            previous = self._next()
            # Both products come from the same crop cache. Retain an in-flight
            # or ready pass when the other selector changes or the roles swap.
            reusable = {}
            if diameter == self.diameter and (features is None or features is self.features):
                reusable = {step.kind: step for step in (self.descriptors, self.statistics)}
            if features is not None:
                self.features = features
            self.diameter = float(diameter)
            self.descriptors = reusable.get(kind) or _Pass(kind)
            if stats_kind in (None, kind):
                self.statistics = self.descriptors
            else:
                self.statistics = reusable.get(stats_kind) or _Pass(stats_kind)
            if centers is not None and centers != self.centers:
                self.centers = centers
                # Save already refreshed the search crops. Warm moved rows on
                # the other source asynchronously, without delaying autosave.
                if centers and self.statistics is not self.descriptors and self.statistics.state == 'ready':
                    self.statistics.state = 'queued'
            if previous is not self._next():
                self._interrupt(previous)
            self.condition.notify_all()

    def pause(self, paused):
        with self.condition:
            self.paused = paused
            step = self._next()
            if paused:
                self._interrupt(step)
            elif step.state == 'error':
                step.state = 'queued'
                step.error = ''
            self.condition.notify_all()

    def begin_search(self):
        with self.condition:
            self.foreground = True
            self._interrupt(self._next())
            self.condition.notify_all()

    def end_search(self, kind, diameter, success, *, features=None):
        with self.condition:
            self.foreground = False
            if self.diameter == diameter and (features is None or features is self.features):
                for step in (self.descriptors, self.statistics):
                    if step.kind == kind:
                        if success:
                            step.state, step.done = 'ready', self.total
                        elif success is False and step.state != 'ready' and not self.paused:
                            step.state = 'error'
                        break
            self.condition.notify_all()

    def _run(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.closed or self._state(self._next()) == 'queued')
                if self.closed:
                    return
                self.stop = stop = Event()
                step = self._next()
                key = (step.kind, self.diameter)
                features = self.features
                centers = self.centers
                step.state = 'preparing'
                self.condition.notify_all()

            def progress(done, total):
                with self.condition:
                    # Pause can land after a crop batch was dispatched. The writer
                    # still commits that batch before releasing the checkpoint.
                    if not stop.is_set() or (self.paused and step is self._next()):
                        step.done = int(done)

            try:
                # Restore moved crops for a reopened review or a different
                # scoring bank. New edits are handled directly during save.
                if centers:
                    rows = sorted(centers, key=lambda i: features.src['fields'][i])
                    for start in range(0, len(rows), _FIELDS_PER_BATCH):
                        if stop.is_set():
                            raise _YieldBuild
                        part = rows[start:start + _FIELDS_PER_BATCH]
                        features.edits(*key, {i: centers[i] for i in part})
                features.get(*key, progress=progress, stop=stop)
            except _YieldBuild:
                continue
            except Exception as exc:
                # Leave the display and explicit searches available on I/O failure.
                outcome = 'error'
                message = (str(exc)[:240] if isinstance(exc, ValueError)
                           else 'Could not read the source images. Check file access and retry.')
                if not stop.is_set():
                    print(f'Background preparation stopped for {step.kind} images '
                          f'({type(exc).__name__}). Use Retry to resume.', flush=True)
            else:
                outcome = 'ready'
            with self.condition:
                if not stop.is_set():
                    # Center edits may have arrived during a long statistics pass.
                    # Reopening the completed bank is cheap and warms the edits.
                    if (outcome == 'ready' and step is not self.descriptors
                            and self.centers and centers is not self.centers):
                        outcome = 'queued'
                    step.state = outcome
                    step.error = message if outcome == 'error' else ''
                    if outcome == 'ready':
                        step.done = self.total
                    self.condition.notify_all()

    def close(self):
        with self.condition:
            self.closed = True
            self.stop.set()
            self.condition.notify_all()
        self.thread.join(timeout=5)
