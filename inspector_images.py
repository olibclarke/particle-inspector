"""Live Picker preview adapter and registered micrograph crops.

Coordinates are binned pixel centers, with (0, 0) at the first pixel.
Display filtering and contrast are entirely separate from analysis crops.
"""
from collections import OrderedDict, defaultdict
from collections.abc import Mapping
from concurrent.futures import Future
from contextlib import contextmanager, nullcontext
from hashlib import sha256
import json
import math
from numbers import Real
import os
from pathlib import Path
from threading import BoundedSemaphore, Condition, RLock, local

import numpy as np
from PIL import Image
from scipy.ndimage import affine_transform, gaussian_filter, map_coordinates

import cs_bridge
from inspector_pixels import REASONS, UnusableImage, check_pixels
from teach_display import lowpass as filter_plane, render, standardize
from teach_import import _centre


def variable_metrics(metrics):
    """Keep geometry and source columns with at least two distinct finite values.

    Apply once to the loaded rows, after joins and preview selection. Leave the
    source arrays intact for registration, review identity and particle export.
    """
    def varies(values):
        a = np.asarray(values)
        if a.dtype.kind == 'f':
            finite = np.isfinite(a)
            return a.min(where=finite, initial=np.inf) < a.max(where=finite, initial=-np.inf)
        # Compare integers in their native dtype, including exact uint64 values.
        return a.size > 1 and a.min() != a.max()

    # Edge distances can start as all NaN until App computes the geometry.
    return {k: v for k, v in metrics.items()
            if k in ('Edge distance (Å)', 'Picks on field') or varies(v)}


def load_preview(path):
    """Read a saved bridge export. Even a UID-bearing preview cannot publish."""
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        path = path / 'manifest.json'
    manifest = json.loads(path.read_text(encoding='utf-8'))
    cs_bridge.validate_manifest(manifest, manifest['project'])
    diameter = float(cs_bridge.positive(manifest['diameter_A'], 'particle diameter in Å'))
    rows = manifest['images']
    sources = ['raw']
    if all(row.get('denoised') for row in rows):
        sources.append('denoised')
    elif any(row.get('denoised') for row in rows):
        raise ValueError('The saved preview has an incomplete set of denoised images.')
    digest = sha256(json.dumps(manifest, sort_keys=True).encode())
    files, images, uids, fields, xy, edge, defocus = {}, [], [], [], [], [], []
    revision = sha256()
    originals, denoised = set(), set()

    def stamp(info):
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns

    for i, row in enumerate(rows):
        for kind in sources:
            if not row.get(kind):
                raise ValueError(f'Missing {kind} micrograph in preview.')
            reference = path.parent / row[kind]
            file = reference.resolve()
            if file.suffix != '.npy' or not file.is_relative_to(path.parent) or not file.is_file():
                raise ValueError('Preview image must be a NumPy file inside the sample folder.')
            stat = file.stat()
            digest.update(f'/{stat.st_size}/{stat.st_mtime_ns}'.encode())
            key = stamp(stat)
            revision.update(repr(key).encode())
            files[i, kind] = reference, key
            plane = key[:2]
            if kind == 'raw':
                originals.add(plane)
            elif plane in denoised:
                raise ValueError('Two preview fields share a denoised image.')
            else:
                denoised.add(plane)
        uid = row['uid']
        images.append(dict(uid=uid, name=row.get('name') or uid,
                           shape=row['shape'], psize_A=row['psize_A']))
        refs, ids = row.get('refs', []), row.get('ref_uids')
        if ids is not None and len(ids) != len(refs):
            raise ValueError('Saved particle identities and positions disagree.')
        df = cs_bridge._defocus_pair(row.get('df1_A'), row.get('df2_A'))
        for j, ref in enumerate(refs):
            uv = _centre(row, manifest['bin'], *ref)
            if uv is None:
                raise ValueError(f'Particle {j + 1} on image {i + 1} lies outside the binned grid.')
            x, y = uv
            h, w = row['shape']
            edge.append(min(x, y, w - x, h - y) * row['psize_A'])
            defocus.append((df['df1_A'] + df['df2_A']) / 20000 if df else np.nan)
            uids.append(cs_bridge.uid(ids[j]) if ids is not None else f'saved:{uid}:{j}')
            fields.append(i)
            xy.append((x - .5, y - .5))
    if originals & denoised:
        raise ValueError('A denoised preview image points to an original image.')
    if not uids or len(set(uids)) != len(uids):
        raise ValueError('The sample needs reference picks with distinct identities.')
    fields = np.asarray(fields, dtype=np.intp)
    metrics = {'Edge distance (Å)': np.asarray(edge),
               'Picks on field': np.bincount(fields)[fields]}
    if np.isfinite(defocus).any():
        metrics['Mean defocus (µm)'] = np.asarray(defocus)

    def verify_images(indices=None, *, kind):
        for i in range(len(images)) if indices is None else indices:
            reference, key = files[i, kind]
            if stamp(reference.stat()) != key:
                raise ValueError(f'Preview image {reference.name} changed. Reopen the dataset.')

    def read(index, kind):
        if (index, kind) not in files:
            raise ValueError('Unavailable preview image.')
        reference, key = files[index, kind]
        # Read the binned plane into memory. A file replaced during review
        # must not invalidate a live memory map or reuse a cached descriptor.
        with open(reference, 'rb', opener=lambda p, f: os.open(p, f | os.O_NONBLOCK)) as stream:
            if stamp(os.fstat(stream.fileno())) != key:
                raise ValueError(f'Preview image {reference.name} changed. Reopen the dataset.')
            pixels = np.load(stream, allow_pickle=False)
        verify_images([index], kind=kind)
        return pixels

    parent = manifest.get('sources', {}).get('references') or manifest['job']
    return dict(name=f"{manifest['project']} / {parent}", identity=digest.hexdigest(),
                source_revision=revision.hexdigest(), verify_images=verify_images,
                diameter=diameter, images=images, uids=uids, fields=fields,
                xy=np.asarray(xy), metrics=metrics, sources=sources, read=read, publish=None)


class _Cache:
    """Byte-limited LRU. Call while holding the owner's lock."""

    def __init__(self, limit):
        self.items = OrderedDict()
        self.used = 0
        self.limit = limit

    def get(self, key):
        if key in self.items:
            self.items.move_to_end(key)
            return self.items[key][0]

    def put(self, key, value):
        size = len(value) if isinstance(value, bytes) else value.nbytes
        if key in self.items:
            self.used -= self.items.pop(key)[1]
        if size <= self.limit:
            while self.used + size > self.limit:
                self.used -= self.items.popitem(last=False)[1][1]
            self.items[key] = value, size
            self.used += size
        return value


class _ReadQueue:
    """One source-read budget across all views of a dataset."""

    def __init__(self, lock):
        self.condition = Condition(lock)
        self.scope = local()
        # Insertion order gives FIFO service within each priority.
        self.waiting = {}
        self.active = {}

    def request(self, key, owner):
        """Called under the cache lock while registering or joining a load."""
        interactive = not getattr(self.scope, 'preparing', False)
        if owner:
            self.waiting[key] = interactive
        elif interactive and key in self.waiting and not self.waiting[key]:
            # A click can join a queued background read. Promote the owner,
            # since all callers will be waiting for that same future.
            self.waiting[key] = True
            self.condition.notify_all()

    def _next(self):
        if len(self.active) >= self.workers:
            return None
        raw_full = sum(k[1] == 'raw' for k in self.active) >= 2
        interactive_full = sum(self.active.values()) >= 2
        background = None
        for key, interactive in self.waiting.items():
            if raw_full and key[1] == 'raw':
                continue
            if interactive:
                if not interactive_full:
                    return key
            elif background is None:
                background = key
        return background

    @contextmanager
    def slot(self, key):
        with self.condition:
            try:
                self.condition.wait_for(lambda: self._next() == key)
                self.active[key] = self.waiting[key]
            finally:
                del self.waiting[key]
                self.condition.notify_all()
        try:
            yield
        finally:
            with self.condition:
                del self.active[key]
                self.condition.notify_all()


def _index(value, count):
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool) and 0 <= value < count:
        return int(value)
    raise ValueError('Unknown particle or micrograph index.')


def checked_center(src, row, center):
    """Validate an (x, y) pair in the binned pixel grid for one source row."""
    row = _index(row, len(src['fields']))
    if (not isinstance(center, (tuple, list, np.ndarray))
            or (isinstance(center, np.ndarray) and center.ndim != 1)
            or len(center) != 2
            or any(isinstance(v, bool) or not isinstance(v, Real) for v in center)):
        raise ValueError('Expected two numeric particle center coordinates.')
    x, y = center
    h, w = src['images'][int(src['fields'][row])]['shape']
    if not (-.5 <= x < w - .5 and -.5 <= y < h - .5):
        raise ValueError('Particle center must be finite and inside its micrograph.')
    return float(x), float(y)


def _crop(plane, center, width, side, display):
    """Sample a square at subpixel precision. Avoid extrapolating off-image density."""
    x, y = center
    h, w = plane.shape
    step = width / side
    offsets = (np.arange(side) - (side - 1) / 2) * step
    xx, yy = x + offsets, y + offsets
    outer = ((xx < -.5) | (xx >= w - .5))[None, :] | ((yy < -.5) | (yy >= h - .5))[:, None]
    # When shrinking, prefilter only the area sampled and its Gaussian support.
    if step > 1.05:
        sigma = .5 * math.sqrt(step * step - 1)
        pad = math.ceil(4 * sigma) + 2
        x0, y0 = max(0, math.floor(xx[0]) - pad), max(0, math.floor(yy[0]) - pad)
        x1, y1 = min(w, math.ceil(xx[-1]) + pad), min(h, math.ceil(yy[-1]) + pad)
        plane = gaussian_filter(plane[y0:y1, x0:x1], sigma)
        xx, yy = xx - x0, yy - y0
    tile = map_coordinates(plane, np.broadcast_arrays(yy[:, None], xx[None, :]),
                           order=1, mode='nearest', prefilter=False)
    if outer.any():
        if display:
            iy, ix = np.nonzero(outer)
            tile[outer] = np.where((ix // 8 + iy // 8) % 2, -3., -5.)
        else:
            tile[outer] = tile[~outer].mean() if not outer.all() else 0.
    return tile


def _class_crop(plane, pose, offset_A, pixel, width_A, side=256):
    """Sample a class in the particle frame. offset_A is crop center minus class center (x,y)."""
    # scipy maps output to input in (row, column) order. CryoSPARC's pose
    # rotates the displayed template counterclockwise, in radians.
    c, s = math.cos(pose), math.sin(pose)
    rotation = np.array([[c, s], [-s, c]])
    step = width_A / (side * pixel)
    center = (np.asarray(plane.shape) - 1) / 2
    origin = center + rotation @ (np.asarray(offset_A)[::-1] / pixel - (side - 1) / 2 * step)
    if step > 1.05:
        # Bound the kernel even for a bad sampling value in the source metadata.
        plane = gaussian_filter(plane, min(max(plane.shape), .5 * math.sqrt(step * step - 1)))
    return affine_transform(plane, rotation * step, offset=origin, output_shape=(side, side),
                            order=1, mode='constant', cval=0., prefilter=False)


class Images:
    """Thread-safe per-source image cache. Never open an extracted particle stack."""

    tile_batch = 16

    def __init__(self, src, cache_dir=None, *, workers=4):
        self.src = src
        self.lock = RLock()
        self._loading = {}
        self._reads = _ReadQueue(self.lock)
        self.workers = workers
        self.accelerator = None
        # Shared across alignment views. A masked denoised field says
        # nothing about its original (and vice versa).
        self._problems = {}
        self._summaries = {}
        # Bound display work separately since a filtered plane needs a raw plane.
        self._display_slots = BoundedSemaphore(2)
        self._batch_slots = BoundedSemaphore(3)
        # Independent byte budgets keep large fields from displacing thumbnails
        # and prevent background descriptor preparation from flushing display
        # planes. A preview often revisits both sources on the same 32 fields.
        preview = bool(src.get('limited_fields')) or (bool(src.get('endpoints')) and not src.get('publish'))
        self.planes = _Cache((512 if preview else 256) << 20)
        self.displays = _Cache(128 << 20)
        self.pngs = _Cache(128 << 20)
        self.field_pngs = _Cache(64 << 20)
        self.class_planes = _Cache(64 << 20)
        pixel = [row['psize_A'] for row in src['images']]
        self.min_lowpass = 2 * max(pixel)
        self.max_lowpass = max(200., 8 * min(pixel))

    @property
    def workers(self):
        return self._reads.workers

    @workers.setter
    def workers(self, value):
        if type(value) is not int or value not in (4, 8):
            raise ValueError('Choose 4 or 8 descriptor workers.')
        with self._reads.condition:
            self._reads.workers = value
            self._reads.condition.notify_all()

    @contextmanager
    def preparing(self, check_stop=None):
        """Mark this thread's source reads as background until the batch ends."""
        scope = self._reads.scope
        previous = getattr(scope, 'preparing', False), getattr(scope, 'check_stop', None)
        scope.preparing, scope.check_stop = True, check_stop
        try:
            yield
        finally:
            scope.preparing, scope.check_stop = previous

    def _check(self, kind, lowpass=0., contrast=1.):
        if kind not in self.src['sources']:
            raise ValueError('Unavailable micrograph source.')
        if not .4 <= contrast <= 2.5:
            raise ValueError('Contrast must be between 0.4 and 2.5.')
        if lowpass != 0 and not self.min_lowpass <= lowpass <= self.max_lowpass:
            raise ValueError(f'Low-pass must be off or between {self.min_lowpass:g} and {self.max_lowpass:g} Å.')

    def _cached(self, cache, key, load):
        """Share in-flight reads and renders, including across overlapping batches."""
        with self.lock:
            cached = cache.get(key)
            if cached is not None:
                return cached
            pending = self._loading.get(key)
            owner = pending is None
            if owner:
                pending = self._loading[key] = Future()
            if cache is self.planes:
                self._reads.request(key, owner)
        if not owner:
            return pending.result()

        # Never hold the cache lock during I/O, filtering or a wait for another
        # key. All callers joining this load receive the same result or failure.
        try:
            with self._reads.slot(key) if cache is self.planes else nullcontext():
                a = load()
            with self.lock:
                cache.put(key, a)
        except BaseException as exc:
            with self.lock:
                del self._loading[key]
            pending.set_exception(exc)
            raise
        pending.set_result(a)
        with self.lock:
            del self._loading[key]
        return a

    def remember_problem(self, index, kind, code):
        if not 0 < code < len(REASONS):
            raise ValueError('Invalid image problem in descriptor cache.')
        with self.lock:
            problems = self._problems.get(kind)
            if problems is None:
                problems = self._problems[kind] = np.zeros(len(self.src['images']), dtype=np.uint8)
            if problems[index] != code:
                problems[index] = code
                self._summaries.pop(kind, None)

    def unavailable(self, kind):
        """Bound the size of progress replies even for mostly masked inputs."""
        with self.lock:
            if kind not in self._problems:
                return None
            if kind not in self._summaries:
                problems = self._problems[kind]
                indices = np.flatnonzero(problems)
                counts = np.bincount(problems, minlength=len(REASONS))
                examples = []
                for i in indices[:5]:
                    entry = dict(field=int(i), reason=REASONS[problems[i]])
                    key = 'denoised_source_index' if kind == 'denoised' else 'source_index'
                    if key in self.src['images'][i]:
                        entry['sourceIndex'] = int(self.src['images'][i][key])
                    examples.append(entry)
                self._summaries[kind] = dict(
                    fields=len(indices), particles=int(np.count_nonzero(problems[self.src['fields']])),
                    examples=examples, reasons={r: int(counts[j]) for j, r in enumerate(REASONS)
                                                if j and counts[j]})
            return self._summaries[kind]

    def missing(self, kind, rows):
        """Return a mask in caller order, or None on the common all-valid path."""
        with self.lock:
            if kind in self._problems:
                return self._problems[kind][self.src['fields'][rows]] != 0
        return None

    def verify(self, kind, indices=None):
        verify = self.src.get('verify_images')
        if verify is not None:
            verify(indices, kind=kind)

    def _plane(self, index, kind, lowpass=None):
        # None requests untouched pixels for scoring. Zero requests standardized
        # pixels without additional low-pass filtering for display.
        def load():
            row = self.src['images'][index]
            if lowpass is None:
                reader = self.src.get('read_accelerated')
                if (kind == 'raw' and reader is not None and self.accelerator is not None
                        and self.accelerator.prepare and getattr(self._reads.scope, 'preparing', False)):
                    pixels = reader(index, kind, accelerator=self.accelerator)
                else:
                    pixels = self.src['read'](index, kind)
                pixels = np.asarray(pixels)
                if pixels.shape != tuple(row['shape']) or pixels.dtype.kind not in 'fiu':
                    raise ValueError('Micrograph shape or data type disagrees with the source.')
                a = np.asarray(pixels, dtype=np.float32)
                check_pixels(a)
                return a
            with self._display_slots:
                raw = self._plane(index, kind)
                return standardize(filter_plane(raw, row['psize_A'], lowpass))

        cache = self.planes if lowpass is None else self.displays
        with self.lock:
            if kind in self._problems and self._problems[kind][index]:
                raise UnusableImage(REASONS[self._problems[kind][index]])
        try:
            return self._cached(cache, (index, kind, lowpass), load)
        except UnusableImage as exc:
            self.remember_problem(index, kind, exc.code)
            raise

    def field(self, index, kind, lowpass=0., contrast=1.):
        self._check(kind, lowpass, contrast)
        index = _index(index, len(self.src['images']))
        self.verify(kind, [index])
        key = 'field', index, kind, lowpass, contrast

        def load():
            a = self._plane(index, kind, lowpass)
            if max(a.shape) > 1800:
                image = Image.fromarray(a)
                image.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
                a = np.asarray(image)
            return render(a, contrast)

        return self._cached(self.field_pngs, key, load)

    def _tile_key(self, row, kind, lowpass, contrast, scale, center):
        row = _index(row, len(self.src['fields']))
        center = (tuple(self.src['xy'][row]) if center is None
                  else checked_center(self.src, row, center))
        return 'tile', row, kind, lowpass, contrast, scale, center

    def _thumbnail(self, key, plane=None):
        def load():
            _, row, kind, lowpass, contrast, scale, center = key
            index = int(self.src['fields'][row])
            a = self._plane(index, kind, lowpass) if plane is None else plane
            width = scale * self.src['diameter'] / self.src['images'][index]['psize_A']
            return render(_crop(a, center, width, 176, True), contrast)

        return self._cached(self.pngs, key, load)

    def tile(self, row, kind, lowpass=0., contrast=1., scale=1.5, *, center=None):
        self._check(kind, lowpass, contrast)
        if not .8 <= scale <= 3.:
            raise ValueError('Crop width must be 0.8 to 3 particle diameters.')
        key = self._tile_key(row, kind, lowpass, contrast, scale, center)
        self.verify(kind, [int(self.src['fields'][row])])
        return self._thumbnail(key)

    def class_average(self, row, scale, center=None):
        """Read only the assigned class. Never transform or rescore the particle itself."""
        row = _index(row, len(self.src['fields']))
        if type(scale) not in (float, int) or not .8 <= scale <= 3.:
            raise ValueError('Crop width must be 0.8 to 3 particle diameters.')
        center = self.src['xy'][row] if center is None else checked_center(self.src, row, center)
        lookup = self.src.get('class2d')
        item = lookup(row) if lookup else None
        if item is None:
            return None, None
        grid = self.src['images'][self.src['fields'][row]]['psize_A']
        aligned = self.src.get('positions', {}).get('2D')
        if aligned is not None:
            offset = (center - aligned[row]) * grid
        else:
            offset = (center - self.src['class_origins'][row]) * grid + item['shift_A']
        width = self.src['diameter'] * scale
        if np.max(np.abs(offset)) > width / 2:
            return item, None
        info = item['info']
        key = ('class', info['file'], info['idx'])

        def load():
            a = self.src['read_class'](info)
            # Conventional CryoSPARC class averages have bright protein.
            # Match dark-on-light micrograph contrast for the comparison.
            return -standardize(a)

        def draw():
            plane = self._cached(self.class_planes, key, load)
            tile = _class_crop(plane, item['pose'], offset, info['native_psize_A'], width)
            return render(tile, 1.)

        return item, self._cached(self.pngs, ('class2d', row, scale, tuple(center)), draw)

    def tiles(self, body):
        """Frame each PNG with its little-endian uint32 size, in request order.

        A zero size denotes a failed item. Never shift later images into the
        wrong slots or discard valid crops because another field is unreadable.
        """
        if not isinstance(body, dict):
            raise ValueError('Expected a thumbnail request.')
        items, kind = body.get('items'), body.get('kind')
        if not isinstance(items, list) or not 1 <= len(items) <= self.tile_batch:
            raise ValueError(f'Request between 1 and {self.tile_batch} thumbnails.')
        lowpass, contrast, scale = (body.get(k) for k in ('lp', 'contrast', 'scale'))
        if (not isinstance(kind, str) or
                any(type(v) not in (int, float) for v in (lowpass, contrast, scale))):
            raise ValueError('Invalid thumbnail settings.')
        self._check(kind, lowpass, contrast)
        if not .8 <= scale <= 3.:
            raise ValueError('Crop width must be 0.8 to 3 particle diameters.')

        result = [b''] * len(items)
        groups = defaultdict(dict)
        verified = {}
        for i, item in enumerate(items):
            if not isinstance(item, list) or len(item) not in (1, 3):
                continue
            try:
                key = self._tile_key(item[0], kind, lowpass, contrast, scale, item[1:] or None)
            except ValueError:
                continue
            index = int(self.src['fields'][item[0]])
            if index not in verified:
                try:
                    self.verify(kind, [index])
                except (OSError, ValueError):
                    verified[index] = False
                else:
                    verified[index] = True
            if not verified[index]:
                continue
            with self.lock:
                cached = self.pngs.get(key)
            if cached is not None:
                result[i] = cached
            else:
                groups[index].setdefault(key, []).append(i)

        # Keep at most one display plane per worker, including for fields
        # too large for the cache. Pure cache hits bypass the worker limit.
        for index, group in groups.items():
            with self._batch_slots:
                try:
                    plane = self._plane(index, kind, lowpass)
                except Exception:
                    continue
                for key, positions in group.items():
                    try:
                        png = self._thumbnail(key, plane)
                    except Exception:
                        continue
                    for i in positions:
                        result[i] = png
                del plane
        return b''.join(part for png in result for part in (len(png).to_bytes(4, 'little'), png))

    def crops(self, rows, kind, *, diameter=None, centers=None, problems=None):
        """Return N × 96 × 96 crops in caller order, optionally overriding centers by source row."""
        self._check(kind)
        if diameter is None:
            diameter = self.src['diameter']
        if not math.isfinite(diameter) or diameter <= 0:
            raise ValueError('Choose a positive finite crop diameter.')
        if centers is not None and not isinstance(centers, Mapping):
            raise ValueError('Expected particle centers keyed by source row.')
        groups = defaultdict(list)
        for i, row in enumerate(rows):
            row = _index(row, len(self.src['fields']))
            center = (checked_center(self.src, row, centers[row])
                      if centers is not None and row in centers else self.src['xy'][row])
            groups[int(self.src['fields'][row])].append((i, center))
        out = np.empty((sum(map(len, groups.values())), 96, 96), dtype=np.float32)
        self.verify(kind, groups.keys())
        check_stop = getattr(self._reads.scope, 'check_stop', None)
        for index, entries in groups.items():
            # Stop between fields, before joining a load shared with the UI.
            if check_stop is not None:
                check_stop()
            try:
                a = self._plane(index, kind)
            except UnusableImage as exc:
                if problems is None:
                    raise
                unavailable = [i for i, _ in entries]
                problems[unavailable] = exc.code
                out[unavailable] = 0.
                continue
            width = 1.5 * diameter / self.src['images'][index]['psize_A']
            if self.accelerator is not None and getattr(self._reads.scope, 'preparing', False):
                crops = self.accelerator.crops(a, entries, width)
                if crops is not None:
                    out[[i for i, _ in entries]] = crops
                    continue
            for i, center in entries:
                out[i] = _crop(a, center, width, 96, False)
        return out
