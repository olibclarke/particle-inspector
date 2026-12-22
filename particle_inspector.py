#!/usr/bin/env python3
"""Particle Inspector reviews cryo-EM picks from CryoSPARC, RELION or a Live Picker preview."""
import argparse
import base64
from contextlib import contextmanager, nullcontext
from copy import copy
import fcntl
import hashlib
import heapq
from html import escape
import io
import json
import math
import os
from pathlib import Path
import re
import secrets
from socketserver import ThreadingUnixStreamServer
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, parse_qs

from inspector_hub import Chooser

HERE = Path(__file__).resolve().parent
LIVE = Path(os.environ.get("LIVE_PICKER_SOURCE", HERE.parent / "live-picker")).expanduser().resolve()
LOCAL_BENCHMARK = (HERE / 'benchmark_p11.py').is_file()


def review_root(identity, data=None):
    """Reuse existing datasets in place, including their locks and feature caches."""
    if data is not None:
        return data.expanduser()
    root = Path.home() / '.particle-inspector'
    previous = Path.home() / '.particle-curator'
    if not (root / identity).exists() and (previous / identity).is_dir():
        return previous
    return root


def imports():
    global np, cs, wire, Images, checked_center, load_preview, Features, ncc, cKDTree
    global UnusableImage
    from inspector_pixels import UnusableImage
    import numpy as np
    import cs_bridge as cs
    import inspector_wire as wire
    from inspector_images import Images, checked_center, load_preview
    from inspector_features import Features
    import inspector_rank as ncc
    from scipy.spatial import cKDTree


def account(args):
    info = args.instance_info or Path.home()/'instance_info.json'
    if args.login or (not args.instance_info and not info.exists()):
        from picker_login import select_account
        return select_account(renew=args.login, interactive=True)
    return info


def source(args, auth=None):
    if args.star:
        from inspector_relion import open_relion
        return open_relion(args.star, diameter=args.diameter, project_dir=args.project_dir,
                           micrograph_pixel_size=args.micrograph_pixel_size,
                           apply_origins=args.apply_origins)
    if args.preview:
        return load_preview(args.preview)
    if args.p11:
        from benchmark_p11 import load_p11
        return load_p11(args.p11_root, args.diameter or 500)
    from inspector_bridge import open_connected
    info = auth if auth is not None else account(args)
    jobs = {k: getattr(args, k) for k in ('particles', 'micrographs', 'denoised', 'metrics')}
    while True:
        try:
            return open_connected(args.project, diameter=args.diameter, alignment=args.alignment,
                                  preview_fields=args.preview_fields, read_only=args.read_only,
                                  instance_info=info, project_dir=args.project_dir, **jobs)
        except cs.OutputChoice as exc:
            if not sys.stdin.isatty():
                raise
            prompt = exc.prompt
            choices = prompt['choices']
            for i, item in enumerate(choices, 1):
                print(f"{i}. {item['endpoint']}   {item['count']} items")
            answer = input(f"Select {prompt['field']} output (Enter cancels): ").strip()
            endpoints = [row['endpoint'] for row in choices]
            if not answer:
                raise SystemExit("Cancelled.")
            if answer.isdecimal() and 1 <= int(answer) <= len(choices):
                answer = endpoints[int(answer)-1]
            if answer not in endpoints:
                answer = prompt['job'] + ':' + answer
            if answer not in endpoints:
                raise ValueError("Select a listed output by number or name.")
            jobs[prompt['field']] = answer


def subset(src, indices):
    """Preserve every pick on selected preview fields. Never attach publication."""
    indices = sorted(set(indices))
    fields = src['fields']
    ids = np.flatnonzero(np.isin(fields, indices))
    if not len(ids) or src['publish']:
        raise ValueError("Choose a nonempty local preview.")
    identity = hashlib.sha256((src['identity'] + repr(indices)).encode()).hexdigest()
    return dict(src, identity=identity, presets={}, images=[src['images'][i] for i in indices],
                fields=np.searchsorted(indices, fields[ids]), xy=src['xy'][ids],
                uids=[src['uids'][i] for i in ids], read=lambda f, kind: src['read'](indices[f], kind),
                metrics={name: values[ids] for name, values in src['metrics'].items()})


def field_rows(src):
    fields = src['fields']
    order = np.argsort(fields, kind='stable')
    bounds = np.searchsorted(fields[order], np.arange(len(src['images']) + 1))
    return [order[start:stop] for start, stop in zip(bounds[:-1], bounds[1:])]


def center_map(doc, src):
    """Absolute x,y in the registered binned grid. Keys are frozen source rows."""
    raw = doc.get('centers', {})
    if not isinstance(raw, dict) or len(raw) > len(src['uids']):
        raise ValueError('Invalid particle center edits.')
    centers = {}
    for key, xy in raw.items():
        if not isinstance(key, str) or not re.fullmatch(r'0|[1-9][0-9]{0,12}', key):
            raise ValueError('Unknown particle center row.')
        row = int(key)
        centers[row] = checked_center(src, row, xy)
    return centers


def column(a):
    a = np.asarray(a)
    if a.dtype.kind in 'iub':
        return a.tolist()
    return np.where(np.isfinite(a), a, None).tolist()


def encode(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def atomic_save(path, obj):
    data = encode(obj)
    f = tempfile.NamedTemporaryFile(mode='w', encoding='utf8', dir=path.parent, delete=False)
    try:
        with f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name, path)
    finally:
        Path(f.name).unlink(missing_ok=True)


def validate(doc, src):
    """Validate a complete review and return its checked center overrides."""
    if not isinstance(doc, dict) or doc.get('identity') != src['identity']:
        raise ValueError('Dataset differs from the current session.')
    centers = center_map(doc, src)
    labels = doc.get('labels')
    classes = doc.get('classes')
    count = len(src['uids'])
    if (not isinstance(classes, list) or len(classes) > 120 or
            any(not isinstance(t, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,31}', t)
                for t in classes) or len({t.lower() for t in classes}) != len(classes)):
        raise ValueError('Invalid or repeated class name.')
    if (not isinstance(labels, list) or len(labels) != count or
            any(type(i) is not int or not -1 <= i <= len(classes)+1 for i in labels)):
        raise ValueError('Every source particle must have a valid decision.')
    pos, neg = doc.get('positive'), doc.get('negative')
    if not isinstance(pos, list) or not isinstance(neg, list):
        raise ValueError('Invalid examples.')
    ids = pos + neg
    if (len(ids) > 64 or any(type(i) is not int or not 0 <= i < count for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError('Use up to 64 distinct examples.')
    if 'feedback' in doc and type(doc['feedback']) is not bool:
        raise ValueError('Invalid feedback setting.')
    if doc.get('kind') not in src['sources'] or not valid_diameter(doc.get('diameter'), src):
        raise ValueError('Invalid scoring settings.')
    if doc.get('statsKind', 'raw') not in src['sources']:
        raise ValueError('Invalid image statistics source.')
    return centers


def selected_rows(selection, n):
    """Decode the gallery bitset in source order, including undecided picks."""
    size = (n + 7) // 8
    if not isinstance(selection, str) or len(selection) != 4 * ((size + 2) // 3):
        raise ValueError("Invalid particle selection size.")
    try:
        packed = base64.b64decode(selection, validate=True)
    except ValueError:
        raise ValueError("Invalid particle selection encoding.") from None
    if len(packed) != size or (n % 8 and packed[-1] >> (n % 8)):
        raise ValueError("Particle selection does not match this review.")
    rows = np.flatnonzero(np.unpackbits(np.frombuffer(packed, np.uint8), bitorder='little', count=n))
    if not len(rows):
        raise ValueError("Select at least one particle in the gallery.")
    return rows


def publication_groups(doc, src):
    """Partition just the particles in this review, independent of gallery filters."""
    validate(doc, src)
    labels = np.asarray(doc['labels'])
    groups = dict(accepted=np.flatnonzero(labels > 0), rejected=np.flatnonzero(labels < 0),
                  undecided=np.flatnonzero(labels == 0))
    for i, name in enumerate(doc['classes'], 2):
        groups['class_' + name.lower()] = np.flatnonzero(labels == i)
    return groups


def valid_diameter(d, src):
    return type(d) in (float, int) and .1 * src['diameter'] <= d <= 3 * src['diameter']


def merge_review_patch(current, patch, src):
    """Apply source-row edits to a copy. The caller validates the complete review before saving."""
    settings = {'kind', 'statsKind', 'diameter', 'feedback', 'classes', 'positive', 'negative'}
    if (not isinstance(patch, dict) or patch.get('identity') != src['identity']
            or patch.keys() - settings - {'identity', 'labels', 'packedLabels', 'centers'}):
        raise ValueError('Invalid edits or different input particles.')
    n = len(src['uids'])
    if current is None:
        doc = dict(identity=src['identity'], labels=[0]*n, centers={}, classes=[],
                   positive=[], negative=[], feedback=True, kind='raw', diameter=src['diameter'])
    else:
        doc = current.copy()
    for key in settings & patch.keys():
        doc[key] = patch[key]

    if 'packedLabels' in patch:
        # A low-bit-first row bitmap followed by one signed byte per set bit,
        # in source order. No unchanged decisions are included in this stream.
        packed = patch['packedLabels']
        size = (n + 7) // 8
        if ('labels' in patch or not isinstance(packed, bytes)
                or not size < len(packed) <= size + n):
            raise ValueError('Invalid packed decisions.')
        mask = np.unpackbits(np.frombuffer(packed, np.uint8, size), bitorder='little')
        values = np.frombuffer(packed, np.int8, offset=size)
        if mask[n:].any() or np.count_nonzero(mask) != len(values):
            raise ValueError('Decision bitmap does not match the changed rows.')
        labels = np.array(doc['labels'], dtype=np.int8)
        labels[mask[:n].view(np.bool_)] = values
        doc['labels'] = labels.tolist()
    elif 'labels' in patch:
        runs = patch['labels']
        if not isinstance(runs, list) or len(runs) > n:
            raise ValueError('Invalid decision ranges.')
        labels = doc['labels'].copy()
        end = 0
        for run in runs:
            if not isinstance(run, list) or len(run) != 3 or any(type(x) is not int for x in run):
                raise ValueError('Expected a starting row, count and decision.')
            start, count, value = run
            if start < end or count < 1 or start + count > n:
                raise ValueError('Decision ranges must be ordered, non-overlapping source rows.')
            end = start + count
            labels[start:end] = [value] * count
        doc['labels'] = labels

    if 'centers' in patch:
        edits = patch['centers']
        if not isinstance(edits, dict) or len(edits) > n:
            raise ValueError('Invalid particle center edits.')
        centers = doc.get('centers', {}).copy()
        for key, xy in edits.items():
            if (not isinstance(key, str) or not re.fullmatch(r'0|[1-9][0-9]{0,12}', key)
                    or int(key) >= n):
                raise ValueError('Unknown particle center row.')
            if xy is None:
                centers.pop(key, None)
            else:
                centers[key] = xy
        doc['centers'] = centers
    return doc


def html(boot):
    template = (HERE / 'inspector.html').read_text()
    return (template.replace('/* STYLE */', (HERE / 'inspector.css').read_text())
            .replace('/* MATH */', (HERE / 'inspector_rank.js').read_text())
            .replace('/* PLOTS */', (HERE / 'inspector_worker.js').read_text() + '\n' +
                     (HERE / 'inspector_plots.js').read_text())
            .replace('/* OVERLAYS */', (HERE / 'inspector_overlays.js').read_text())
            .replace('/* WIRE */', (HERE / 'inspector_wire.js').read_text())
            .replace('/* THUMBS */', (HERE / 'inspector_thumbs.js').read_text())
            .replace('/* CLIENT */', (HERE / 'inspector_display.js').read_text() + '\n' +
                     (HERE / 'inspector.js').read_text())
            .replace('/* DATA */', encode(boot).replace('<', r'\u003c')))


_PREVIEW_LIMIT = 120


class UnavailableExample(ValueError):
    """An invalid search request need not interrupt background preparation."""


def _add_matches(heap, rows, scores, marked):
    """Maintain a bounded heap of (score, -source row). Return whether it changed."""
    if isinstance(rows, slice):
        rows = np.arange(rows.start, rows.stop)
    candidates = range(len(scores))
    if len(heap) == _PREVIEW_LIMIT:
        # Reject whole batches below the cutoff without visiting rows in Python.
        cutoff, neg_row = heap[0]
        candidates = np.flatnonzero((scores > cutoff) | ((scores == cutoff) & (rows < -neg_row)))
    changed = False
    for j in candidates:
        i = int(rows[j])
        if i in marked or not math.isfinite(scores[j]):
            continue
        hit = (float(scores[j]), -i)
        if len(heap) < _PREVIEW_LIMIT:
            heapq.heappush(heap, hit)
        elif hit > heap[0]:
            heapq.heapreplace(heap, hit)
        else:
            continue
        changed = True
    return changed


_NEIGHBOR_COUNT = 'Neighbors within 1 diameter'
_GEOMETRY = ('Nearest neighbor (Å)', _NEIGHBOR_COUNT, 'Edge distance (Å)')


class App:
    def __init__(self, src, directory, review_name=None, *, workers=4, score_on=None, stats_on='raw'):
        from inspector_images import variable_metrics
        self.src = src
        self.directory = Path(directory) / src['identity']
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.images = Images(src, self.directory, workers=workers)
        self.features = Features(src, self.images, self.directory)
        self.banks = {src.get('alignment'): self.features}
        self.overlay_lock = threading.Lock()
        self.by_field = field_rows(src)
        self.metrics = variable_metrics(src['metrics'])
        # One assigned class and missing values still form two filter groups,
        # even though the numerical class column has no spread.
        self.partial_classes = False
        if src.get('star_name') and 'rlnClassNumber' not in self.metrics and 'rlnClassNumber' in src['metrics']:
            assigned = np.isfinite(src['metrics']['rlnClassNumber'])
            self.partial_classes = bool(assigned.any() and not assigned.all())
        self.metrics['Nearest neighbor (Å)'] = np.full(len(src['fields']), np.nan)
        self.metrics[_NEIGHBOR_COUNT] = np.zeros(len(src['fields']), dtype=np.int32)
        if 'Edge distance (Å)' in self.metrics:
            self.metrics['Edge distance (Å)'] = self.metrics['Edge distance (Å)'].copy()
        self.lock = threading.RLock()
        self.busy = threading.Lock()
        self.progress = None
        self.token = secrets.token_hex(20)
        original = self.directory / 'review.json'
        if review_name and not re.fullmatch(r'[A-Za-z0-9_-]{1,48}', review_name):
            raise ValueError('Use a short review name with letters, numbers, _ or -.')
        self.session = self.directory / f'review-{review_name}.json' if review_name else original
        self.review_name = review_name
        self.rev = 0
        self.doc = None
        self.centers = {}
        self.ticket = None
        self.preparation = None
        self.initial_kind = score_on or ('denoised' if 'denoised' in src['sources'] else 'raw')
        self.initial_stats = stats_on
        if self.initial_kind not in src['sources'] or stats_on not in src['sources']:
            raise ValueError('Choose available micrographs for --score-on and --stats-on.')
        # A named review can reuse existing descriptors without two servers
        # writing decisions to the same file.
        with self.review_lock(opening=True):
            initial = self.session if self.session.exists() else original
            if initial.exists():
                record = json.loads(initial.read_text())
                self.centers = validate(record['doc'], src)
                self.rev, self.doc = record['revision'], record['doc']
                if initial != self.session:
                    atomic_save(self.session, record)
            self.saved_file = self.session_stamp()
        self.update_geometry(range(len(self.by_field)))

    def session_stamp(self):
        try:
            stat = self.session.stat()
        except FileNotFoundError:
            return None
        return stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size

    @contextmanager
    def review_lock(self, *, opening=False):
        # Lock a stable sidecar, since atomic saves replace the JSON inode.
        # Check the file before writes and publication, even across processes.
        with self.session.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not opening and self.saved_file != self.session_stamp():
                raise ValueError('Another server edited this review. Download Session JSON before restarting this server.')
            yield

    def bank(self, body):
        """Keep the launch cache intact. Alternate centers share image planes only."""
        mode = body.get('alignment', self.src.get('alignment'))
        if mode is not None and not isinstance(mode, str):
            raise ValueError('Invalid particle coordinate mode.')
        with self.lock:
            if mode in self.banks:
                return self.banks[mode]
            if mode not in self.src.get('positions', {}):
                raise ValueError('Unavailable particle coordinate mode.')
            xy = self.src['positions'][mode]
            digest = hashlib.sha256((self.src['identity'] + '/positions/' + mode).encode())
            digest.update(np.ascontiguousarray(xy, dtype='<f8'))
            variant = dict(self.src, identity=digest.hexdigest(), alignment=mode, xy=xy)
            images = copy(self.images)
            images.src = variant
            self.banks[mode] = Features(variant, images, self.directory)
            return self.banks[mode]

    def update_geometry(self, fields, bank=None):
        """Refresh nearest neighbors only on micrographs with changed picks."""
        coords = (bank or self.features).src['xy']
        metrics = self.metrics
        if bank is not None and bank is not self.features:
            metrics = {key: self.metrics[key].copy() for key in _GEOMETRY if key in self.metrics}
        for field in fields:
            rows = self.by_field[field]
            if not len(rows):
                continue
            image = self.src['images'][field]
            xy = coords[rows].astype(float, copy=False)
            if self.centers:
                for j, row in enumerate(rows):
                    if row in self.centers:
                        xy[j] = self.centers[row]
            pixel = image['psize_A']
            if len(rows) > 1:
                tree = cKDTree(xy)
                near = tree.query(xy, k=2)[0][:, 1]
                metrics['Nearest neighbor (Å)'][rows] = near * pixel
                # The input diameter stays fixed as scoring settings change.
                # Remove only the query row, retaining coincident picks.
                radius = self.src['diameter'] / pixel
                metrics[_NEIGHBOR_COUNT][rows] = tree.query_ball_point(xy, radius, return_length=True) - 1
            if 'Edge distance (Å)' in metrics:
                h, w = image['shape']
                size = image.get('extent_A', (w*pixel, h*pixel))
                pos = (xy + .5) * pixel
                metrics['Edge distance (Å)'][rows] = np.minimum(pos, size-pos).min(axis=1)
        return metrics

    def statistics_source(self):
        # Older saved reviews only specify the similarity source.
        return self.doc.get('statsKind', 'raw') if self.doc else self.initial_stats

    def start_preparation(self, kind=None, *, paused=False):
        from inspector_features import Preparation
        if self.preparation is not None:
            return
        kind = self.doc['kind'] if self.doc else kind or self.initial_kind
        if kind not in self.src['sources']:
            raise ValueError('Choose an available --score-on image source.')
        self.initial_kind = kind
        diameter = self.doc['diameter'] if self.doc else self.src['diameter']
        self.preparation = Preparation(self.features, kind, diameter, stats_kind=self.statistics_source(),
                                       paused=paused, centers=self.centers)

    def bootstrap(self):
        """Return one consistent revision, source order and initial geometry."""
        with self.lock:
            doc = self.doc
            if doc is not None:
                doc = dict(doc, labels=np.asarray(doc['labels'], dtype=np.int8))
            metrics = {k: self.metrics[k].copy() for k in _GEOMETRY if k in self.metrics}
            if 'Reference species' in self.metrics:
                metrics['Reference species'] = self.metrics['Reference species']
            result = dict(revision=self.rev, doc=doc, metrics=metrics)
        source = self.src
        result.update(xy=wire.positions(source['xy']), fields=source['fields'],
                      uids=wire.ids(source['uids']))
        return result

    def metadata(self, offline=False, *, defer=False):
        s = self.src
        unavailable = {kind: info for kind in s['sources'] if (info := self.images.unavailable(kind))}
        # Large reviews load their row data from /bootstrap in one request.
        defer = defer and not offline
        name = s['name'] + (' · ' + self.review_name if self.review_name else '')
        return dict(name=name, identity=s['identity'], diameter=s['diameter'], presets=s.get('presets', {}),
                    images=[{k: im[k] for k in ('uid','name','psize_A','shape')} for im in s['images']],
                    binary=not offline, deltas=not offline, tileBatch=0 if offline else self.images.tile_batch,
                    count=len(s['uids']), deferred=defer,
                    uids=None if defer else s['uids'], fields=None if defer else s['fields'].tolist(),
                    xy=None if defer else np.round(s['xy'], 5).tolist(),
                    sources=s['sources'], unavailable=unavailable, connected=bool(s['publish']) and not offline,
                    livePreview=bool(s.get('endpoints')) and not s['publish'] and not offline,
                    limitedFields=s.get('limited_fields'),
                    endpoints=s.get('endpoints', {}), keys=list(self.metrics), radial=list(ncc.METRICS),
                    low=[self.images.min_lowpass, self.images.max_lowpass], offline=offline,
                    initialKind=self.initial_kind, initialStats=self.initial_stats,
                    partialClasses=self.partial_classes, precompute=self.preparation is not None and not offline,
                    workers=self.images.workers if self.preparation and not offline else None,
                    recenter=not offline, starName=s.get('star_name') if not offline else None,
                    alignment=s.get('alignment'), positionModes=list(s.get('positions', {})),
                    overlay=bool(s.get('overlay')) and not offline,
                    class2D=bool(s.get('class2d')) and not offline,
                    initialOverlays=s.get('initial_overlays', []),
                    revision=0 if offline else self.rev, doc=None if offline or defer else self.doc,
                    token=None if offline else self.token)

    def offline(self, path, diameters):
        """Embed display planes and coefficients. No credentials, tokens or remote calls."""
        from PIL import Image
        if self.src['publish']:
            raise ValueError("Offline bundles require a saved local preview.")
        data = self.metadata(True)
        data['metrics'] = {k: column(v) for k, v in self.metrics.items()}
        data['planes'], data['banks'] = {}, {}
        data['diameters'] = list(dict.fromkeys(diameters))
        for kind in self.src['sources']:
            print('Preparing', kind, 'micrographs', flush=True)
            planes = data['planes'][kind] = []
            for i in range(len(self.src['images'])):
                im = Image.open(io.BytesIO(self.images.field(i, kind)))
                buff = io.BytesIO()
                im.save(buff, format='JPEG', quality=90, optimize=True)
                planes.append('data:image/jpeg;base64,' + base64.b64encode(buff.getvalue()).decode())
            for d in data['diameters']:
                desc, metrics = self.features.get(kind, d)
                data['banks'][f'{kind}/{str(int(d)) if d==int(d) else str(d)}'] = dict(
                    coeff=base64.b64encode(np.ascontiguousarray(desc, dtype='<f2')).decode(),
                    metrics={k: column(v) for k, v in metrics.items()})
        path.write_text(html(data), encoding='utf8')
        print(f'Saved {len(data["uids"])} particles in {path.resolve()}', flush=True)

    def analyze(self, body, *, binary=False):
        kind, d = body.get('kind'), body.get('diameter')
        if kind not in self.src['sources'] or not valid_diameter(d, self.src):
            raise ValueError("Invalid analysis inputs.")
        run = body.get('run', '')
        if not isinstance(run, str) or (run and not re.fullmatch('[a-zA-Z0-9_-]{1,64}', run)):
            raise ValueError("Invalid analysis ID.")
        n = len(self.src['uids'])
        positive, negative = body.get('positive', []), body.get('negative', [])
        heap, matches, scorer, done = [], (), None, 0
        if positive:
            ids, count = ncc.example_indices(n, positive, negative)
            marked = set(ids.tolist())
        # A live search sees a fixed set of positions, even if the user
        # moves a hit while the remaining fields are being scored.
        with self.lock:
            if body.get('useSavedCenters') and body.get('revision') != self.rev:
                raise ValueError('Saved centers changed. Reload this review before ranking.')
            centers = center_map(body, self.src) if 'centers' in body else self.centers
        bank = self.bank(body)
        edits = bank.edits(kind, d, centers) if centers else {}

        def check_examples():
            missing = bank.images.missing(kind, ids)
            if missing is not None and missing.any():
                row = int(ids[missing][0])
                field = int(self.src['fields'][row])
                source = 'original' if kind == 'raw' else 'denoised'
                raise UnavailableExample(
                    f'Particle #{row+1} on M{field+1} has no usable {source} image. '
                    'Remove it from the examples or change the similarity source.')

        def report(phase, completed, total):
            # A polling thread can read the previous snapshot at any time.
            self.progress = dict(run=run, phase=phase, done=int(completed), total=int(total),
                                 matches=matches)

        def record(rows, block):
            nonlocal matches, done
            done += len(block)
            if run and done < n:
                missing = bank.images.missing(kind, rows)
                if missing is not None and missing.any():
                    block = np.where(missing, np.nan, block)
                if _add_matches(heap, rows, block, marked):
                    matches = tuple(heap)
            report('scoring', done, n)

        def score_ready(rows, vectors):
            nonlocal scorer
            if done + len(rows) == n:
                # The full cache is ready. Skip any remaining preview work.
                return
            if scorer is None:
                # Only cold searches need the exemplars ahead of their
                # fields. On a cache hit we never reopen any micrographs.
                refs = []
                check_examples()
                for start in range(0, len(ids), 4):
                    report('examples', start, len(ids))
                    chunk = ids[start:start+4]
                    missing = [i for i in chunk if i not in edits]
                    fresh = {}
                    if missing:
                        try:
                            crops = bank.images.crops(missing, kind, diameter=d)
                        except UnusableImage:
                            check_examples()
                            raise
                        fresh = dict(zip(missing, ncc.describe(crops)[0]))
                    refs.append([edits[i][0] if i in edits else fresh[i] for i in chunk])
                scorer = ncc.Scorer(np.concatenate(refs), count)
            record(rows, scorer.score(vectors))

        def update(completed, total):
            if not positive:
                report('metrics', completed, total)
            elif not run and completed < total:
                report('preparing', completed, total)

        report('preparing', 0, n)
        desc, metrics = bank.get(kind, d, progress=update, edits=edits,
                                         on_batch=score_ready if run and positive else None)
        scores = None
        if positive:
            check_examples()
            accelerator = self.images.accelerator
            rank = accelerator.ranker(n) if accelerator is not None else ncc.rank
            # Use the same contiguous, source-order blocks for final scores on
            # both cold and warm searches. BLAS rounding can depend on block size.
            if scorer is not None:
                report('finalizing', n, n)
                scores = rank(desc, positive, negative)
            else:
                scores = rank(desc, positive, negative, on_batch=record)
            missing = bank.images.missing(kind, slice(None))
            if missing is not None:
                scores[missing] = np.nan
        report('returning', n, n)
        result = dict(scores=scores if binary or scores is None else column(scores), metrics=None)
        if body.get('includeMetrics', True):
            result['metrics'] = metrics if binary else {k: column(v) for k, v in metrics.items()}
        unavailable = bank.images.unavailable(kind)
        if unavailable:
            result['unavailable'] = unavailable
        return result

    def plot_measurements(self, body, *, binary=False):
        """Read only committed rows. A plot must never take over preparation."""
        kind, diameter, start = body.get('kind'), body.get('diameter'), body.get('start')
        if (kind not in self.src['sources'] or not valid_diameter(diameter, self.src)
                or type(start) is not int or not 0 <= start <= len(self.src['uids'])):
            raise ValueError('Invalid measurement request.')
        with self.lock:
            bank = self.bank(body)
            if 'centers' in body:
                centers = center_map(body, self.src)
            elif body.get('revision') == self.rev:
                centers = self.centers
            else:
                raise ValueError('Saved centers changed. Reload this review.')
            status = self.preparation.status() if self.preparation else None
        # Counters for a different source or coordinate system cannot be used
        # to index this cache. Never use a browser-supplied completion count.
        done = 0
        if (status and status['diameter'] == diameter and
                status.get('alignment') == bank.src.get('alignment')):
            for step in (status['statistics'], status):
                if step['kind'] == kind:
                    done = step['done']
                    break
        result = bank.measurements(kind, diameter, start, done=done, centers=centers,
                                   limit=body.get('limit', 16384))
        result['paused'] = bool(status and status['paused'])
        if not binary:
            result['rows'] = column(result['rows'])
            result['metrics'] = {k: column(v) for k, v in result['metrics'].items()}
        return result

    def post(self, op, body, *, binary=False):
        if not isinstance(body, dict) or body.get('token') != self.token:
            raise ValueError("Session changed. Reload this page.")
        if op == 'tiles':
            return self.images.tiles(body)
        if op == 'class2d':
            center = (body['x'], body['y']) if 'x' in body or 'y' in body else None
            item, png = self.images.class_average(body['i'], body['scale'], center)
            if item is None:
                return dict(image=None, reason='No assigned class')
            if png is None:
                return dict(image=None, reason='The 2D class center is outside this crop.')
            return dict(classId=item['class_id'], probability=item['probability'],
                        endpoint=item['endpoint'], image='data:image/png;base64,' + base64.b64encode(png).decode())
        if op == 'bootstrap' and binary:
            return self.bootstrap()
        if op == 'measurements':
            return self.plot_measurements(body, binary=binary)
        if op == 'star':
            if 'star' not in self.src or not isinstance(body.get('rows'), list):
                raise ValueError('Choose particles from a RELION STAR review.')
            return self.src['star'].subset(body['rows'])
        if op == 'overlay':
            job = body.get('job')
            if not self.src.get('overlay') or not isinstance(job, str) or not 1 <= len(job) <= 1024:
                raise ValueError('Select a CryoSPARC particle output to compare.')
            with self.overlay_lock:
                if binary and 'overlay_arrays' in self.src:
                    return self.src['overlay_arrays'](job)
                return self.src['overlay'](job)
        if op == 'analysis':
            bank = self.bank(body)
            if not self.busy.acquire(False):
                raise ValueError("A ranking is already in progress.")
            success = False
            try:
                if self.preparation:
                    self.preparation.begin_search()
                result = self.analyze(body, binary=binary)
                success = True
                return result
            except UnavailableExample:
                success = None
                raise
            finally:
                if self.preparation:
                    self.preparation.end_search(body.get('kind'), body.get('diameter'), success, features=bank)
                self.progress = None
                self.busy.release()
        persistent = op in ('save', 'prepare', 'publish')
        with self.lock, (self.review_lock() if persistent else nullcontext()):
            if type(body.get('revision')) is not int or body.get('revision') != self.rev:
                raise ValueError('Another tab edited this session. Download your decisions before reloading.')
            if op == 'positions':
                if body.get('alignment') not in self.src.get('positions', {}):
                    raise ValueError('Choose an available CryoSPARC coordinate mode.')
                bank = self.bank(body)
                kind, diameter = body.get('kind'), body.get('diameter')
                if kind not in self.src['sources'] or not valid_diameter(diameter, self.src):
                    raise ValueError('Invalid scoring settings.')
                metrics = self.update_geometry(range(len(self.by_field)), bank)
                if self.preparation:
                    self.preparation.select(kind, diameter, self.centers, features=bank,
                                            stats_kind=self.statistics_source())
                if binary:
                    return dict(xy=wire.positions(bank.src['xy']), columns={
                        k: metrics[k].copy() for k in _GEOMETRY if k in metrics})
                return dict(xy=np.round(bank.src['xy'], 5).tolist(), columns={
                    k: column(metrics[k]) for k in _GEOMETRY if k in metrics})
            if op == 'preparation':
                if not self.preparation:
                    raise ValueError('Invalid background preparation request.')
                if 'workers' in body and 'paused' not in body:
                    self.images.workers = body['workers']
                elif 'workers' not in body and type(body.get('paused')) is bool:
                    self.preparation.pause(body['paused'])
                else:
                    raise ValueError('Change the worker count or pause state separately.')
                return self.preparation.status()
            if op == 'save':
                bank = self.bank(body)
                if 'patch' in body:
                    if 'doc' in body:
                        raise ValueError('Send either a full review or a patch.')
                    doc = merge_review_patch(self.doc, body['patch'], self.src)
                else:
                    doc = body.get('doc')
                centers = validate(doc, self.src)
                changed = {i for i in self.centers.keys() | centers.keys()
                           if centers.get(i) != self.centers.get(i)}
                moved = {i: centers[i] for i in changed if i in centers}
                # Compute before committing. A failed read cannot leave a
                # new coordinate paired with the previous descriptor.
                if moved:
                    bank.edits(doc['kind'], doc['diameter'], moved)
                atomic_save(self.session, dict(revision=self.rev+1, doc=doc))
                self.saved_file = self.session_stamp()
                self.rev += 1
                self.doc, self.centers, self.ticket = doc, centers, None
                reply = dict(revision=self.rev)
                if changed:
                    fields = sorted({self.src['fields'][i] for i in changed})
                    metrics = self.update_geometry(fields)
                    if bank is not self.features:
                        metrics = self.update_geometry(fields, bank)
                    rows = np.concatenate([self.by_field[f] for f in fields])
                    reply['geometry'] = dict(rows=rows if binary else rows.tolist(), columns={
                        k: metrics[k][rows] if binary else column(metrics[k][rows])
                        for k in _GEOMETRY if k in metrics})
                if self.preparation:
                    self.preparation.select(doc['kind'], doc['diameter'], centers, features=bank,
                                            stats_kind=self.statistics_source())
                return reply
            if op not in ('prepare','publish') or not self.src['publish'] or not self.doc:
                raise ValueError("Publication requires a saved CryoSPARC source.")
            if op == 'prepare':
                from inspector_bridge import field_groups
                self.ticket = None
                workspace = cs.ident(body.get('workspace'), 'W')
                groups = ({'selected': selected_rows(body['selection'], len(self.src['uids']))}
                          if 'selection' in body else publication_groups(self.doc, self.src))
                counts = self.src['preview'](groups)
                fields = field_groups(self.src['fields'], groups)
                micrographs = {name: len(indices) for name, indices in fields.items()}
                # The selection lives only in the browser. Freeze exactly the rows
                # previewed, even if the UI subsequently changes focus or filters.
                self.ticket = dict(key=secrets.token_hex(20), workspace=workspace,
                                   expires=time.monotonic()+300, groups=groups)
                return dict(workspace=workspace, counts=counts, micrographs=micrographs,
                            ticket=self.ticket['key'])
            plan, self.ticket = self.ticket, None
            if (not plan or plan['key'] != body.get('ticket') or plan['expires'] < time.monotonic()
                    or 'selection' in body):
                raise ValueError("Preview this export again.")
            groups = plan['groups']
            record = dict(workspace=plan['workspace'], revision=self.rev, review=self.doc,
                          limited_fields=self.src.get('limited_fields'),
                          endpoints=self.src['endpoints'], source=self.src['identity'])
            if 'selected' in groups:
                record['selected_uids'] = [self.src['uids'][i] for i in groups['selected']]
            log = self.directory / f'export-{time.time_ns()}.json'
            atomic_save(log, record)
            job = self.src['publish'](plan['workspace'], groups)
            atomic_save(log, dict(record, job=job))
            return dict(job=job)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, payload, mime='application/json', status=200):
        if mime == 'application/json':
            payload = encode(payload).encode('utf8')
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(payload)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Cross-Origin-Resource-Policy', 'same-origin')
        self.send_header('Content-Security-Policy', "default-src 'self'; img-src 'self' data: blob:; "
                         "script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
                         "worker-src blob:; frame-ancestors 'none'; form-action 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(payload)

    def serve(self):
        app = self.server.app
        u = urlsplit(self.path)
        host = self.headers.get('Host', '')
        origin = self.headers.get('Origin')
        if (host not in (f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}')
                or (origin or self.command == 'POST') and origin != 'http://' + host):
            return self.send({'error':'Use the local app address.'}, status=403)
        if isinstance(app, Chooser):
            if not u.path.startswith('/review/'):
                if app.primary and u.path not in (app.path, '/projects', '/check-source',
                                                  '/open-review', '/close-review'):
                    return self.review(app.primary, u, chooser=app.path, primary=True)
                return self.choose(app, u.path)
            match = re.fullmatch(r'/review/([a-f0-9]{24})/([a-z0-9]*)', u.path)
            if not match:
                return self.send({'error':'Unknown review.'}, status=404)
            with app.review(match[1]) as review:
                if review is None:
                    if self.command == 'GET' and not match[2]:
                        return self.send(f'<p>This review has closed. <a href="{app.path}">Open a review</a></p>'.encode(),
                                         'text/html; charset=utf-8', status=410)
                    return self.send({'error':'Review closed. Return to the chooser.'}, status=410)
                return self.review(review, u._replace(path='/'+match[2]), chooser=app.path)
        return self.review(app, u)

    def choose(self, chooser, path):
        if self.command == 'GET':
            if path == chooser.path:
                return self.send(chooser.page().encode('utf8'), 'text/html; charset=utf-8')
            if path == '/health':
                return self.send(dict(app='Particle Inspector', particles=0, fields=0, live=True,
                                      can_publish=not chooser.read_only, chooser=True))
        elif path in ('/projects','/check-source','/open-review','/close-review'):
            size = int(self.headers.get('Content-Length', '0'))
            if not 1 <= size <= 16384 or self.headers.get_content_type() != 'application/json':
                raise ValueError('Invalid chooser request.')
            body = json.loads(self.rfile.read(size))
            return self.send(chooser.post(path[1:], body))
        return self.send({'error':'Unknown chooser request.'}, status=404)

    def review(self, app, u, *, chooser=None, primary=False):
        binary = self.headers.get('Accept') == wire.MIME
        if self.command == 'POST':
            size = int(self.headers.get('Content-Length', '0'))
            mime = self.headers.get_content_type()
            limit = 16384 if u.path == '/tiles' else max(1 << 20, 80*len(app.src['uids'])+100000)
            if mime not in ('application/json', wire.MIME) or not 1 <= size <= limit:
                raise ValueError("Invalid request size or type.")
            raw = self.rfile.read(size)
            if len(raw) != size:
                raise ValueError('Incomplete request.')
            body = (wire.decode_request(u.path, raw, len(app.src['uids']))
                    if mime == wire.MIME else json.loads(raw))
            result = app.post(u.path[1:], body, binary=binary)
            if u.path == '/tiles':
                return self.send(result, 'application/octet-stream')
            if u.path == '/star':
                return self.send(result, 'text/plain; charset=utf-8')
            if binary and (u.path in ('/bootstrap', '/analysis', '/measurements', '/positions', '/overlay')
                           or u.path == '/save' and 'geometry' in result):
                return self.send(wire.encode(result), wire.MIME)
            return self.send(result)
        if u.path == '/':
            # Direct URLs and Resume links bypass the chooser's output check.
            if app.src.get('verify_revision'):
                try:
                    app.src['verify_revision']()
                except ValueError as exc:
                    page = f'<title>Particle Inspector</title><p>{escape(str(exc))}</p>'
                    if chooser:
                        page += f'<p><a href="{chooser}">Return to the chooser</a></p>'
                    return self.send(page.encode('utf8'), 'text/html; charset=utf-8', status=409)
            with app.lock:
                boot = app.metadata(defer=len(app.src['uids']) >= 1024)
            if chooser:
                boot['chooser'] = chooser
            return self.send(html(boot).encode('utf8'), 'text/html; charset=utf-8')
        if u.path == '/preparation':
            return self.send(app.preparation.status() if app.preparation else None)
        if u.path == '/progress':
            progress = app.progress
            run = parse_qs(u.query).get('run', [''])[0]
            if run:
                if not progress or progress['run'] != run:
                    return self.send(None)
                # Only sort and build the two lists when a browser actually polls.
                payload = progress.copy()
                hits = sorted(payload.pop('matches'), reverse=True)
                return self.send(dict(payload, best=[-i for _, i in hits],
                                      bestScores=[score for score, _ in hits]))
            return self.send([progress['done'], progress['total']] if progress else None)
        if u.path == '/health':
            health = dict(app='Particle Inspector', particles=len(app.src['uids']),
                          fields=len(app.src['images']), live=bool(app.src.get('endpoints')),
                          can_publish=bool(app.src['publish']))
            if primary:
                health['open_review'] = True
            if app.images.accelerator is not None:
                health['cuda'] = app.images.accelerator.status()
            # Older Lab Tunnels registrations match a literal substring in this response.
            if os.environ.get('INSPECTOR_LEGACY_PROBE') == '1':
                health['legacy'] = dict(app='Particle Curator')
            return self.send(health)
        query = {k:v[0] for k,v in parse_qs(u.query).items()}
        if u.path == '/column':
            with app.lock:
                key = query['key']
                values = (app.src['metrics'][key] if key == 'rlnClassNumber' and app.partial_classes
                          else app.metrics[key])
                result = wire.encode(values) if binary else column(values)
            return self.send(result, wire.MIME if binary else 'application/json')
        if u.path in ('/tile', '/field'):
            args = int(query['i']), query['kind'], float(query['lp']), float(query['contrast'])
            center = None
            if u.path == '/tile' and ('x' in query or 'y' in query):
                center = float(query['x']), float(query['y'])
            data = (app.images.field(*args) if u.path == '/field' else
                    app.images.tile(*args, float(query['scale']), center=center))
            return self.send(data, 'image/png')
        self.send({'error':'Unknown request.'}, status=404)

    def do_GET(self):
        try:
            self.serve()
        except (BrokenPipeError, ConnectionResetError):
            return
        except (ValueError, KeyError, TypeError, IndexError, RuntimeError) as exc:
            self.send({'error':str(exc)[:480]}, status=400)
        except Exception as exc:
            self.send({'error':f"{type(exc).__name__} while processing request. Check the source and connection."},
                      status=500)

    do_POST = do_GET


class PrivateServer(ThreadingUnixStreamServer):
    """Use an owner-only Unix socket behind a loopback SSH forward."""
    request_queue_size = 64

    def __init__(self, path, port):
        parent = path.parent.stat()
        if parent.st_uid != os.getuid() or parent.st_mode & 0o077:
            raise ValueError("Use a socket inside an owner-only directory (mode 700).")
        self.server_port = port
        super().__init__(str(path), Handler, bind_and_activate=False)
        try:
            self.server_bind()
            self.bound_path = path
            path.chmod(0o600)
            self.server_activate()
        except BaseException:
            self.server_close()
            raise

    def server_close(self):
        super().server_close()
        if getattr(self, 'bound_path', None):
            self.bound_path.unlink(missing_ok=True)
            self.bound_path = None


def checked_app(src, args, review_name):
    app = App(src, review_root(src['identity'], args.data), review_name, workers=args.workers,
              score_on=args.score_on, stats_on=args.stats_on)
    app.images.accelerator = getattr(args, 'accelerator', None)
    if not args.offline and (src.get('endpoints') or args.star or getattr(args, 'preview', None)):
        print(f"Checking first crop on {', '.join(src['sources'])} micrographs…", flush=True)
        # A masked first field is not evidence that the remaining fields
        # or the other source are bad. Keep row IDs and launch options intact.
        for row in app.features.first_rows():
            usable = False
            for kind in src['sources']:
                try:
                    app.images.tile(int(row), kind)
                except UnusableImage:
                    continue
                usable = True
            if usable:
                break
        else:
            raise ValueError('No usable micrographs for the loaded particles. Check the input images.')
    return app


def chooser_app(args):
    from inspector_bridge import open_connected
    auth = account(args)
    primary = None
    fresh = copy(args)
    if not args.choose:
        print('Reading particle and micrograph metadata…', flush=True)
        args.project = cs.ident(args.project, 'P')
        src = source(args, auth)
        if args.overlay:
            src['initial_overlays'] = args.overlay
        primary = checked_app(src, args, args.review_name)
        # A new job may only have original images, even if the first job
        # explicitly requested a denoised similarity or statistics source.
        fresh.score_on, fresh.stats_on = None, 'raw'

    def load(settings):
        options = dict(settings)
        name = options.pop('review_name')
        directory = args.project_dir
        if primary and options['project'] != args.project:
            directory = None
        src = open_connected(**options, instance_info=auth, project_dir=directory)
        return checked_app(src, fresh, name)

    return Chooser(args, auth, load, primary)


def serve_app(args, app):
    server = PrivateServer(args.socket, args.port) if args.socket else ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    with server as http:
        http.app = app
        initial = app.primary if isinstance(app, Chooser) else app
        if initial is None:
            label = 'Choose a CryoSPARC project and jobs in the browser.'
        else:
            initial.start_preparation(paused=args.no_precompute)
            label = f"{initial.src['name']}  {len(initial.src['uids']):,} particles."
        url = f'http://127.0.0.1:{http.server_port}/'
        print(f"{url}  {label} Control-C stops the app.", flush=True)
        try:
            if args.open:
                import webbrowser
                webbrowser.open(url)
            http.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            if isinstance(app, Chooser):
                app.close()
            else:
                app.preparation.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
        epilog='Example: python particle_inspector.py P1 J12:particles J3:exposures --diameter 180 --preview-fields 8 --open')
    for field in ('project','particles','micrographs'):
        parser.add_argument(field, nargs='?')
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument('--choose', action='store_true', help='Open the CryoSPARC chooser (default without job IDs). Use with IDs to prefill the form.')
    parser.set_defaults(p11=False, sample=False)
    if LOCAL_BENCHMARK:
        inputs.add_argument('--p11', action='store_true', help='Use the local benchmark catalog (preview only).')
        parser.add_argument('--p11-root', type=Path, default=LIVE/'p11')
        parser.add_argument('--sample', action='store_true', help='Use a smaller local benchmark.')
    inputs.add_argument('--preview', type=Path, help='Live Picker manifest with reference centers (preview only).')
    inputs.add_argument('--star', type=Path, help='RELION particle STAR with micrograph names and X/Y coordinates.')
    parser.add_argument('--micrograph-pixel-size', type=float, metavar='ANGSTROMS',
                        help='Override the micrograph sampling for all RELION fields in Å/px.')
    parser.add_argument('--apply-origins', action='store_true',
                        help='Subtract RELION X/Y origins from review centers. Export keeps the input rows.')
    parser.add_argument('--diameter', type=float, help='Particle diameter in Å.')
    parser.add_argument('--alignment', choices=('stored','2D','3D'), default='stored')
    parser.add_argument('--score-on', choices=('raw', 'denoised'),
                        help='Similarity source for a new review (denoised when available, otherwise raw).')
    parser.add_argument('--stats-on', choices=('raw', 'denoised'), default='raw',
                        help='Image statistics source for a new review (default raw).')
    parser.add_argument('--no-precompute', action='store_true',
                        help='Start with background descriptor and image statistics preparation paused.')
    parser.add_argument('--workers', type=int, choices=(4, 8), default=4,
                        help='CPU workers for descriptor preparation and uncached searches (default 4).')
    parser.add_argument('--cuda-device', metavar='PCI_ID',
                        help='Opt in to bounded NVIDIA search on a designated GPU by physical PCI bus ID (Linux).')
    parser.add_argument('--cuda-prep', action='store_true',
                        help='Also accelerate eligible descriptor crops and raw binning with --cuda-device.')
    parser.add_argument('--denoised', help='Denoised exposure job or JOB:OUTPUT.')
    parser.add_argument('--metrics', help='Optional UID-matched particle metrics job or JOB:OUTPUT.')
    parser.add_argument('--overlay', action='append', default=[], metavar='JOB:OUTPUT',
                        help='Open the browser with a comparison particle set. Repeat for multiple sets.')
    parser.add_argument('--instance-info', type=Path)
    parser.add_argument('--login', action='store_true', help='Renew the CryoSPARC login in this terminal.')
    parser.add_argument('--project-dir', type=Path, help='Project root for relative micrograph paths.')
    parser.add_argument('--data', type=Path, help='Review and cache directory (default ~/.particle-inspector for new datasets).')
    parser.add_argument('--review-name', help='Keep a separate saved review, initially copied from the default review.')
    parser.add_argument('--port', type=int, default=18894, help='Local browser port, including for SSH forwarding.')
    parser.add_argument('--socket', type=Path, help='Private Unix socket on the remote host, forwarded to --port.')
    parser.add_argument('--preview-fields', type=int, help='Limit review and export to the first N matched, occupied micrographs.')
    parser.add_argument('--read-only', action='store_true', help='Disable CryoSPARC job creation while allowing local review and downloads.')
    parser.add_argument('--open', action='store_true', help='Open the browser on this machine.')
    parser.add_argument('--offline', type=Path, help='Make a self-contained HTML file from a preview dataset.')
    args = parser.parse_args(argv)
    if not any((args.star, args.preview, args.p11, args.project, args.particles, args.micrographs)):
        args.choose = True
    if not 0 <= args.port <= 65535:
        parser.error('--port must be between 0 (automatic) and 65535.')
    if args.cuda_prep and not args.cuda_device:
        parser.error('--cuda-prep requires --cuda-device with an explicit PCI bus ID.')
    if args.cuda_device is not None:
        from inspector_cuda import Accelerator
        if args.offline:
            parser.error('CUDA is only available for live server reviews.')
        try:
            args.accelerator = Accelerator(args.cuda_device, prepare=args.cuda_prep)
        except ValueError as exc:
            parser.error(str(exc))
    if args.diameter is not None and not 0 < args.diameter < float('inf'):
        parser.error('--diameter must be positive and finite.')
    if args.socket and (args.offline or args.open or not 1 <= args.port <= 65535):
        parser.error('--socket needs the local SSH forwarding port and cannot use --open or --offline.')
    if args.preview_fields is not None and (args.preview_fields < 1 or args.preview or args.p11 or args.star):
        parser.error('--preview-fields requires connected input and a positive field count.')
    if args.sample and not args.p11:
        parser.error('--sample requires --p11')
    if args.overlay and (args.preview or args.p11 or args.star):
        parser.error('--overlay requires CryoSPARC particle and exposure jobs.')
    if not args.star and (args.apply_origins or args.micrograph_pixel_size is not None):
        parser.error('--apply-origins and --micrograph-pixel-size require --star.')
    if args.star:
        if args.diameter is None:
            parser.error('--star requires --diameter in Å.')
        if (any((args.project, args.particles, args.micrographs, args.denoised, args.metrics,
                 args.offline, args.login, args.instance_info))
                or args.alignment != 'stored' or args.score_on == 'denoised' or args.stats_on == 'denoised'):
            parser.error('Use --star with original micrographs and optional --apply-origins.')
    elif args.choose:
        if args.offline or args.overlay:
            parser.error('Use --choose for live reviews and add overlays inside each review.')
    elif args.p11 or args.preview:
        if any((args.project, args.particles, args.micrographs, args.denoised, args.metrics)):
            parser.error('Choose one local preview or the connected job inputs.')
    elif args.offline or not all((args.project,args.particles,args.micrographs,args.diameter)):
        parser.error('Use --star FILE --diameter Å, --preview DIR or PROJECT PARTICLES MICROGRAPHS --diameter Å.')
    os.umask(0o077)
    imports()
    try:
        return launch(args)
    finally:
        if args.cuda_device:
            args.accelerator.close()


def launch(args):
    if not (args.star or args.preview or args.p11):
        return serve_app(args, chooser_app(args))
    print('Reading particle and micrograph metadata…', flush=True)
    src = source(args)
    if args.sample:
        src = subset(src, [9,18,24,27,30,42,49,65,70,74,80,88,96,102,108,111])
    app = checked_app(src, args, args.review_name)
    if args.offline:
        diameters = [src['diameter']]
        if args.p11:
            diameters += [150,250,500,550]
        app.offline(args.offline, diameters)
        if args.open:
            import webbrowser
            webbrowser.open(args.offline.resolve().as_uri())
        return
    serve_app(args, app)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, RuntimeError, OSError, ImportError) as error:
        raise SystemExit(str(error)) from None
