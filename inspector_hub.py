"""Browser-based CryoSPARC source selection and isolated, resumable reviews."""
from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import secrets
import threading

HERE = Path(__file__).resolve().parent


@dataclass
class Review:
    app: object
    settings: dict
    requests: int = 0

    def info(self, key):
        src = self.app.src
        name = src['name']
        if self.app.review_name:
            name += ' · ' + self.app.review_name
        url = '/' if key is None else f'/review/{key}/'
        return dict(id=key, name=name, url=url, particles=len(src['uids']),
                    fields=len(src['images']), read_only=not bool(src['publish']))


class Chooser:
    """Own one SDK account, with distinct request paths and tokens per open review."""

    def __init__(self, args, auth, load, primary=None):
        self.auth = auth
        self.load = load
        self.read_only = args.read_only
        self.paused = args.no_precompute
        self.defaults = {k: getattr(args, k) for k in (
            'project', 'particles', 'micrographs', 'denoised', 'metrics', 'alignment',
            'diameter', 'preview_fields', 'review_name', 'read_only')}
        self.token = secrets.token_hex(20)
        self.reviews = {}
        self.primary = primary
        self.path = '/choose' if primary else '/'
        if primary:
            # Keep the command-line review at / for the life of the server.
            # A null ID cannot be submitted as a valid close-review request.
            settings = self.defaults.copy()
            for key in ('particles', 'micrographs', 'denoised', 'metrics'):
                if settings[key]:
                    settings[key] = primary.src['endpoints'][key]
            self.reviews[None] = Review(primary, settings)
            self.defaults = dict(project=args.project, alignment='stored', read_only=self.read_only)
        self.lock = threading.Lock()
        self.opening = threading.Lock()
        self.stopped = False

    def page(self):
        with self.lock:
            reviews = [review.info(key) for key, review in self.reviews.items()]
        data = dict(token=self.token, read_only=self.read_only, defaults=self.defaults, reviews=reviews)
        return ((HERE / 'inspector_chooser.html').read_text()
                .replace('/* STYLE */', (HERE / 'inspector.css').read_text())
                .replace('/* CLIENT */', (HERE / 'inspector_chooser.js').read_text())
                .replace('/* DATA */', json.dumps(data, allow_nan=False).replace('<', r'\u003c')))

    def post(self, op, body):
        import inspector_choices as choices
        if not isinstance(body, dict) or body.get('token') != self.token:
            raise ValueError('The chooser changed. Reload this page.')
        if op == 'projects':
            return dict(projects=choices.projects(self.auth))
        if op == 'close-review':
            key = body.get('id')
            with self.lock:
                if not isinstance(key, str) or key not in self.reviews:
                    raise ValueError('This review is already closed. Refresh the list.')
                if self.reviews[key].requests:
                    raise ValueError('The review is busy. Wait for the current request to finish and try again.')
                review = self.reviews.pop(key)
            review.app.preparation.close()
            return dict(closed=True)
        if op not in ('check-source', 'open-review'):
            raise ValueError('Unknown chooser request.')
        options = choices.settings(body.get('settings'), read_only=self.read_only)
        # Check again on open. No browser-provided counts, credentials or file paths
        # are used when a job is loaded, even after a successful metadata check.
        outputs = choices.check(self.auth, options, include_revisions=True)
        if op == 'check-source':
            return dict(outputs=outputs)
        for field, items in outputs.items():
            if len(items) != 1:
                raise ValueError('Check sources and select one compatible output for each job.')
            options[field] = items[0]['endpoint']
        current = {field: items[0]['revision'] for field, items in outputs.items()}
        if 'revisions' in body and body['revisions'] != current:
            raise ValueError('A job output changed after Check sources. Check sources again before opening.')

        def check_loaded(app):
            loaded = app.src.get('output_revisions')
            if loaded is not None and any(loaded.get(k) != v for k, v in current.items()):
                raise ValueError('The job outputs changed. Check sources again and use a fresh review name.')

        if not self.opening.acquire(False):
            raise ValueError('Another review is opening. Wait for it to finish and try again.')
        try:
            with self.lock:
                for key, review in self.reviews.items():
                    if options == review.settings:
                        check_loaded(review.app)
                        return review.info(key)
            # Large metadata reads must not lock other galleries or the project list.
            app = self.load(options)
            check_loaded(app)
            with self.lock:
                if self.stopped:
                    raise ValueError('Inspector is closing.')
                if any(r.app.session == app.session for r in self.reviews.values()):
                    raise ValueError('These particles already have an open review. Resume it or choose a different review name.')
                key = secrets.token_hex(12)
                review = Review(app, options)
                app.start_preparation(paused=self.paused)
                self.reviews[key] = review
                return review.info(key)
        finally:
            self.opening.release()

    @contextmanager
    def review(self, key):
        # Resolve even read-only operations (images, columns, progress) by
        # review. A stale tab must never start displaying another dataset.
        with self.lock:
            item = self.reviews.get(key)
            if item:
                item.requests += 1
        try:
            yield item.app if item else None
        finally:
            if item:
                with self.lock:
                    item.requests -= 1

    def close(self):
        with self.lock:
            self.stopped = True
            opened = list(self.reviews.values())
            self.reviews.clear()
        for item in opened:
            if item.app.preparation is not None:
                item.app.preparation.close()
