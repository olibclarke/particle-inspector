"""Exercise decisions, import and chunked CSV export on 100,028 rows in offline Chrome."""
import csv
from urllib.parse import urlsplit

import numpy as np
from playwright.sync_api import sync_playwright

import particle_inspector as pc


class Review:
    def __init__(self):
        n = 100028
        self.data = dict(
            name='Decision check', identity='a'*64, livePreview=True, offline=False,
            token='b'*40, revision=0, diameter=72, low=[15, 200], sources=['raw'],
            keys=[], radial=[], recenter=True, deltas=True, binary=True, deferred=True, count=n,
            uids=[str(2**64-1-i) for i in range(n)],
            images=[dict(uid=str(i), name=str(i), shape=[256, 256], psize_A=2)
                    for i in range((n+63)//64)],
            fields=[i//64 for i in range(n)], xy=[[124, 128]]*n)
        self.saves = []
        self.pending = None
        self.opening = None
        self.delay = True

    def bootstrap(self):
        data = self.data
        doc = data.get('doc')
        if doc:
            doc = dict(doc, labels=np.asarray(doc['labels'], dtype=np.int8))
        body = pc.wire.encode(dict(uids=pc.wire.ids(data['uids']), fields=np.asarray(data['fields']),
                                   xy=pc.wire.positions(data['xy']), revision=data['revision'],
                                   doc=doc, metrics={}))
        self.opening.fulfill(content_type=pc.wire.MIME, body=body)
        self.opening = None
        self.delay = False

    def route(self, route):
        url = urlsplit(route.request.url)
        assert url.hostname == 'inspector.invalid'
        if url.path == '/':
            shell = dict(self.data, uids=None, fields=None, xy=None, doc=None)
            route.fulfill(content_type='text/html; charset=utf-8', body=pc.html(shell))
        elif url.path == '/bootstrap':
            assert route.request.headers['accept'] == pc.wire.MIME
            self.opening = route
            if not self.delay:
                self.bootstrap()
        elif url.path in ('/field', '/tile'):
            route.fulfill(content_type='image/svg+xml', body=(
                '<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32"/>'))
        elif url.path == '/save':
            raw = route.request.post_data_buffer
            binary = route.request.headers.get('content-type') == pc.wire.MIME
            body = (pc.wire.decode_request(url.path, raw, len(self.data['uids']))
                    if binary else route.request.post_data_json)
            assert body['revision'] == self.data['revision'] and 'doc' not in body
            assert self.pending is None and len(raw) < (63000 if binary else 512)
            self.saves.append(body['patch'])
            self.pending = route
        else:
            raise AssertionError(url)

    def finish(self, fail=False):
        route, self.pending = self.pending, None
        if fail:
            route.fulfill(status=400, json={'error': 'Simulated save failure'})
        else:
            data = self.data
            data['doc'] = pc.merge_review_patch(data.get('doc'), self.saves[-1], data)
            pc.validate(data['doc'], data)
            data['revision'] += 1
            route.fulfill(json={'revision': data['revision']})


def check(page, review):
    def pending():
        for _ in range(200):
            if review.pending:
                return review.saves[-1]
            page.wait_for_timeout(10)
        raise AssertionError('No pending autosave')

    def send(script):
        page.evaluate('() => {' + script + '}')
        return pending()

    def saved():
        review.finish()
        page.evaluate('writing')
        assert page.evaluate('change===savedChange')

    page.goto('https://inspector.invalid/')
    page.wait_for_function("document.querySelector('main').inert")
    page.keyboard.press('a')
    assert page.evaluate('!change && !ready')
    review.bootstrap()
    page.wait_for_function('rows.length===100028 && tiles.size>0')
    assert page.evaluate('data.uids[0]') == str(2**64-1)
    # Change a row during a slow save, undo it, redo and add another row.
    assert send('decide(1)')['labels'] == [[0, 1, 1]]
    page.evaluate('() => {historyStep(true); historyStep(false); choose(1); decide(-1)}')
    review.finish()
    assert pending() == dict(identity=review.data['identity'], labels=[[1, 1, -1]])
    saved()
    assert send('historyStep(true)')['labels'] == [[1, 1, 0]]
    saved()
    # Retain a failed center move and merge it into the next label update.
    assert send('movePick(0,[125,128])')['centers'] == {'0': [125, 128]}
    review.finish(fail=True)
    page.evaluate('writing')
    assert page.evaluate('change!==savedChange')
    next_edit = send('choose(5); decide(1)')
    assert next_edit['centers'] == {'0': [125, 128]} and next_edit['labels'] == [[5, 1, 1]]
    saved()
    page.reload()
    page.wait_for_function('rows.length===100028 && tiles.size>0')
    assert send('mark([5],1)') == dict(identity=review.data['identity'], positive=[5])
    saved()
    imported = send('''const doc=documentState();doc.labels.fill(-1);doc.centers={};
                       doc.positive=[];restore(doc);queueSave()''')
    assert imported['labels'] == [[0, 100028, -1]] and imported['centers'] == {'0': None}
    saved()
    assert page.evaluate('documentState()') == review.data['doc']
    fragmented = send('''const doc=documentState();
                         for(let i=0;i<n;i+=2)doc.labels[i]=1;
                         restore(doc);queueSave()''')
    packed = fragmented['packedLabels']
    assert packed == bytes([85])*12503 + bytes([5]) + bytes([1])*50014
    saved()
    assert review.data['doc']['labels'] == [1, -1]*50014
    page.reload()
    page.wait_for_function('ready && rows.length===100028')
    assert page.evaluate('documentState()') == review.data['doc']

    # Catch a single giant CSV string without allocating half a gigabyte.
    with page.expect_download() as event:
        largest = page.evaluate("""async () => {
            const Original = window.Blob;
            let largest = 0;
            window.Blob = class extends Original {
                constructor(parts, options) {
                    super(parts, options);
                    for (const p of parts) if (typeof p === 'string') largest = Math.max(largest, p.length);
                }
            };
            try { await csv(false); return largest; }
            finally { window.Blob = Original; }
        }""")
    assert 0 < largest < 2_000_000, largest
    with event.value.path().open(encoding='utf-8', newline='') as file:
        reader = csv.reader(file)
        assert next(reader) == ['source_row', 'particle_uid', 'micrograph_uid', 'decision', 'class', 'example']
        for i, uid in enumerate(review.data['uids']):
            assert next(reader) == [str(i+1), uid, str(i//64), 'rejected' if i % 2 else 'accepted', '', '']
        assert next(reader, None) is None


def main():
    pc.imports()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel='chrome', args=['--disable-background-networking'])
        context = browser.new_context(offline=True, service_workers='block')
        review = Review()
        context.route('**/*', review.route)
        page = context.new_page()
        page.set_default_timeout(8000)
        check(page, review)
        browser.close()
    print('100,028-row sparse saves, undo, retry, import, bulk packing and chunked CSV passed.')


if __name__ == '__main__':
    main()
