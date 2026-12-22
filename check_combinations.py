"""Offline Chrome regression for sorting, plots and partially measured images.

Run python -B check_combinations.py. Generated inputs exercise both the local
and worker paths. All requests, including simulated saves, stay in memory.
"""
from base64 import b64decode
from itertools import product
from time import monotonic
from urllib.parse import urlsplit

import numpy as np
from playwright.sync_api import sync_playwright

import inspector_wire as wire
from particle_inspector import html


NUMBER, META, SCORE = 'Particle number', 'defocus_A', 'Similarity'
X, Y = 'Background SD', 'Interior − shell'
AXES = (META, SCORE, X, Y)
SORTS = (NUMBER, *AXES)


class Review:
    """Original measurements arrive in shuffled blocks. Denoised is complete."""

    def __init__(self, n):
        self.n = n
        self.done = self.searches = self.revision = 0
        self.kind = 'raw'
        self.errors = []
        self.hold = False
        self.held = None
        self.order = np.random.default_rng(9517).permutation(n)
        i = np.arange(n)
        # Repeated values test stable ties. Measured nulls and pending rows
        # should sort together at the end, but have different plot counts.
        self.values = {NUMBER: i + 1, META: (i*19 % 47).astype(float), SCORE: (i*31 + 1) % 251 / 256,
                       X: ((i*73 + 5) % 37).astype(float), Y: ((i*23 + 2) % 41 - 20).astype(float)}
        self.values[SCORE][0] = 1
        for key, step in zip(AXES, (17, 31, 19, 37)):
            self.values[key][step::step] = np.nan
        self.denoised = {X: 3*self.values[X] + 1, Y: 2 - 2*self.values[Y]}
        self.page = html(dict(
            name='Combination check', identity='test', offline=False, livePreview=True, token='test',
            revision=0, diameter=72, low=[4, 200], sources=['raw', 'denoised'], keys=[META],
            radial=[X, Y], precompute=True, deferred=True, binary=True, count=n,
            images=[dict(uid=str(j), name=f'Field {j}', shape=[256, 256], psize_A=2)
                    for j in range((n+63)//64)]))
        self.boot = wire.encode(dict(
            revision=0, fields=i//64, uids=wire.ids([str(j) for j in i]),
            xy=wire.positions(np.c_[20 + (i%8)*30, 20 + ((i//8)%8)*30]), metrics={META: self.values[META]},
            doc=dict(identity='test', kind='denoised', statsKind='raw', positive=[0], negative=[],
                     labels=[0]*n, classes=[], diameter=72)))

    def handle(self, route):
        request = route.request
        url = urlsplit(request.url)
        assert url.hostname == 'inspector.invalid', request.url
        if url.path == '/':
            route.fulfill(content_type='text/html; charset=utf-8', body=self.page)
        elif url.path == '/bootstrap':
            route.fulfill(content_type=wire.MIME, body=self.boot)
        elif url.path in ('/tile', '/field'):
            route.fulfill(content_type='image/svg+xml', body=(
                '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20"/>'))
        elif url.path == '/preparation':
            ready = dict(kind='denoised', diameter=72, done=self.n, total=self.n, state='ready')
            state = 'ready' if self.done == self.n else 'preparing' if self.done else 'paused'
            raw = dict(ready, kind='raw', done=self.done, state=state)
            stats = ready if self.kind == 'denoised' else raw
            route.fulfill(json=dict(ready, statistics=stats, paused=stats['state'] == 'paused'))
        elif url.path == '/analysis':
            assert request.post_data_json['positive'] == [0], 'Unexpected foreground measurement request'
            self.searches += 1
            route.fulfill(content_type=wire.MIME, body=wire.encode(dict(metrics=None, scores=self.values[SCORE])))
        elif url.path == '/measurements':
            body = request.post_data_json
            start = body['start']
            done, bank = (self.n, self.denoised) if body['kind'] == 'denoised' else (self.done, self.values)
            if start > done:
                start = 0
            ids = self.order[start:min(done, start + body['limit'])]
            payload = wire.encode(dict(start=start, done=done, paused=not done, rows=ids,
                                       metrics={k: bank[k][ids] for k in (X, Y)}))
            if self.hold:
                self.hold = False
                self.held = lambda: route.fulfill(content_type=wire.MIME, body=payload)
            else:
                route.fulfill(content_type=wire.MIME, body=payload)
        elif url.path == '/save':
            self.kind = request.post_data_json['doc']['statsKind']
            self.revision += 1
            route.fulfill(json={'revision': self.revision})
        else:
            raise AssertionError(request.url)


# Transfer the whole permutation as packed integers. Sending 100k individual
# Playwright values for every combination would dominate the test time.
SNAPSHOT = """() => {
    const bytes=new Uint8Array(Int32Array.from(rows).buffer);
    let ids='';
    for(let j=0;j<bytes.length;j+=8192)ids+=String.fromCharCode(...bytes.subarray(j,j+8192));
    const axis=a=>a && {min:a.min,max:a.max,counts:a.counts && Array.from(a.counts),edges:a.edges};
    return {ids:btoa(ids),sort:$('sort').value,direction,visible:!$('plotPanel').hidden,
        x:$('plotX').value,y:plots.xy?$('plotY').value:null,stats:$('plotStats').textContent,
        ax:axis(plots.x),ay:axis(plots.y),
        inverse:rows.every((i,j)=>rankAt[i]===j) && rankAt.reduce((s,j)=>s+(j>=0),0)===rows.length,
        tiles:[...tiles].every(([j,b])=>+b.dataset.row===rows[j])};
}"""


def check_plot(view, x, y, values, population, measured):
    assert (view['x'], view['y']) == (x, y)
    total = population.sum()
    pending = (population & ~measured).sum() if {x, y}.intersection((X, Y)) else 0
    plot = population & np.isfinite(values[x])
    if y:
        plot &= np.isfinite(values[y])
    count = plot.sum()
    stats = view['stats']
    assert stats.startswith(f"{count:,} " + ('pairs' if y else 'plotted')), stats
    for value, label in [(pending, 'pending'), (total-count-pending, 'missing')]:
        assert (f'{value:,} {label}' in stats if value else label not in stats), stats
    if not count:
        return
    for axis, key in ((view['ax'], x), (view['ay'], y)):
        if key:
            a = values[key][plot]
            assert (axis['min'], axis['max']) == (a.min(), a.max()), key
    if y:
        a, b = values[x][plot], values[y][plot]
        if a.std() and b.std():
            r = float(stats.split('Pearson r ')[1].split()[0])
            assert abs(r - np.corrcoef(a, b)[0, 1]) < .000501, stats
    else:
        counts, _ = np.histogram(values[x][plot], bins=view['ax']['edges'])
        np.testing.assert_array_equal(view['ax']['counts'], counts)


def check(page, review):
    n = review.n
    page.set_default_timeout(10000)
    page.route('**/*', review.handle)
    page.on('pageerror', lambda exc: review.errors.append(str(exc)))
    page.add_init_script("""window.replies=0;window.Worker=class extends Worker{
        constructor(url){super(url);this.addEventListener('message',()=>replies++)}
    };""")
    page.goto('https://inspector.invalid/')
    page.wait_for_function('ready && !busy && !rebuilding')
    page.click('#rank')
    page.wait_for_function('!busy && !rebuilding && meta.Similarity?.length===n')
    checks = 0

    def verify(sort, x=None, y=None, *, reverse=False, limit=None, brush=(), growing=False):
        nonlocal checks
        page.wait_for_function('!busy && !rebuilding')
        measured = np.zeros(n, bool)
        measured[review.order[:review.done]] = True
        values = dict(review.values)
        if review.kind == 'denoised':
            measured[:] = True
            values.update(review.denoised)
        for key in (X, Y):
            values[key] = np.where(measured, values[key], np.nan)

        def within(key, low, high):
            return (low <= values[key]) & (values[key] <= high)

        # The regular filter changes the plotted population. Brushing the
        # plot changes only the gallery, leaving the full distribution visible.
        population = within(*limit) if limit else np.ones(n, bool)
        mask = population.copy()
        for interval in brush:
            mask &= within(*interval)
        direction = 1 if (sort == NUMBER) != reverse else -1
        ids = np.flatnonzero(mask)
        expected = ids[np.argsort(direction*values[sort][ids], kind='stable')]
        case = (n, review.done, review.kind, sort, direction, x, y, limit, brush)
        deadline = monotonic() + 8
        while True:
            assert not review.errors, review.errors
            view = page.evaluate(SNAPSHOT)
            actual = np.frombuffer(b64decode(view['ids']), dtype=np.int32)
            try:
                assert (view['sort'], view['direction'], view['visible']) == (sort, direction, x is not None)
                assert view['inverse'] and view['tiles'], 'Stale rank lookup or gallery tiles'
                np.testing.assert_array_equal(actual, expected)
                if x:
                    check_plot(view, x, y, values, population, measured)
                checks += 1
                return
            except AssertionError as error:
                if not growing or monotonic() >= deadline:
                    raise AssertionError(f'Combination {case} failed with {view["stats"]}') from error
                page.wait_for_timeout(50)

    def click(control):
        page.evaluate('id=>$(id).click()', control)
        page.wait_for_function('!rebuilding')

    def axes(x, y=None):
        if page.is_hidden('#plotPanel'):
            click('plots')
        if page.evaluate('plots.xy') != bool(y):
            click('scatter' if y else 'histogram')
        page.evaluate("""async ([x,y])=>{
            $('plotX').value=x;
            if(y)$('plotY').value=y;
            await $('plotX').onchange();
        }""", [x, y])

    def order(key):
        page.select_option('#sort', key)
        page.wait_for_function('!rebuilding')

    def brush(*ranges):
        for axis, (_, low, high) in zip('XY', ranges):
            page.fill('#plot' + axis + 'Min', str(low))
            page.fill('#plot' + axis + 'Max', str(high))
        click('plotApply')
        return ranges

    def limit(key, low, high):
        page.evaluate("""([key,lo,hi])=>{
            $('metric').value=key;$('min').value=lo;$('max').value=hi;$('apply').click();
        }""", [key, low, high])
        return key, low, high

    def progress(done):
        review.done = done
        page.evaluate('watchPreparation()')

    def delay(trigger, *args):
        review.hold = True
        trigger(*args)
        deadline = monotonic() + 5
        while not review.held:
            assert monotonic() < deadline, 'No measurement request arrived'
            page.wait_for_timeout(25)
        release, review.held = review.held, None
        return release

    # Even the first pending measurement must leave metadata and sorting usable.
    verify(SCORE)
    release = delay(axes, X)
    order(META)
    axes(SCORE, META)
    verify(META, SCORE, META)
    axes(X)
    order(Y)
    verify(Y, X)
    release()
    order(X)
    verify(X, X)
    verify(X, X, limit=limit(Y, -5, 6))
    click('clearfilter')
    verify(X, X)
    progress(min(12179, n//2))
    verify(X, X, growing=True)

    for key in SORTS:
        order(key)
        for x, y in product(AXES, (None, *AXES)):
            axes(x, y)
            verify(key, x, y)
        click('direction')
        verify(key, Y, Y, reverse=True)
        axes(X)
        bounds = brush((X, 5, 21))
        verify(key, X, brush=bounds, reverse=True)
        axes(SCORE, Y)
        bounds = brush((SCORE, .25, .75), (Y, -12, 10))
        verify(key, SCORE, Y, brush=bounds, reverse=True)
        verify(key, SCORE, Y, brush=bounds, reverse=True, limit=limit(META, 4, 35))
        image_limit = limit(X, 7, 31)
        verify(key, SCORE, Y, brush=bounds, reverse=True, limit=image_limit)
        click('direction')
        verify(key, SCORE, Y, brush=bounds, limit=image_limit)
        click('clearfilter')
        click('plotClear')

    axes(X, Y)
    order(X)
    bounds = brush((X, 6, 24), (Y, -12, 9))
    click('plotSelect')
    chosen = page.evaluate('[...chosen]')
    assert chosen and page.evaluate('rows.length===chosen.size')
    progress(2*n//3)
    verify(X, X, Y, brush=bounds, growing=True)
    assert page.evaluate('[...chosen]') == chosen, 'Incoming measurements changed the selection'
    # If a writer restarts from an earlier checkpoint, the subset shrinks.
    # A hidden plot still filters the gallery and decisions must stay in it.
    click('plots')
    review.done = min(6000, n//5)  # Earlier than both initial selections.
    page.evaluate('plots.advance(n)')
    verify(X, brush=bounds, growing=True)
    remaining = set(review.order[:review.done])
    expected = [i for i in chosen if i in remaining]
    assert expected and len(expected) < len(chosen)
    assert page.evaluate('[...chosen]') == expected
    click('plots')
    click('plotClear')
    click('plots')
    verify(X)
    progress(3*n//4)
    verify(X, growing=True)
    verify(X, limit=limit(Y, -4, 5))
    click('clearfilter')

    # Switch faster than a worker can reply, then deliver the older batch.
    axes(SCORE, META)
    release = delay(progress, 4*n//5)
    changes = [(k, a, b) for k, a, b in zip(SORTS, AXES, reversed(AXES))] * 4 + [(SCORE, X, META)]
    page.evaluate("""changes=>{
        for(const [sort,x,y] of changes){
            $('sort').value=sort;$('sort').dispatchEvent(new Event('change'));
            $('plotX').value=x;$('plotY').value=y;$('plotX').dispatchEvent(new Event('change'));
        }
    }""", changes)
    release()
    verify(SCORE, X, META, growing=True)

    # Change banks while a raw batch is in flight. Its late reply must never
    # replace completed denoised columns, even when sorting by an image metric.
    order(X)
    axes(X, Y)
    release = delay(progress, 5*n//6)
    for kind in ('denoised', 'raw'):
        page.select_option('#statsSource', kind)
        page.evaluate('writing')
        assert review.kind == kind
        verify(X, X, Y, growing=True)
        if kind == 'denoised':
            with page.expect_response('**/measurements') as response:
                release()
            response.value.finished()
            page.evaluate('new Promise(requestAnimationFrame)')
        verify(X, X, Y)

    order(Y)
    axes(X, SCORE)
    progress(n)
    verify(Y, X, SCORE, growing=True)
    click('direction')
    verify(Y, X, SCORE, reverse=True)
    assert not review.errors and review.searches == 1, review.errors
    assert bool(page.evaluate('replies')) == (n >= 100000)
    print(f'{n:,} particles passed {checks} sort, plot, filter and progress checks.')


def main():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel='chrome', args=['--disable-background-networking'])
        for n in (257, 100028):
            with browser.new_context(offline=True, service_workers='block',
                                     viewport=dict(width=1470, height=960)) as context:
                check(context.new_page(), Review(n))
        browser.close()


if __name__ == '__main__':
    main()
