"""Exercise the plot controls in isolated Chrome with 100,800 known particles.

Run with python -B check_plots.py. The page, image
placeholders and metadata are served in memory. No review files are written.
"""
from time import perf_counter
from urllib.parse import parse_qs, urlsplit

from playwright.sync_api import sync_playwright

from particle_inspector import html


N = 100_800
NEAR = 'Nearest neighbor (Å)'
X, Y = 'alignments3D/alpha', 'defocus_A'
LEVELS = [-20, -10, 0, 10, 20, None]


def fixture():
    # Each complete 72-row block has the same 6 × 6 lattice twice, once
    # inside the regular gallery filter and once outside it.
    columns = {
        NEAR: [i // 36 % 2 for i in range(N)],
        X: LEVELS * (N // 6),
        Y: [LEVELS[i // 6 % 6] for i in range(N)],
        'Constant': [7] * N,
        'Large': [1e16] * N,
        'Close': [1 + (i % 6) * 1e-8 for i in range(N)],
        'Missing': [None] * N,
    }
    page = html(dict(
        name='Plot regression', identity='test', livePreview=True, offline=False,
        token='test', revision=0, diameter=72, low=[15, 200], sources=['raw'],
        keys=list(columns), radial=[], uids=list(map(str, range(N))),
        images=[dict(uid=str(i), name=f'Field {i}', shape=[256, 256], psize_A=2)
                for i in range(N // 36)],
        fields=[i // 36 for i in range(N)],
        xy=[[28 + i % 6 * 40, 28 + i // 6 % 6 * 40] for i in range(N)]))

    def handle(route):
        url = urlsplit(route.request.url)
        assert url.hostname == 'inspector.invalid' and route.request.method == 'GET'
        if url.path == '/':
            route.fulfill(content_type='text/html; charset=utf-8', body=page)
        elif url.path in ('/field', '/tile'):
            route.fulfill(content_type='image/svg+xml', body=(
                '<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32"/>'))
        elif url.path == '/column':
            route.fulfill(json=columns[parse_qs(url.query)['key'][0]])
        else:
            raise AssertionError(route.request.url)

    return handle


def check(page):
    errors = []
    page.set_default_timeout(8_000)
    page.on('pageerror', lambda exc: errors.append(str(exc)))
    page.goto('https://inspector.invalid/')
    page.wait_for_function('rows.length === n && tiles.size > 0')
    page.click('#direction')
    page.click('#plots')
    page.locator('#plotPanel').wait_for()
    filtered = False

    def verify(xs=range(6), ys=range(6)):
        # Check exact membership, descending sort order and virtualized tiles.
        expected = [i for i in reversed(range(36 if filtered else 0, 72))
                    if i % 6 in xs and i // 6 % 6 in ys]
        page.wait_for_function('size => !rebuilding && rows.length === size', arg=len(expected) * (N // 72))
        assert page.evaluate('''ids => rows.every((i,j) => i % 72 === ids[j % ids.length]
            && (!j || i < rows[j-1])) && tiles.size > 0 && tiles.size < 150 &&
            [...tiles.entries()].every(([rank,t]) => rows[rank] === +t.dataset.row)''', expected)

    def axis(key, name):
        page.select_option('#plot' + key, name)
        page.wait_for_function('key => !rebuilding && meta[key]?.length === n', arg=name)

    def stats(*counts):
        page.wait_for_function("""counts => counts.every(value =>
            $('plotStats').textContent.includes(value))""", arg=[f'{n:,}' for n in counts])

    def brush(start, end=None):
        page.wait_for_function("!rebuilding && plots.frame && plots.x && !$('plotPanel').hidden")
        box = page.locator('#plotCanvas').bounding_box()
        frame = page.evaluate('plots.frame')
        # The zero-valued particles fall in the center bin, or at the
        # center of the scatter. In an even histogram, 0 is a bin edge.
        assert page.locator('#plotCanvas').evaluate('''(el, f) => {
            const mid = plots.xy ? 0.5 : (Math.floor(plots.x.bins/2)+.5)/plots.x.bins;
            const x = (f.left+mid*(f.right-f.left)) * el.width/el.clientWidth;
            const y = (f.top+f.bottom)/2 * el.height/el.clientHeight;
            return el.getContext('2d').getImageData(x-5,y-5,10,10).data
                .some((v,i) => i%4!==3 && v>100);
        }''', frame)

        def point(x, y):
            return (box['x'] + frame['left'] + x * (frame['right'] - frame['left']),
                    box['y'] + frame['top'] + y * (frame['bottom'] - frame['top']))

        page.mouse.move(*point(*start))
        page.mouse.down()
        if end:
            page.mouse.move(*point(*end), steps=6)
        page.mouse.up()

    def shift_click(x):
        page.keyboard.down('Shift')
        try:
            brush((x, .5))
        finally:
            page.keyboard.up('Shift')

    verify()
    axis('X', X)
    stats(84_000, 16_800)
    brush((.5, .5))
    verify([2])
    # Extend, then cross the original anchor and extend again to the left.
    shift_click(40.5 / 41)
    verify([2, 3, 4])
    shift_click(10.5 / 41)
    verify([1, 2])
    shift_click(.5 / 41)
    verify([0, 1, 2])
    brush((30.5 / 41, .5))
    verify([3])
    shift_click(10.5 / 41)
    verify([1, 2, 3])
    page.click('#plotClear')
    verify()
    shift_click(.5 / 41)
    verify([0])
    page.click('#plotClose')
    page.click('#plots')
    shift_click(10.5 / 41)
    verify([0, 1])
    page.click('#plotClear')
    verify()
    start = perf_counter()
    brush((.86, .5), (.17, .5))
    verify([1, 2, 3])
    print(f'Histogram brush and gallery update took {perf_counter()-start:.3f} s')
    page.click('#plotSelect')
    assert page.evaluate('chosen.size === rows.length && rows.every(i => chosen.has(i))')
    page.click('#plotClose')
    assert page.locator('#plotPanel').is_hidden()
    verify([1, 2, 3])
    page.click('#dropBrush')
    verify()
    page.click('#plots')
    page.click('#scatter')
    axis('X', X)
    axis('Y', Y)
    stats(70_000, 30_800)
    assert 'Pearson r 0.000' in page.inner_text('#plotStats').replace('-0.000', '0.000')
    brush((.5, .5))
    verify()
    assert page.evaluate('focus % 36 === 14 && chosen.size === 1 && chosen.has(focus)')
    assert page.locator('#tiles .tile.chosen').is_visible()
    start = perf_counter()
    brush((.62, .38), (.19, .15))
    verify([1, 2], [3])
    print(f'Scatter brush and gallery update took {perf_counter()-start:.3f} s')
    page.click('#filter')
    page.select_option('#metric', NEAR)
    page.fill('#min', '1')
    page.click('#apply')
    filtered = True
    verify([1, 2], [3])
    page.click('#filter')
    if page.locator('#plotPanel').is_hidden():
        page.click('#plots')
    stats(35_000, 15_400)
    page.click('#plotSelect')
    assert page.evaluate('chosen.size === rows.length && rows.every(i => chosen.has(i))')
    page.fill('#plotXMin', '-20')
    assert page.locator('#plotSelect').is_disabled()
    page.fill('#plotXMax', '-10')
    page.fill('#plotYMin', '-10')
    page.fill('#plotYMax', '10')
    page.click('#plotApply')
    verify([0, 1], [1, 2, 3])
    axis('Y', X)
    stats(42_000)
    assert 'Identical values' in page.inner_text('#plotStats')
    page.fill('#plotYMin', '10')
    page.press('#plotYMin', 'Enter')
    verify([3, 4])
    assert 'any finite value' in page.inner_text('#summary')
    page.click('#histogram')
    verify()
    axis('X', 'Missing')
    stats(50_400)
    assert '0 plotted' in page.inner_text('#plotStats')
    verify()
    assert page.locator('#plotSelect').is_disabled()
    assert page.locator('#plotApply').is_disabled()
    assert not page.inner_text('#plotHint')
    axis('X', 'Large')
    assert page.evaluate('plots.x.counts[0] === rows.length && plots.x.lo < plots.x.hi')
    axis('X', 'Close')
    page.fill('#plotXMin', '1.00000001')
    page.fill('#plotXMax', '1.00000002')
    page.click('#plotApply')
    verify([1, 2])
    assert page.input_value('#plotXMin') == '1.00000001'
    assert '1.00000002' in page.inner_text('#summary')
    axis('X', 'Constant')
    stats(50_400)
    brush((.5, .5))
    verify()
    # With twelve bins the values at 0 and 20 test an internal and the
    # last edge. Applying the displayed limits must preserve membership.
    axis('X', X)
    brush((40.5 / 41, .5))
    verify([4])
    page.select_option('#plotBins', '12')
    # Rebinning keeps the filter but invalidates the old bin index.
    shift_click(.54)
    verify([2])
    assert '<' in page.inner_text('#plotXJoin')
    page.click('#plotApply')
    verify([2])
    page.fill('#plotXMax', '10')
    assert '<' not in page.inner_text('#plotXJoin')
    page.click('#plotApply')
    verify([2, 3])
    # A resize mid-gesture must not commit a range in the old pixel space.
    box = page.locator('#plotCanvas').bounding_box()
    page.mouse.move(box['x'] + box['width'] / 2, box['y'] + box['height'] / 2)
    page.mouse.down()
    page.set_viewport_size({'width': 960, 'height': 680})
    page.wait_for_function('w => plots.frame.right < w - 50', arg=box['width'])
    page.mouse.up()
    verify([2, 3])
    assert page.evaluate("$('plotPanel').scrollWidth <= $('plotPanel').clientWidth")
    page.click('#plotClear')
    brush((.97, .5))
    verify([4])
    shift_click(.54)
    verify([2, 3, 4])
    assert '<' not in page.inner_text('#plotXJoin')
    assert page.evaluate('!labels.some(Boolean) && !change && !revision')
    assert not errors, errors


if __name__ == '__main__':
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel='chrome', args=['--disable-background-networking'])
        context = browser.new_context(offline=True, service_workers='block',
                                      viewport={'width': 1440, 'height': 980}, device_scale_factor=2)
        context.route('**/*', fixture())
        check(context.new_page())
        browser.close()
    print('Plot filters, selections, sorting, missing values and constants passed.')
