"""Check independent search and measurement sources with in-memory HTTP and Chrome.

Run python -B check_sources.py. Images are generated and the review is temporary.
"""
import csv
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

import numpy as np
from playwright.sync_api import sync_playwright

import particle_inspector as pc
from test_app import AppTests, fake_source


def brush_partial_plots(page):
    # Only rows 1, 2 and 5 belong to the first micrograph. Rows 1 and 2
    # share a center, and sit at the high end of the first histogram.
    def brush(left):
        page.wait_for_function("!busy && plots.frame && plots.x && (!plots.xy || plots.y)")
        box = page.locator('#plotCanvas').bounding_box()
        frame = page.evaluate('plots.frame')
        width = frame['right'] - frame['left']
        x, y = box['x'] + frame['left'], box['y'] + frame['top']
        page.mouse.move(x + left * width, y + 1)
        page.mouse.down()
        page.mouse.move(x + width - 1, box['y'] + frame['bottom'] - 1, steps=5)
        page.mouse.up()

    page.click('#plots')
    page.select_option('#plotX', 'Peak contrast (σ)')
    page.wait_for_function("plots.x?.counts?.reduce((a,b) => a+b,0) === 3")
    assert '3' in page.inner_text('#plotStats')
    brush(.5)
    page.wait_for_function("rows.join(',') === '1,2'")

    # Box the visible cloud. The unmeasured rows must stay out of the gallery
    # until their actual paired measurements arrive.
    page.click('#scatter')
    page.select_option('#plotY', 'Interior − shell')
    brush(0.01)
    page.wait_for_function("rows.join(',') === '1,2,5'")
    page.click('#plotSelect')
    assert page.evaluate("[...chosen]") == [1, 2, 5]
    return page.evaluate("plots.range")


def guard_analysis(page, errors):
    # Plots and sorting should read committed batches, even while paused.
    def reject(route):
        errors.append('Plot or sort requested a blocking analysis')
        route.abort()

    page.route('**/analysis', reject)
    return reject


def sorted_metadata_histogram(page, gradient):
    # A statistics sort may change gallery order but never the population
    # of a plot whose own column is complete.
    page.wait_for_function("""ids => !busy && !rebuilding && plots.frame &&
        rows.join(',') === ids.join(',') &&
        plots.x?.counts?.reduce((a,b) => a+b, 0) === n""",
        arg=np.argsort(-gradient, kind='stable').tolist())
    assert page.input_value('#sort') == 'Gradient coherence'
    values = page.evaluate('data.uids.map((_,i) => val(sortKey,i))')
    np.testing.assert_allclose(np.asarray(values, dtype=float), gradient, atol=1e-6)
    assert page.input_value('#plotX') == 'alignments3D/alpha'
    assert page.evaluate('[plots.x.min, plots.x.max]') == [10, 60]
    assert '6 plotted' in page.inner_text('#plotStats')


def check_background(page, app, *, image_sort=False):
    # Let the first three rows commit, then hold the second statistics batch
    # while the browser explores partial plots and pauses the worker.
    release = Event()
    crops = app.images.crops
    raw_batches = 0
    errors = []
    page.on('pageerror', lambda exc: errors.append(str(exc)))
    guard_analysis(page, errors)
    if image_sort:
        _, metrics = pc.ncc.describe(crops(range(6), 'raw'))
        gradient = metrics['Gradient coherence']
        partial = np.where(app.src['fields'] == 0, gradient, np.nan)

    def gated_crops(rows, kind, **kwargs):
        nonlocal raw_batches
        if kind == 'raw':
            raw_batches += 1
            if raw_batches == 2:
                assert release.wait(30)
        return crops(rows, kind, **kwargs)

    with patch('inspector_features._FIRST_BATCH', 3), patch.object(app.images, 'crops', gated_crops):
        app.start_preparation()
        try:
            page.goto('https://inspector.invalid/')
            page.wait_for_function("""ready && $('prepLabel').textContent.includes('ready') &&
                $('statsBar').value === 3 && $('statsBar').max === 6""")
            assert page.locator('#statsBar').is_visible()
            assert '3' in page.inner_text('#statsCount')
            if image_sort:
                # A slow first measurement reply must not block the metadata plot.
                held = []
                page.route('**/measurements', lambda route: held.append(route), times=1)
                with page.expect_request('**/measurements'):
                    page.select_option('#sort', 'Gradient coherence')
                page.click('#plots')
                page.select_option('#plotX', 'alignments3D/alpha')
                sorted_metadata_histogram(page, np.full_like(gradient, np.nan))
                held.pop().fallback()
                sorted_metadata_histogram(page, partial)
                # Keep an unmeasured row selected as its rank changes.
                page.click('.tile[data-row="0"]')
            else:
                bounds = brush_partial_plots(page)
            assert page.inner_text('#prepAction') == 'Pause'
            page.click('#prepAction')
            page.wait_for_function("$('prepAction').textContent === 'Resume'")
            assert app.preparation.status()['paused']
            assert app.preparation.status()['statistics']['done'] == 3
            if image_sort:
                page.wait_for_function("$('summary').textContent.includes('Resume to continue')")
            else:
                release.set()
            page.click('#prepAction')
            if image_sort:
                # Keep the last batch blocked until the paused message clears.
                page.wait_for_function("""$('prepAction').textContent === 'Pause' &&
                    $('summary').textContent.includes('3 pending') &&
                    !$('summary').textContent.includes('Resume to continue')""")
                release.set()
            page.wait_for_function("$('statsLabel').textContent.includes('ready')")
            status = app.preparation.status()
            assert not status['paused'] and status['state'] == status['statistics']['state'] == 'ready'
            assert status['statistics']['done'] == 6
            if image_sort:
                sorted_metadata_histogram(page, gradient)
                assert page.evaluate('[...chosen]') == [0]
            else:
                # Row 4 falls inside the existing box. It should join the gallery,
                # but not the selection that the user made before it was measured.
                page.wait_for_function("rows.join(',') === '1,2,4,5'")
                assert page.evaluate("plots.range") == bounds
                assert page.evaluate("[...chosen]") == [1, 2, 5]
            assert not errors, errors
            assert app.rev == 0
        finally:
            release.set()
            app.preparation.close()


def decisions_csv(page):
    page.click('#export')
    page.check('.exportMetrics input')
    with page.expect_download() as event:
        page.get_by_role('button', name='Decisions CSV').click()
    with event.value.path().open(encoding='utf-8') as file:
        return list(csv.DictReader(file))


def check_paused_export(page, app):
    errors = []
    page.on('pageerror', lambda exc: errors.append(str(exc)))
    reject = guard_analysis(page, errors)
    page.goto('https://inspector.invalid/')
    page.wait_for_function('ready && !rebuilding')
    page.select_option('#sort', 'Gradient coherence')
    page.click('#plots')
    page.select_option('#plotX', 'Background SD')
    page.wait_for_function("""!rebuilding && $('plotStats').textContent.includes('6 pending') &&
        $('summary').textContent.includes('Resume to continue')""")
    page.click('.tile[data-row="1"]')
    page.click('.tile[data-row="3"]', modifiers=['Shift'])
    assert page.evaluate('[...chosen]') == [1, 2, 3]

    # Only this explicit export may complete the measurements while paused.
    page.unroute('**/analysis', reject)
    rows = decisions_csv(page)
    page.click('#close')
    _, metrics = pc.ncc.describe(app.images.crops(range(6), 'raw'))
    for key in ('Gradient coherence', 'Background SD'):
        np.testing.assert_allclose([float(row[key]) for row in rows], metrics[key], atol=1e-6)
    page.wait_for_function("""ids => !busy && !rebuilding && rows.join(',') === ids.join(',') &&
        plots.x?.counts?.reduce((a,b) => a+b,0) === n""",
        arg=np.argsort(-metrics['Gradient coherence'], kind='stable').tolist())
    sd = metrics['Background SD']
    np.testing.assert_allclose(page.evaluate('[plots.x.min, plots.x.max]'), [sd.min(), sd.max()], atol=1e-6)
    assert 'pending' not in page.text_content('#summary')
    assert page.evaluate('[...chosen]') == [1, 2, 3]
    assert app.preparation.status()['paused'] and app.rev == 0
    assert not errors, errors


def check(page, app):
    errors = []
    page.on('pageerror', lambda exc: errors.append(str(exc)))
    scores, metrics = {}, {}
    for kind in app.src['sources']:
        crops = app.images.crops(range(len(app.src['uids'])), kind)
        descriptors, metrics[kind] = pc.ncc.describe(crops)
        scores[kind] = pc.ncc.rank(descriptors, [0], [])
    assert not np.allclose(scores['raw'], scores['denoised'])

    def sources(search, statistics):
        page.wait_for_function('ready && tiles.size > 0 && !busy')
        assert page.input_value('#source') == search
        assert page.input_value('#statsSource') == statistics

    def ranking(kind):
        page.wait_for_function('!busy && scoresCurrent()')
        np.testing.assert_allclose(page.evaluate('meta.Similarity'), scores[kind], atol=1e-6)
        assert page.evaluate('rows') == np.argsort(-scores[kind], kind='stable').tolist()

    def histogram(kind):
        sd = metrics[kind]['Background SD']
        page.wait_for_function('''v => !busy && plots.frame && plots.x &&
            Math.abs(plots.x.max - v) < 1e-6''', arg=float(sd.max()))
        np.testing.assert_allclose(page.evaluate('plots.x.min'), sd.min(), atol=1e-6)
        values = page.evaluate('data.radial.map(k => data.uids.map((_,i) => val(k,i)))')
        np.testing.assert_allclose(values, list(metrics[kind].values()), atol=1e-6)

    page.goto('https://inspector.invalid/')
    sources('denoised', 'raw')
    page.click('#positive')
    page.evaluate('writing')
    page.click('#rank')
    ranking('denoised')
    reject = guard_analysis(page, errors)
    page.click('#plots')
    with page.expect_response('**/measurements') as response:
        page.select_option('#plotX', 'Background SD')
    assert response.value.ok and app.preparation.status()['statistics']['done'] == 0
    page.wait_for_function("""!busy && !rebuilding && $('plotStats').textContent.includes('6 pending')
        && $('prepAction').textContent === 'Resume'""")
    assert '0 plotted' in page.inner_text('#plotStats')
    assert not errors, errors
    page.click('#prepAction')
    histogram('raw')
    page.unroute('**/analysis', reject)
    ranking('denoised')

    # Only the histogram changes. No extra search is needed.
    page.select_option('#statsSource', 'denoised')
    histogram('denoised')
    ranking('denoised')
    page.select_option('#source', 'raw')
    page.evaluate('writing')
    assert not page.evaluate('scoresCurrent()')
    histogram('denoised')
    page.click('#rank')
    ranking('raw')
    histogram('denoised')
    assert app.doc['kind'] == 'raw' and app.doc['statsKind'] == 'denoised'

    # Export without opening a plot first. Lazy loading must use the saved
    # statistics source even though the active search uses the other image.
    page.reload()
    sources('raw', 'denoised')
    page.click('#rank')
    ranking('raw')
    rows = decisions_csv(page)
    for key, expected in dict(metrics['denoised'], Similarity=scores['raw']).items():
        np.testing.assert_allclose([float(row[key]) for row in rows], expected, atol=1e-6)
    assert not errors, errors


def main():
    pc.imports()
    # Independent textures distinguish the two NCC rankings. A scale change
    # also separates the background SD histograms by a wide margin.
    planes = np.random.default_rng(837).normal(size=(3, 172, 192)).astype(np.float32) * .1
    src = dict(fake_source(), publish=None)
    raw = src['read']
    src['read'] = lambda field, kind: raw(field, kind) if kind == 'raw' else planes[field]
    server = AppTests()
    with TemporaryDirectory() as directory, sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel='chrome', args=['--disable-background-networking'])
        context = browser.new_context(offline=True, service_workers='block',
                                      viewport={'width': 1440, 'height': 980})
        context.route('**/*', server.browser_request)
        context.set_default_timeout(8000)
        # Separate cache so the search and measurement tests still start cold.
        server.app = pc.App(dict(src, identity='background'), directory)
        page = context.new_page()
        check_background(page, server.app)
        page.close()
        metrics = {**src['metrics'], 'alignments3D/alpha': np.arange(10, 61, 10)}
        server.app = pc.App(dict(src, identity='background-sort', metrics=metrics), directory)
        page = context.new_page()
        check_background(page, server.app, image_sort=True)
        page.close()
        for source, scenario in ((dict(src, identity='paused-export'), check_paused_export), (src, check)):
            server.app = pc.App(source, directory)
            page = context.new_page()
            server.app.start_preparation(paused=True)
            try:
                scenario(page, server.app)
            finally:
                server.app.preparation.close()
                page.close()
        browser.close()
    print('Statistics progress, incremental sorting, plots and selection, pause/resume, independent NCC and measurements, reload and CSV passed.')


if __name__ == '__main__':
    main()
