"""Offline Chrome regression for unusable micrographs, scores, plots and CSV."""
import csv
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import numpy as np
from playwright.sync_api import sync_playwright

import particle_inspector as pc
from test_app import AppTests, fake_source


def check(page, server, directory):
    source = dict(fake_source(), publish=None)
    read = source['read']
    wrong_shape = True

    def damaged(field, kind):
        plane = read(field, kind)
        if kind == 'denoised' and field == 0:
            plane[0, 0] = np.inf
        if field == 2:
            plane.fill(1)
            if kind == 'denoised':
                plane[0, 0] += np.finfo(np.float32).eps
        if wrong_shape and kind == 'raw' and field == 0:
            return plane[:-1]
        return plane

    def bad_field(route):
        query = urlsplit(route.request.url).query
        error = server.request('/field?' + query, status=400)
        route.fulfill(status=400, json=error)

    page.route('**/field?i=0&kind=denoised&*', bad_field)
    server.app = app = pc.App(dict(source, read=damaged), directory)
    app.start_preparation(paused=True)
    den = page.locator('#imageWarnings [data-source=denoised]')
    raw = page.locator('#imageWarnings [data-source=raw]')
    try:
        page.goto('https://inspector.invalid/')
        page.wait_for_function("ready && $('prepAction').textContent === 'Resume'")
        page.wait_for_function("tiles.size===6 && !tilesLoading()")
        assert page.locator('.photo img').count() == 2
        page.evaluate('watchPreparation()')
        assert '2 images unavailable · 4 picks' in den.inner_text()
        den.locator('summary').click()
        assert 'NaN or infinity (M1)' in den.inner_text()
        assert 'nearly constant pixels (M3)' in den.inner_text()
        assert 'similarity scores' in den.inner_text()
        # A structural error must still stop the pass and offer a real retry.
        page.click('#prepAction')
        page.wait_for_function("$('prepAction').textContent === 'Retry'")
        assert 'Original' in page.inner_text('#prepFailure')
        assert 'shape' in page.inner_text('#prepFailure')
        assert den.evaluate('el => el.open')
        wrong_shape = False
        page.click('#prepAction')
        page.wait_for_function("statsReady && !$('prepFailure').textContent")
        assert '1 image unavailable · 1 pick' in raw.inner_text()
        raw.locator('summary').click()
        assert 'constant pixels (M3)' in raw.inner_text()
        assert 'image measurements' in raw.inner_text()
        page.click('#positive')
        page.evaluate('writing')
        page.click('#rank')
        page.wait_for_function('!busy && scoresCurrent() && !rebuilding')
        assert page.evaluate('rows') == [0, 3, 1, 2, 4, 5]
        page.click('#direction')
        page.wait_for_function('!rebuilding')
        assert page.evaluate('rows') == [3, 0, 1, 2, 4, 5]
        page.click('.tile[data-row="1"]')
        page.wait_for_function("$('fieldhint').textContent.includes('NaN or infinity')")
        assert '—' in page.inner_text('#details')
        assert 'Unavailable' in page.inner_text('.tile[data-row="1"]')
        page.click('#views [data-kind=raw]')
        page.wait_for_function("$('fieldhint').hidden")
        page.click('#accept')
        page.click('#plots')
        for key, count in [('Similarity', 2), ('Background SD', 5)]:
            page.select_option('#plotX', key)
            page.wait_for_function("n => $('plotStats').textContent.includes(n+' plotted')", arg=count)
            assert f'{6-count} missing' in page.inner_text('#plotStats')
        page.click('#plotClose')
        page.click('#export')
        page.check('.exportMetrics input')
        with page.expect_download() as event:
            page.get_by_role('button', name='Decisions CSV').click()
        with event.value.path().open(encoding='utf-8') as file:
            rows = list(csv.DictReader(file))
        assert len(rows) == 6
        assert rows[1]['decision'] == 'accepted'
        for key, missing in [('Similarity', [1, 2, 4, 5]), ('Background SD', [4])]:
            assert [i for i, row in enumerate(rows) if not row[key]] == missing
            assert all(np.isfinite(float(row[key])) for row in rows if row[key])
        if page.is_visible('#close'):
            page.click('#close')
        page.select_option('#source', 'raw')
        page.evaluate('writing')
        assert not den.is_visible()
        assert 'similarity scores or image measurements' in raw.inner_text()
        page.reload()
        page.wait_for_function('ready')
        assert page.evaluate('labels[1]') == 1
        assert raw.is_visible()
        assert '2 images unavailable' in den.text_content()
    finally:
        app.preparation.close()
        page.unroute('**/field?i=0&kind=denoised&*', bad_field)

    # A completed pass with no valid rows should suggest the other source.
    def all_bad(field, kind):
        plane = read(field, kind)
        return np.zeros_like(plane) if kind == 'raw' else plane

    server.app = app = pc.App(dict(source, identity='all_bad', read=all_bad), directory)
    app.start_preparation()
    try:
        page.reload()
        page.wait_for_function('ready && statsReady')
        assert 'No usable images' in raw.inner_text() and 'Try Denoised' in raw.inner_text()
        assert not page.inner_text('#prepFailure')
    finally:
        app.preparation.close()


def main():
    pc.imports()
    server = AppTests()
    with TemporaryDirectory() as directory, sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel='chrome', args=['--disable-background-networking'])
        context = browser.new_context(offline=True, service_workers='block',
                                      viewport={'width': 1440, 'height': 980})
        context.route('**/*', server.browser_request)
        page = context.new_page()
        page.set_default_timeout(8000)
        errors = []
        page.on('pageerror', lambda exc: errors.append(str(exc)))
        check(page, server, directory)
        assert not errors, errors
        browser.close()
    print('Unavailable images, preparation failure and retry, ranking, plots, CSV and reload passed.')


if __name__ == '__main__':
    main()
