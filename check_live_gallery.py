"""Optional offline Playwright regression for progress updates in the live UI.

Run from particle-inspector with python -B check_live_gallery.py.
Requires Chrome. All HTTP responses, including saves, stay in memory.
"""
import json
from urllib.parse import parse_qs, urlsplit

from playwright.sync_api import sync_playwright

from particle_inspector import html


SCORES = [1., .64, .72, .27, .51, .84, .44, .11, .57, .37, .96, .53]
FIRST = [5, 1, 6]
HELD = [5, 2, 1, 8, 6, 9]
UPDATED = [10, 5, 2, 1, 8, 6, 9, 3]
FINAL = sorted(range(len(SCORES)), key=SCORES.__getitem__, reverse=True)
NEAREST = 'Nearest neighbor (Å)'


class Review:
    """Hold /analysis open while the real client polls /progress and saves edits."""

    def __init__(self):
        n = len(SCORES)
        self.page = html(dict(
            name='Gallery check', identity='test', livePreview=True, offline=False,
            token='test', revision=0, diameter=72, low=[15, 200], sources=['raw'],
            keys=[NEAREST], radial=[], uids=[f'uid-{i}' for i in range(n)],
            images=[dict(uid='1', name='Field 1', shape=[256, 256], psize_A=2)],
            fields=[0] * n, xy=[[40 + i % 4 * 56, 60 + i // 4 * 64] for i in range(n)]))
        self.saves = []
        self.pending = None
        self.runs = []
        self.best = FIRST

    def handle(self, route):
        request = route.request
        url = urlsplit(request.url)
        assert url.hostname == 'inspector.invalid', request.url
        query = parse_qs(url.query)
        if url.path == '/':
            route.fulfill(content_type='text/html; charset=utf-8', body=self.page)
        elif url.path in ('/field', '/tile'):
            route.fulfill(content_type='image/svg+xml', body=(
                '<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32"/>'))
        elif url.path == '/column':
            assert query['key'] == [NEAREST]
            route.fulfill(json=[50] * len(SCORES))
        elif url.path == '/save':
            body = request.post_data_json
            assert body['revision'] == len(self.saves)
            self.saves.append(body['doc'])
            route.fulfill(json={'revision': len(self.saves)})
        elif url.path == '/analysis':
            assert self.pending is None
            self.pending = route
            run = request.post_data_json
            self.runs.append(run)
            self.scored = set(run['positive'] + run['negative'])
        elif url.path == '/progress':
            run = self.runs[-1]['run']
            assert query['run'] == [run]
            self.scored.update(self.best)
            route.fulfill(json=dict(run=run, phase='scoring', total=len(SCORES),
                                    done=len(self.scored), best=self.best,
                                    bestScores=[SCORES[i] for i in self.best]))
        else:
            raise AssertionError(request.url)

    def finish(self, fail=False):
        route, self.pending = self.pending, None
        if fail:
            route.fulfill(status=400, json={'error': 'Test scoring failure'})
        else:
            route.fulfill(json={'metrics': None, 'scores': SCORES})


def check_gallery(page, review):
    def tile_order():
        # Virtualized views can reuse nodes, so check the actual visual order.
        return page.locator('#tiles .tile[data-row]').evaluate_all("""tiles => tiles
            .sort((a, b) => a.offsetTop-b.offsetTop || a.offsetLeft-b.offsetLeft)
            .map(t => +t.dataset.row)""")

    def check_partial(ids):
        page.wait_for_function("ids => $('searchBar').value === ids.length+1 && "
                               "rows[0] === ids[0] && rows.length === ids.length", arg=ids)
        assert page.locator('#searchProgress').is_visible()
        assert page.evaluate("busy && !meta.Similarity")
        assert page.evaluate("rows") == ids
        assert tile_order() == ids
        assert '0.840' in page.locator('#tiles [data-row="5"] .caption').inner_text()

    def check_selection(i):
        assert page.evaluate("i => focus === i && chosen.size === 1 && chosen.has(i)", i)
        assert page.locator(f'#tiles .tile.chosen[data-row="{i}"]').is_visible()
        assert page.locator('#details').get_attribute('title') == f'ID uid-{i}'
        assert page.evaluate("""i => ['#tiles .tile.chosen .photo img', '#magnify img'].every(
            selector => +new URL(document.querySelector(selector).src).searchParams.get('i') === i)""", i)

    page.goto('https://inspector.invalid/')
    page.locator('#tiles [data-row="0"]').click()
    page.keyboard.press('p')
    page.evaluate('writing')
    assert review.saves[-1]['positive'] == [0]
    page.locator('#rank').click()
    check_partial(FIRST)
    review.finish(fail=True)
    page.wait_for_function("!busy && $('searchProgress').hidden && "
                           "$('toast').textContent.includes('Test scoring failure')")
    assert page.evaluate("rows") == list(range(len(SCORES)))
    assert page.evaluate("!meta.Similarity")

    page.locator('#rank').click()
    check_partial(FIRST)
    assert review.runs[0]['run'] != review.runs[1]['run']
    assert review.runs[1]['positive'] == [0] and review.runs[1]['negative'] == []
    page.locator('#tiles [data-row="1"]').click()
    page.keyboard.press('a')
    page.evaluate('writing')
    assert review.saves[-1]['labels'][1] == 1
    page.locator('#undo').click()
    page.evaluate('writing')
    assert review.saves[-1]['labels'] == [0] * len(SCORES)
    page.locator('#tiles [data-row="6"]').click()
    page.keyboard.press('n')
    page.evaluate('writing')
    assert review.saves[-1]['negative'] == [6]
    page.locator('#tiles [data-row="5"]').click()
    page.locator('#holdResults').click()
    review.best = HELD
    page.wait_for_function("done => $('searchBar').value === done", arg=len(HELD) + 1)
    assert tile_order() == FIRST
    check_selection(5)
    page.locator('#holdResults').click()
    check_partial(HELD)
    review.best = UPDATED
    check_partial(UPDATED)
    check_selection(5)

    review.finish()
    page.wait_for_function("!busy && $('searchProgress').hidden")
    assert page.evaluate("meta.Similarity") == SCORES
    assert page.evaluate("rows") == FINAL
    assert tile_order() == FINAL
    assert page.evaluate("scoreSettings.positive") == [0]
    assert page.evaluate("scoreSettings.negative") == []
    assert page.evaluate("negative") == [6]
    check_selection(5)

    # Old similarities must not be paired with the new examples in exports.
    assert not page.evaluate('scoresCurrent()')
    page.click('#export')
    assert 'scores are omitted' in page.inner_text('#body')
    with page.expect_download() as event:
        page.get_by_role('button', name='Decisions CSV').click()
    assert 'Similarity' not in event.value.path().read_text().splitlines()[0]
    with page.expect_download() as event:
        page.get_by_role('button', name='Session JSON').click()
    saved = json.loads(event.value.path().read_text())
    assert saved['doc']['negative'] == [6] and 'scores' not in saved
    page.click('#close')

    # The edited counterexamples apply to the next search. A failed refinement
    # should leave the last successful scores and their full ordering intact.
    review.best = [11, 4, 3]
    page.locator('#rank').click()
    page.wait_for_function("busy && rows.length === 3 && rows[0] === 11")
    assert review.runs[-1]['negative'] == [6]
    assert page.evaluate("meta.Similarity") in (None, SCORES)
    review.finish(fail=True)
    page.wait_for_function("!busy && $('searchProgress').hidden")
    assert page.evaluate("rows") == FINAL
    assert page.evaluate("meta.Similarity") == SCORES
    assert page.locator('#rank').is_enabled()
    check_selection(5)

    # A selected particle may fall outside the provisional top three. Preserve
    # its identity and return to it when the complete list arrives.
    page.locator('#rank').click()
    page.wait_for_function("busy && rows.length === 3 && rows[0] === 11")
    page.locator('#tiles [data-row="4"]').click()
    review.best = [10, 5, 2]
    page.wait_for_function("rows[0] === 10 && rankAt[4] === -1")
    assert page.evaluate("focus === 4 && chosen.has(4)")
    assert page.locator('#tiles .chosen').count() == 0
    review.finish()
    page.wait_for_function("!busy")
    check_selection(4)

    # Change the filter mid-search, then finish between pointer down and up.
    # The current target moves from rank 3 to rank 4 at completion.
    page.locator('#rank').click()
    page.wait_for_function("busy && rows.length === 3 && rows[0] === 10")
    page.locator('#filter').click()
    page.locator('#metric').select_option(NEAREST)
    page.locator('#min').fill('40')
    page.locator('#apply').click()
    page.locator('#tiles [data-row="2"]').hover()
    page.mouse.down()
    with page.expect_response('**/analysis') as response:
        review.finish()
    response.value.finished()
    page.evaluate('new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))')
    page.mouse.up()
    page.wait_for_function("!busy")
    check_selection(2)
    assert page.evaluate("filter.key") == page.locator('#metric').input_value() == NEAREST

    # A live histogram uses the provisional scores. Its axis must stay put
    # until a pending mouse gesture finishes, even if all scores arrive.
    page.click('#filter')
    page.click('#plots')
    page.select_option('#plotX', 'Similarity')
    page.click('#rank')
    page.wait_for_function("busy && plots.frame && plots.x.max === 0.96 && rows.length === 3")
    box = page.locator('#plotCanvas').bounding_box()
    frame = page.evaluate('plots.frame')
    page.mouse.move(box['x'] + .95*frame['right'] + .05*frame['left'],
                    box['y'] + (frame['top']+frame['bottom'])/2)
    page.mouse.down()
    with page.expect_response('**/analysis') as response:
        review.finish()
    response.value.finished()
    assert page.evaluate("busy && plots.x.max === 0.96")
    page.mouse.up()
    page.wait_for_function("!busy && plots.x.max === 1 && rows.length === 1")
    assert page.evaluate("rows") == [10]
    page.click('#plotClear')
    assert page.evaluate('rows') == FINAL
    assert page.evaluate('scoresCurrent()')
    page.fill('#diameter', '100')
    page.locator('#diameter').blur()
    assert not page.evaluate('scoresCurrent()')

    # Native keyboard activation must survive the gallery shortcuts.
    page.press('#plotClose', 'Enter')
    assert page.locator('#plotPanel').is_hidden() and not page.evaluate('busy')
    page.press('#filter', 'Space')
    page.select_option('#metric', 'Particle number')
    page.fill('#min', '10')
    page.click('#apply')
    page.wait_for_function('rows.length===3')
    page.fill('#min', '')
    page.press('#min', '-')
    assert page.evaluate("$('min').validity.badInput")
    page.click('#apply')
    assert page.evaluate("rows.length===3 && filter.low===10")

    page.set_viewport_size(dict(width=980, height=690))
    page.click('#display')
    page.click('#plots')
    page.click('#scatter')
    assert page.evaluate("$('scroll').clientHeight>=100")
    assert page.evaluate("theme.yellow==='#ffdc51' && theme.bg==='#08111e'")


def main():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel='chrome', args=['--disable-background-networking'])
        context = browser.new_context(offline=True, service_workers='block')
        review = Review()
        context.route('**/*', review.handle)
        page = context.new_page()
        page.set_default_timeout(5000)
        check_gallery(page, review)
        browser.close()
    print('Progressive gallery, retry, selection, undo, counterexamples and filter checks passed.')


if __name__ == '__main__':
    main()
