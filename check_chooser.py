"""Exercise both chooser-first and direct CryoSPARC launches entirely offline."""
from types import SimpleNamespace
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright

from test_hub import HubTests


ROOT = 'https://inspector.invalid/'


def check_chooser(page, fixture):
    fixture.client.find_projects.return_value = [
        SimpleNamespace(uid='P1', title='Example <em>sample</em>'),
        SimpleNamespace(uid='P2', title='Other')]
    fixture.jobs['J3'].outputs['subset'] = fixture.picks
    fixture.launch()
    page.goto(ROOT)
    page.fill('#project', 'example')
    expect(page.locator('#project-list [role=option]')).to_have_count(1)
    page.press('#project', 'ArrowDown')
    page.press('#project', 'Enter')
    assert page.input_value('#project') == 'P1'
    assert page.inner_text('#projectNote') == 'Example <em>sample</em>'
    assert not page.locator('#projectNote em').count()
    page.fill('#particles', 'https://scope.example:39000/browse/P1-W2-J*#job(P1-J3)')
    page.fill('#micrographs', '1')
    page.fill('#diameter', '72')
    page.fill('#review_name', 'pilot')
    page.fill('#preview_fields', '3')
    page.click('#checkSource')
    expect(page.locator('#output-particles option')).to_have_count(3)
    expect(page.locator('#openReview')).to_be_disabled()
    page.select_option('#output-particles', 'J3:subset')
    expect(page.locator('#openReview')).to_be_enabled()
    page.check('#read_only')
    expect(page.locator('#openReview')).to_be_disabled()
    expect(page.locator('#output-particles')).to_have_count(0)
    page.click('#checkSource')
    page.select_option('#output-particles', 'J3:subset')
    assert page.input_value('#output-micrographs') == 'J1:micrographs'
    fixture.load.assert_not_called()
    # A completed rerun can leave all names and counts unchanged.
    fixture.jobs['J3'].model = SimpleNamespace(completed_count=2)

    def stale_output(route):
        # This one request must fail in the real in-memory handler. The next
        # open, after checking sources again, still has to return HTTP 200.
        request = route.request
        mime, body = fixture.http.request('/open-review', request.post_data_buffer, status=400,
                                          mime=request.headers['content-type'], raw=True)
        route.fulfill(status=400, content_type=mime, body=body)

    page.route(ROOT + 'open-review', stale_output, times=1)
    page.click('#openReview')
    expect(page.locator('#sourceError')).to_contain_text('changed')
    fixture.load.assert_not_called()
    page.click('#checkSource')
    page.select_option('#output-particles', 'J3:subset')
    page.click('#openReview')
    page.wait_for_url(ROOT + 'review/*/')
    page.wait_for_function('ready && !tilesLoading()')
    review_url = page.url
    opts = fixture.load.call_args.kwargs
    assert opts['read_only'] and opts['preview_fields'] == 3
    assert opts['particles'] == 'J3:subset' and opts['micrographs'] == 'J1:micrographs'
    assert page.evaluate("data.livePreview && !data.connected && $('openReviews').href") == ROOT
    page.click('[data-kind=raw]')
    page.wait_for_function("fieldState?.kind==='raw' && fieldState.img?.naturalWidth && !tilesLoading()")
    page.click('#accept')
    page.evaluate('writing')
    review, = fixture.http.app.reviews.values()
    assert review.app.doc['labels'][0] == 1
    page.goto(ROOT)
    row = page.locator('#reviewList .review')
    expect(row).to_contain_text('pilot')
    assert row.locator('a').get_attribute('href') == urlsplit(review_url).path
    row.locator('a').click()
    page.wait_for_url(review_url)
    page.wait_for_function('ready')
    fixture.load.assert_called_once()
    page.goto(ROOT)
    page.on('dialog', lambda dialog: dialog.accept())
    row.locator('button').click()
    expect(row).to_have_count(0)
    assert not fixture.http.app.reviews


def open_chooser(gallery):
    link = gallery.locator('#openReviews')
    expect(link).to_have_attribute('target', '_blank')
    expect(link).to_have_attribute('href', '/choose')
    with gallery.context.expect_page() as tab:
        link.click()
    chooser = tab.value
    chooser.wait_for_url(ROOT + 'choose')
    expect(chooser.locator('#project')).to_have_value('P1')
    for field in ('particles', 'micrographs', 'denoised', 'metrics', 'review_name', 'diameter', 'preview_fields'):
        expect(chooser.locator('#' + field)).to_have_value('')
    expect(chooser.locator('#alignment')).to_have_value('stored')
    expect(chooser.locator('#read_only')).to_be_checked()
    expect(chooser.locator('#read_only')).to_be_disabled()
    return chooser


def check_direct(page, fixture):
    fixture.jobs['J5'] = fixture.jobs['J3']
    fixture.launch('P1', 'J3:particles', 'J1:micrographs', '--diameter', '72', '--read-only')
    page.goto(ROOT)
    page.wait_for_function('ready && !tilesLoading()')
    other = open_chooser(page)
    row = other.locator('#reviewList .review')
    expect(row).to_have_count(1)
    expect(row.locator('a')).to_have_text('Resume')
    expect(row.locator('a')).to_have_attribute('href', '/')
    expect(row.locator('button')).to_have_count(0)
    fixture.load.assert_called_once()

    other.fill('#particles', 'J5')
    other.fill('#micrographs', 'J1')
    other.fill('#diameter', '72')
    other.fill('#review_name', 'comparison')
    other.click('#checkSource')
    other.click('#openReview')
    other.wait_for_url(ROOT + 'review/*/')
    other.wait_for_function('ready && !tilesLoading()')
    assert fixture.load.call_args.kwargs['particles'] == 'J5:particles'
    assert fixture.load.call_args.kwargs['read_only']
    assert page.url == ROOT and page.evaluate('data.token') != other.evaluate('data.token')
    other.click('#accept')
    other.evaluate('writing')
    page.click('#reject')
    page.evaluate('writing')

    # Resume each saved gallery from the new tab without replacing either original tab.
    active = open_chooser(other)
    expect(active.locator('#reviewList .review')).to_have_count(2)
    comparison = active.locator('#reviewList .review').filter(has_text='comparison')
    expect(comparison.locator('a')).to_have_attribute('href', urlsplit(other.url).path)
    active.locator('#reviewList a[href="/"]').click()
    active.wait_for_url(ROOT)
    active.wait_for_function('ready')
    assert active.evaluate('labels[0]') == -1
    other.reload()
    other.wait_for_function('ready')
    assert other.evaluate('labels[0]') == 1
    assert fixture.load.call_count == 2


def run(browser, scenario):
    fixture = HubTests()
    try:
        fixture.setUp()
        errors = []
        with browser.new_context(offline=True, service_workers='block') as context:
            context.set_default_timeout(7000)
            context.route('**/*', fixture.http.browser_request)
            context.on('page', lambda page: page.on('pageerror', lambda error: errors.append(str(error))))
            scenario(context.new_page(), fixture)
            assert not errors, errors
    finally:
        fixture.doCleanups()


def main():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel='chrome', args=['--disable-background-networking'])
        run(browser, check_chooser)
        run(browser, check_direct)
        browser.close()
    print('Default chooser, project search, output choice, direct launch, independent reviews and resume passed.')


if __name__ == '__main__':
    main()
