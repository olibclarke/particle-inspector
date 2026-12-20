"""Optional offline Chrome check for the live app's particle center edits.

Run from particle-inspector with python -B check_recenter.py.
Uses the real HTTP handler, generated test images and a temporary review. No sockets.
"""
from tempfile import TemporaryDirectory
from urllib.parse import parse_qsl, urlsplit

import numpy as np
from playwright.sync_api import sync_playwright

import particle_inspector as pc
from test_app import AppTests, fake_source


def check_recenter(page, server, directory):
    src = server.app.src
    original = src['xy'].copy()
    start = original[0]
    pixel_size = src['images'][src['fields'][0]]['psize_A']
    width_px = src['diameter'] / pixel_size

    def ready():
        page.wait_for_function('fieldState?.img?.naturalWidth > 0')
        assert page.evaluate('data.recenter')

    def selected(i):
        assert page.evaluate('i => focus === i && chosen.size === 1 && chosen.has(i)', i)
        assert page.locator(f'#tiles .chosen[data-row="{i}"]').is_visible()
        assert page.locator('#details').get_attribute('title') == 'ID ' + src['uids'][i]

    def check_center(expected, kind='denoised'):
        selected(0)
        page.evaluate('writing')
        state = page.evaluate('documentState()')
        assert state == server.app.doc
        assert state['positive'] == [0] and not any(state['labels'])
        np.testing.assert_array_equal(src['xy'], original)
        np.testing.assert_array_equal(page.evaluate('data.xy'), original)
        centers = state.get('centers', {})
        assert page.locator('#resetcenter').is_visible() == bool(centers)
        if np.array_equal(expected, start):
            assert not centers
            current = start
        else:
            assert list(centers) == ['0'], centers
            current = np.asarray(centers['0'])
            np.testing.assert_allclose(current, expected, atol=.15)
        # Both picks have the other as their nearest neighbor.
        distances = page.evaluate("[0, 3].map(i => meta['Nearest neighbor (Å)'][i])")
        np.testing.assert_allclose(distances, np.linalg.norm(current - original[3]) * pixel_size,
                                   atol=.001)
        if page.locator('#plotPanel').is_visible():
            np.testing.assert_allclose(page.evaluate('plots.x.max'), distances[0], atol=.001)
        for selector in ('#magnify img', '#tiles .chosen img', '#pos img'):
            img = page.locator(selector)
            url = img.evaluate('async img => {await img.decode(); return img.dataset.tileUrl || img.src}')
            query = dict(parse_qsl(urlsplit(url).query))
            assert query['i'] == '0' and query['kind'] == kind, query
            if centers:
                np.testing.assert_allclose([float(query[k]) for k in 'xy'], current, atol=.001)
        return current

    def crop_pixels():
        return page.locator('#magnify img').evaluate('''async img => {
            await img.decode();
            const c = document.createElement('canvas');
            c.width = c.height = 32;
            c.getContext('2d').drawImage(img, 0, 0, 32, 32);
            return c.toDataURL();
        }''')

    def click_crop(center, scale, dx, dy):
        img = page.locator('#magnify img')
        assert img.evaluate('async img => {await img.decode(); return +img.dataset.scale}') == scale
        box = img.bounding_box()
        size = np.array([box['width'], box['height']])
        middle = [box['x'], box['y']] + size / 2
        target = np.round(middle + size * [dx, dy])
        page.mouse.click(*target)
        return check_center(center + (target - middle) / size * width_px * scale)

    def field_position(center):
        # Compute from known image coordinates, independently of marker hit testing.
        t = page.evaluate('transform()')
        box = page.locator('#field').bounding_box()
        origin = np.array([box['x'] + t['x'], box['y'] + t['y']])
        return origin + (center + .5) * t['factor'], t['factor']

    def drag(at, delta, cancel=False):
        page.mouse.move(*at)
        page.mouse.down()
        page.mouse.move(*(at + delta), steps=5)
        if cancel:
            assert page.evaluate('drag?.row === 0 && !!drag.preview')
            page.keyboard.press('Escape')
            assert page.evaluate('!drag')
        page.mouse.up()

    def drag_pick(center, delta):
        at, factor = field_position(center)
        before = page.evaluate('offset')
        # Start inside the circle but away from the center. Only the delta counts.
        drag(at + [8, -6], delta)
        np.testing.assert_allclose(page.evaluate('offset'), before)
        return check_center(center + np.array(delta) / factor, 'raw')

    def pan(at):
        before = np.array(page.evaluate('offset'))
        revision = server.app.rev
        drag(at, [16, -11])
        page.evaluate('writing')
        np.testing.assert_allclose(page.evaluate('offset'), before + [16, -11], atol=.01)
        assert server.app.rev == revision

    page.goto('https://inspector.invalid/')
    ready()
    assert page.input_value('#workers') == '4'
    page.select_option('#workers', '8')
    page.wait_for_function("data.workers===8 && !$('workers').disabled")
    assert server.app.images.workers == 8 and server.app.preparation.status()['paused']
    assert server.app.rev == 0
    page.reload()
    ready()
    assert page.input_value('#workers') == '8'
    page.keyboard.press('p')
    page.click('#plots')
    page.select_option('#plotX', 'Nearest neighbor (Å)')
    page.wait_for_function('plots.frame && plots.x.max === 92')
    check_center(start)
    initial = crop_pixels()
    first = click_crop(start, 1.5, .14, -.10)
    shifted = crop_pixels()
    assert shifted != initial
    page.click('#undo')
    check_center(start)
    assert crop_pixels() == initial
    page.click('#redo')
    check_center(first)
    assert crop_pixels() == shifted

    # A neighbor on the same field remains selectable without editing its center.
    page.mouse.click(*field_position(original[3])[0])
    selected(3)
    page.mouse.click(*field_position(first)[0])
    check_center(first)
    page.click('#display')
    page.locator('#scale').fill('2')
    assert page.locator('#width').inner_text() == '144 Å'
    page.click('#display')
    second = click_crop(first, 2, -.12, .15)
    page.click('[data-kind=raw]')
    ready()
    check_center(second, 'raw')
    third = drag_pick(second, [17, -12])
    page.click('#zoomin')
    assert page.evaluate('zoom > 1')
    revision = server.app.rev
    drag(field_position(third)[0], [20, 24], cancel=True)
    check_center(third, 'raw')
    assert server.app.rev == revision
    fourth = drag_pick(third, [-21, 18])
    box = page.locator('#field').bounding_box()
    pan(np.array([box['x'] + 35, box['y'] + 50]))
    page.click('#markers')
    pan(field_position(fourth)[0])
    page.click('#markers')
    page.click('#undo')
    check_center(third, 'raw')
    page.click('#redo')
    check_center(fourth, 'raw')

    # Reopen the saved review from disk as well as reloading the client.
    server.app = pc.App(src, directory)
    page.reload()
    ready()
    check_center(fourth)
    # Compare the client's completed NCC result to fresh crops of the saved positions.
    page.click('#rank')
    page.wait_for_function('!busy && meta.Similarity?.length === n')
    crops = server.app.images.crops(range(len(original)), 'denoised', centers={0: fourth})
    expected = pc.ncc.rank(pc.ncc.describe(crops)[0], [0], [])
    np.testing.assert_allclose(page.evaluate('meta.Similarity'), expected, atol=1e-6)
    page.click('#tiles [data-row="0"]')
    page.click('#resetcenter')
    check_center(start)
    assert 'Centers changed' in page.locator('#ranknote').inner_text()
    assert crop_pixels() == initial
    page.click('#undo')
    check_center(fourth)
    assert 'Centers changed' not in page.locator('#ranknote').inner_text()
    assert page.evaluate('scoredCenters === centerKey')


def main():
    pc.imports()
    src = dict(fake_source(), publish=None)
    # Separate the two picks on field 1 for unambiguous hit testing.
    src['xy'][[0, 3]] = [[84., 85.], [130., 85.]]
    server = AppTests()

    with TemporaryDirectory() as directory, sync_playwright() as playwright:
        server.app = pc.App(src, directory)
        browser = playwright.chromium.launch(channel='chrome', args=['--disable-background-networking'])
        context = browser.new_context(offline=True, service_workers='block',
                                      viewport={'width': 1440, 'height': 980}, device_scale_factor=2)
        context.route('**/*', server.browser_request)
        page = context.new_page()
        page.set_default_timeout(5000)
        server.app.start_preparation(paused=True)
        preparation = server.app.preparation
        try:
            check_recenter(page, server, directory)
        finally:
            preparation.close()
            browser.close()
    print('Crop clicks, pick drags, Escape, zoom, pan, reset, undo/redo, saved centers and NCC passed.')


if __name__ == '__main__':
    main()
