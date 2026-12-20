"""Exercise alignment views and comparison picks in an isolated Chrome tab.

Run with python -B check_overlays.py. Synthetic jobs
use the real HTTP handler in memory and a temporary review. No account needed.
"""
from base64 import b64decode
from io import BytesIO
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

import particle_inspector as pc
from test_app import AppTests, fake_source


def fixture():
    src = fake_source()
    src['publish'] = None
    # Two primary picks on field 1. The comparison adds one pick on that
    # field and another on field 0, with an unmatched row in its source job.
    xy = src['xy']
    xy[[0, 3]] = [[69., 104.], [128., 110.]]
    src['metrics']['Edge distance (Å)'] = np.full(len(xy), np.nan)
    src['alignment'] = 'stored'
    src['positions'] = {'stored': xy, '3D': xy + [10., -4.], '2D': xy + [1., 2.]}
    src['overlay'] = Mock(side_effect=lambda job: dict(
        name=job, total=3, fields=[0, 1],
        positions={'stored': [[127., 40.], [35., 37.]], '3D': [[142., 56.], [84., 45.]]}))
    return src


def gray(png):
    with Image.open(BytesIO(png)) as image:
        return np.asarray(image.convert('L'))


def check_crops(page, reference, xy):
    # Compare rendered pixels, including the teaching thumbnail, to fresh
    # crops at known centers. The rank ordering can vary across view changes.
    for row, selector in [(0, '#magnify img'), (0, '#pos img'),
                          (0, '#tiles [data-row="0"] img'), (3, '#tiles [data-row="3"] img')]:
        png = page.locator(selector).evaluate("""async img => {
            await img.decode();
            const c = document.createElement('canvas');
            c.width = img.naturalWidth; c.height = img.naturalHeight;
            c.getContext('2d').drawImage(img, 0, 0);
            return c.toDataURL().split(',')[1];
        }""")
        expected = reference.tile(row, 'denoised', center=xy[row])
        np.testing.assert_array_equal(gray(b64decode(png)), gray(expected))


def marker(page, center, visible=True):
    # A monochrome field makes colored annotations directly measurable.
    # Sample a neighborhood in micrograph coordinates to allow window resizing.
    result = page.evaluate("""([x,y]) => {
        const t=transform(), scale=canvas.width/canvas.clientWidth;
        const ox=scale*(t.x+(x+.5)*t.factor), oy=scale*(t.y+(y+.5)*t.factor);
        const d=Math.ceil(24*t.factor*scale), w=2*d+1;
        const a=ctx.getImageData(Math.round(ox)-d,Math.round(oy)-d,w,w).data;
        let left=w, top=w, right=-1, bottom=-1;
        for(let i=0;i<a.length;i+=4){
            const r=a[i],g=a[i+1],b=a[i+2];
            if(Math.max(r,g,b)-Math.min(r,g,b)<45)continue;
            const col=(i/4)%w,row=Math.floor(i/4/w);
            left=Math.min(left,col); right=Math.max(right,col);
            top=Math.min(top,row); bottom=Math.max(bottom,row);
        }
        return right<0?null:[(left+right)/2-d,(top+bottom)/2-d];
    }""", list(center))
    if visible:
        assert result is not None, center
        np.testing.assert_allclose(result, [0, 0], atol=3)
    else:
        assert result is None, (center, result)


def check_comparison(page, src):
    page.click('#overlays')
    page.locator('#overlayPanel').wait_for()
    page.fill('#overlayJob', 'J15:particles')
    page.click('#overlayAdd')
    layer = page.locator('#overlayList .overlayRow:not(.primary)')
    layer.wait_for()
    assert 'J15' in layer.locator('.overlayName').inner_text()
    assert '2 of 3 on review fields' in layer.locator('.overlayCount').inner_text()
    assert src['overlay'].call_count == 1
    layer.locator('.overlayMode').select_option('stored')
    marker(page, [35, 37])
    page.uncheck('#primaryVisible')
    marker(page, [69, 104], visible=False)
    marker(page, [35, 37])
    layer.locator('.overlayMode').select_option('3D')
    marker(page, [84, 45])
    layer.locator('.overlayVisible').uncheck()
    marker(page, [84, 45], visible=False)
    page.check('#primaryVisible')
    marker(page, [69, 104])
    layer.locator('.overlayVisible').check()
    page.click('#tiles [data-row="1"]')
    page.wait_for_function('fieldState.f === 0 && fieldState.img')
    marker(page, [142, 56])
    page.click('#tiles [data-row="0"]')
    page.wait_for_function('fieldState.f === 1 && fieldState.img')
    marker(page, [84, 45])
    # Display stored and shifted picks simultaneously without a second load.
    page.fill('#overlayJob', 'J15:particles')
    page.press('#overlayJob', 'Enter')
    layer.nth(1).wait_for()
    assert src['overlay'].call_count == 1
    marker(page, [35, 37])
    marker(page, [84, 45])
    layer.nth(1).locator('.overlayRemove').click()
    page.keyboard.press('h')
    marker(page, [69, 104], visible=False)
    marker(page, [84, 45], visible=False)
    assert page.locator('#overlayShow').is_visible()
    page.press('#overlayShow', 'Enter')
    assert page.locator('#overlayShow').is_hidden()
    marker(page, [84, 45])
    layer.locator('.overlayRemove').click()
    marker(page, [84, 45], visible=False)
    assert not layer.count()
    assert page.evaluate('n === 6 && rows.length === n && !change && !revision && !labels.some(Boolean)')


def check(page, server):
    src = server.app.src
    modes = {k: v.copy() for k, v in src['positions'].items()}
    reference = pc.Images(dict(src, xy=modes['stored']))
    errors = []
    page.on('pageerror', lambda exc: errors.append(str(exc)))
    page.goto('https://inspector.invalid/')
    page.wait_for_function('fieldState?.img && tiles.size === n')
    assert page.locator('#positions').input_value() == 'stored'
    check_comparison(page, src)
    page.evaluate("getMetric('Edge distance (Å)')")
    page.click('#positive')
    page.evaluate('writing')
    assert server.app.doc['positive'] == [0]

    def check_view(mode, moved=None):
        xy = modes[mode].copy()
        if moved is not None:
            xy[0] = moved
        np.testing.assert_allclose(page.evaluate('data.xy'), modes[mode])
        np.testing.assert_allclose(page.evaluate('data.xy.map((_,i) => position(i))'), xy)
        expected = np.linalg.norm(xy[0]-xy[3])*2
        np.testing.assert_allclose(page.evaluate("[0,3].map(i=>meta['Nearest neighbor (Å)'][i])"),
                                   expected, atol=.001)
        edge = np.minimum(xy+.5, [192, 172]-(xy+.5)).min(axis=1)*2
        np.testing.assert_allclose(page.evaluate("meta['Edge distance (Å)']"), edge, atol=.001)
        marker(page, xy[0])
        check_crops(page, reference, xy)
        page.click('#rank')
        page.wait_for_function('!busy && meta.Similarity?.length === n')
        crops = reference.crops(range(len(xy)), 'denoised', centers=dict(enumerate(xy)))
        scores = pc.ncc.rank(pc.ncc.describe(crops)[0], [0], [])
        np.testing.assert_allclose(page.evaluate('meta.Similarity'), scores, atol=1e-6)

    def switch(mode):
        rev = server.app.rev
        page.select_option('#positions', mode)
        page.wait_for_function("""xy => !busy && !meta.Similarity &&
            data.xy[0][0] === xy[0] && data.xy[0][1] === xy[1]""", arg=modes[mode][0].tolist())
        page.evaluate('writing')
        assert server.app.rev == rev
        page.click('#tiles [data-row="0"]')

    check_view('stored')
    switch('3D')
    check_view('3D')
    page.click('#tiles [data-row="0"]')
    page.click('#magnify img', position={'x': 28, 'y': 38})
    page.evaluate('writing')
    moved = server.app.doc['centers']['0']
    switch('2D')
    check_view('2D', moved)
    switch('stored')
    check_view('stored', moved)
    page.click('#undo')
    page.evaluate('writing')
    assert not server.app.doc.get('centers')
    check_view('stored')
    assert not errors, errors


def main():
    pc.imports()
    server = AppTests()

    with TemporaryDirectory() as directory, sync_playwright() as playwright:
        server.app = pc.App(fixture(), directory)
        browser = playwright.chromium.launch(channel='chrome', args=['--disable-background-networking'])
        context = browser.new_context(offline=True, service_workers='block',
                                      viewport={'width': 1440, 'height': 980}, device_scale_factor=2)
        context.route('**/*', server.browser_request)
        page = context.new_page()
        page.set_default_timeout(8000)
        check(page, server)
        browser.close()
    print('Comparison overlays, alignment views, manual overrides, crops, geometry and NCC passed.')


if __name__ == '__main__':
    main()
