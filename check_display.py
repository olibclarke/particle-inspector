"""Exercise actual review images through the in-memory server and offline Chrome."""
from base64 import b64decode
from io import BytesIO
import sys
from unittest.mock import patch
from urllib.parse import urlsplit

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

from test_app import AppTests
from check_thumbs import Gallery


def track_resources(page):
    page.add_init_script("""const original=HTMLCanvasElement.prototype.getContext;
        HTMLCanvasElement.prototype.getContext=function(type,...args){
            const ctx=original.call(this,type,...args);
            if(type==='webgl2')window.previewGL=ctx;
            return ctx;
        };
        window.allocations={};
        const proto=WebGL2RenderingContext.prototype;
        for(const kind of ['Texture','Framebuffer']){
            const live=allocations[kind]=new Set();
            const create=proto['create'+kind],remove=proto['delete'+kind];
            proto['create'+kind]=function(){
                const result=create.call(this);live.add(result);return result;
            };
            proto['delete'+kind]=function(buffer){
                live.delete(buffer);remove.call(this,buffer);
            };
        }
    """)


def check_released(page):
    assert page.evaluate("""!allocations.Texture.size && !allocations.Framebuffer.size &&
        previewGL.drawingBufferWidth===1 && previewGL.drawingBufferHeight===1""")


def pixels(page, target):
    url = page.evaluate("""target=>{
        const image=target==='preview'?displayPreview.fieldImage():
                    target==='field'?fieldState.img:document.querySelector(target);
        const canvas=document.createElement('canvas');
        canvas.width=image.naturalWidth||image.width;
        canvas.height=image.naturalHeight||image.height;
        canvas.getContext('2d').drawImage(image,0,0);
        return canvas.toDataURL();
    }""", target)
    return np.array(Image.open(BytesIO(b64decode(url.split(',', 1)[1]))).convert('L'))


def drag(page, control, value, start=True):
    return page.evaluate("""async ([control,value,start])=>{
        const el=$(control);
        if(start)el.dispatchEvent(new PointerEvent('pointerdown'));
        el.value=value;el.dispatchEvent(new Event('input'));
        await new Promise(requestAnimationFrame);
        return $('displayStatus').dataset.state;
    }""", [control, value, start])


def release(page, control):
    page.dispatch_event('#'+control, 'pointerup')
    page.dispatch_event('#'+control, 'change')


def settled(page):
    page.wait_for_function("""ready && fieldState?.img && !tilesLoading() && !thumbnails.pending &&
        document.querySelector('#magnify img')?.naturalWidth &&
        $('displayStatus').dataset.state==='idle' && !document.querySelector('.tonePreview')""")


def verify(page, app, kind, lp, contrast):
    settled(page)
    assert page.evaluate('displayPreview.settings') == dict(lp=lp, contrast=contrast)
    assert page.evaluate('fieldState.kind') == kind
    for element, render in [('field', app.images.field), ('#magnify img', app.images.tile),
                            ('.tile[data-row="0"] img', app.images.tile)]:
        expected = render(1 if element == 'field' else 0, kind, lp, contrast)
        np.testing.assert_array_equal(pixels(page, element), np.array(Image.open(BytesIO(expected))))


def benchmark(page):
    """Time full, unthrottled draws including atlas-to-crop copies."""
    result = page.evaluate("""async ()=>{
        const atlas=createToneAtlas(()=>{throw Error('Lost benchmark context')});
        const gl=previewGL, ext=gl.getExtension('WEBGL_debug_renderer_info');
        const renderer=ext?gl.getParameter(ext.UNMASKED_RENDERER_WEBGL):'WebGL2';
        const targets=[];
        const add=(img,widthA)=>{
            const base={img,lp:0,contrast:1};
            targets.push({base,current:base,widthA,surface:document.createElement('canvas')});
        };
        const canvas=document.createElement('canvas');
        canvas.width=1800;canvas.height=1200;
        canvas.getContext('2d').drawImage(fieldState.img,0,0,1800,1200);
        const field=new Image();
        field.src=canvas.toDataURL();await field.decode();add(field,5400);
        for(let i=0;i<35;i++)add(document.querySelector('#magnify img'),750);
        const stats={renderer};
        for(const name of ['contrast','lowpass']){
            const elapsed=[],duration=[];
            let start=performance.now();
            for(let i=0;i<=24;i++){
                await new Promise(requestAnimationFrame);
                const before=performance.now();
                atlas(targets,{lp:name==='contrast'?0:15+i,contrast:1+i*.05});
                if(i){duration.push(performance.now()-before);elapsed.push(before-start)}
                start=before;
            }
            stats[name]=[duration,elapsed].map(a=>a.sort((x,y)=>x-y)[12].toFixed(2));
        }
        atlas.release();return stats;
    }""")
    print('1800×1200 field and 35 tiles, median submission and frame interval in ms', result)


def check(context, server, fallback=False):
    page = context.new_page()
    errors, requests, held = [], [], []
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.on('console', lambda msg: print(msg.text) if msg.type == 'error' else None)
    page.set_default_timeout(8000)
    hold = False

    def route(request):
        path = urlsplit(request.request.url).path
        if path in ('/tiles', '/tile', '/field'):
            requests.append(path)
            if hold:
                held.append(request)
                return
        server.browser_request(request)

    page.route('**/*', route)
    if fallback:
        page.add_init_script("""const original=HTMLCanvasElement.prototype.getContext;
            HTMLCanvasElement.prototype.getContext=function(type,...args){
                return type==='webgl2'?null:original.call(this,type,...args);
            };""")
    else:
        track_resources(page)
    page.goto('https://inspector.invalid/')
    settled(page)
    page.click('#display')
    verify(page, server.app, 'denoised', 0, 1)
    before = len(requests)
    state = drag(page, 'contrast', 1.9)
    assert state == ('fallback' if fallback else 'preview'), state
    if not fallback:
        # Invert the actual server quantization, with one gray level allowed
        # for shader precision. A flipped or neighboring atlas cell must fail.
        for exact, preview in [('field', 'preview'), ('#magnify img', '#magnify canvas'),
                               ('.tile[data-row="1"] img', '.tile[data-row="1"] canvas')]:
            base = pixels(page, exact).astype(float)
            slope = 248 / np.pi
            expected = 127.5 + slope * np.arctan(1.9 * np.tan((base-127.5)/slope))
            np.testing.assert_allclose(pixels(page, preview), expected, atol=1)
    else:
        assert page.locator('.tonePreview').count() == 0
    assert len(requests) == before
    release(page, 'contrast')
    verify(page, server.app, 'denoised', 0, 1.9)
    before = len(requests)
    assert drag(page, 'lowpass', 21) == state
    if not fallback:
        old = pixels(page, 'preview')
        assert old.std() < pixels(page, 'field').std()
        assert drag(page, 'lowpass', 38, False) == state
        assert pixels(page, 'preview').std() < old.std()
        assert drag(page, 'lowpass', 21, False) == state
        np.testing.assert_array_equal(old, pixels(page, 'preview'))
    assert len(requests) == before
    assert page.input_value('#lp') == '21'
    release(page, 'lowpass')
    verify(page, server.app, 'denoised', 21, 1.9)
    assert requests[before:].count('/field') == requests[before:].count('/tiles') == 1
    if not fallback:
        # Keep the exact response in flight. Changing sources must immediately
        # remove old previews and discard late arrivals without rescaling marks.
        page.click('#zoomin')
        offset = page.evaluate('[...offset]')
        assert drag(page, 'lowpass', 10) == 'preview'
        preview = pixels(page, 'preview')
        hold = True
        release(page, 'lowpass')
        page.wait_for_function("$('displayStatus').dataset.state==='pending'")
        page.wait_for_timeout(100)
        assert len(held) == 2
        check_released(page)
        np.testing.assert_array_equal(pixels(page, 'preview'), preview)
        hold = False
        page.click('[data-kind=raw]')
        for item in held:
            server.browser_request(item)
        verify(page, server.app, 'raw', 0, 1)
        assert page.evaluate('offset') == offset
        page.click('[data-kind=denoised]')
        verify(page, server.app, 'denoised', 10, 1.9)
        assert page.input_value('#lowpass') == '10'
        assert drag(page, 'contrast', 1.6) == 'preview'
        page.click('#resetview')
        verify(page, server.app, 'denoised', 0, 1)
        check_released(page)
        # A real pointer drag must hold requests even if the user pauses on
        # the slider. Release outside its bounds to exercise pointer capture.
        box = page.locator('#contrast').bounding_box()
        y = box['y']+box['height']/2
        before = len(requests)
        page.mouse.move(box['x']+box['width']*.3, y)
        page.mouse.down()
        page.mouse.move(box['x']+box['width']+10, y, steps=8)
        page.wait_for_timeout(250)
        assert page.evaluate("$('displayStatus').dataset.state") == 'preview'
        assert len(requests) == before
        page.mouse.up()
        verify(page, server.app, 'denoised', 0, 2.5)
        assert drag(page, 'contrast', 1.8) == 'preview'
        page.evaluate("previewGL.getExtension('WEBGL_lose_context').loseContext()")
        page.wait_for_function("$('displayStatus').dataset.state==='fallback'")
        release(page, 'contrast')
        verify(page, server.app, 'denoised', 0, 1.8)
        if '--benchmark' in sys.argv:
            benchmark(page)
    assert not errors, errors
    page.close()


def large_gallery(context):
    """Stress virtualized rows, oversized single fields and multi-pass rendering."""
    page = context.new_page()
    page.set_default_timeout(15000)
    page.set_viewport_size(dict(width=2560, height=1440))
    track_resources(page)
    gallery = Gallery()

    def png(value, size):
        buffer = BytesIO()
        Image.new('L', size, value).save(buffer, 'PNG', compress_level=1)
        return buffer.getvalue()

    def route(handler):
        url = urlsplit(handler.request.url)
        if url.path == '/field' and 'kind=denoised' in url.query:
            handler.fulfill(content_type='image/png', body=png(123, (2500, 80)))
        else:
            gallery.handle(handler)

    def tile(row, raw):
        return png(60+row%125, (176, 176))

    page.route('**/*', route)
    with patch('check_thumbs.png', tile):
        page.goto('https://inspector.invalid/')
        settled(page)
        page.click('#display')
        page.press('#size', 'Home')
        settled(page)
        assert page.evaluate('tiles.size>190 && fieldState.img.naturalWidth===2500')
        assert drag(page, 'contrast', 1.6) == 'preview'
        assert page.evaluate('!displayPreview.fieldImage()')
        for fraction in (.75, .25, .95):
            page.evaluate("""fraction=>{
                window.oldSurfaces=[...document.querySelectorAll('.photo canvas')];
                scroll.scrollTop=scroll.scrollHeight*fraction;paint();
            }""", fraction)
            page.wait_for_function("""!tilesLoading() && !thumbnails.pending &&
                document.querySelectorAll('.photo canvas').length===tiles.size""")
            assert page.evaluate("""oldSurfaces.length>190 &&
                oldSurfaces.every(c=>!c.isConnected&&!c.width&&!c.height) &&
                allocations.Texture.size===2 && allocations.Framebuffer.size===1 &&
                previewGL.drawingBufferWidth<=2048 && previewGL.drawingBufferHeight<=3072""")
            # Check the first and last atlas batch against independent pixels.
            for pos in ['first', 'last']:
                row = page.evaluate("p=>[...tiles.values()].at(p==='first'?0:-1).dataset.row", pos)
                v = 60+int(row)%125
                expected = 127.5+(248/np.pi)*np.arctan(1.6*np.tan((v-127.5)*np.pi/248))
                np.testing.assert_allclose(pixels(page, f'.tile[data-row="{row}"] canvas'), expected, atol=1)
        # A source switch cancels the pending gesture and restores the field preview.
        page.click('[data-kind=raw]')
        settled(page)
        check_released(page)
        assert drag(page, 'contrast', .7) == 'preview'
        assert page.evaluate('displayPreview.fieldImage()?.width===176')
        release(page, 'contrast')
        settled(page)
        check_released(page)
    page.close()


def main():
    AppTests.setUpClass()
    server = AppTests()
    server.setUp()
    try:
        server.app.start_preparation(paused=True)
        with sync_playwright() as driver:
            browser = driver.chromium.launch(channel='chrome', args=['--disable-background-networking'])
            context = browser.new_context(offline=True, service_workers='block', viewport=dict(width=1440, height=960))
            for fallback in (False, True):
                check(context, server, fallback)
            large_gallery(context)
            browser.close()
    finally:
        server.app.preparation.close()
        server.doCleanups()
    print('Display previews, exact server pixels, request counts, source isolation, reset and fallback passed.')


if __name__ == '__main__':
    main()
