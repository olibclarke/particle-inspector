"""Exercise the live gallery's thumbnail queue in isolated Chrome.

Run with python -B check_thumbs.py. All crops are generated in memory. The
pixel color encodes the physical row and display source, independent of rank.
"""
from io import BytesIO
from struct import pack
from urllib.parse import urlsplit

from PIL import Image
from playwright.sync_api import sync_playwright

from particle_inspector import html


N = 100_028


def png(row, raw):
    output = BytesIO()
    Image.new('RGB', (8, 8), (row & 255, (row >> 8) & 255, (row >> 16) + raw*64)).save(output, 'PNG')
    return output.getvalue()


class Gallery:
    def __init__(self):
        self.page = html(dict(
            name='Thumbnail check', identity='test', livePreview=True, offline=False,
            tileBatch=16, token='test', revision=0, diameter=72, low=[15, 200],
            sources=['raw', 'denoised'], keys=[], radial=[], uids=list(map(str, range(N))),
            images=[dict(uid=str(i), name=f'Field {i}', shape=[256, 256], psize_A=2)
                    for i in range((N+35)//36)],
            fields=[i//36 for i in range(N)],
            xy=[[28 + i%6*40, 28 + i//6%6*40] for i in range(N)]))
        self.calls = []
        self.crop_settings = set()
        self.hold = False
        self.held = []
        self.fail = None

    def handle(self, route):
        url = urlsplit(route.request.url)
        assert url.hostname == 'inspector.invalid'
        if url.path == '/':
            route.fulfill(content_type='text/html; charset=utf-8', body=self.page)
        elif url.path == '/field':
            route.fulfill(content_type='image/png', body=png(0, False))
        elif url.path == '/tiles':
            body = route.request.post_data_json
            assert body['token'] == 'test' and 1 <= len(body['items']) <= 16
            assert all(isinstance(body[k], (float, int)) for k in ('contrast', 'lp', 'scale'))
            rows = [item[0] for item in body['items']]
            assert len(set(rows)) == len(rows)
            self.calls.append((body['kind'], rows))
            if 0 in rows:
                self.crop_settings.add((body['kind'], body['contrast'], body['lp'], body['scale']))
            data = bytearray()
            for row in rows:
                image = png(row, body['kind'] == 'raw') if row != self.fail else b''
                data.extend(pack('<I', len(image)))
                data.extend(image)
            if self.hold:
                self.held.append((route, bytes(data)))
            else:
                route.fulfill(content_type='application/octet-stream', body=bytes(data))
        else:
            raise AssertionError(route.request.url)


def check(page, gallery):
    errors = []
    page.on('pageerror', lambda exc: errors.append(str(exc)))
    page.set_default_timeout(8000)

    def ready():
        page.wait_for_function('tiles.size && !tilesLoading() && !thumbnails.pending')

    def verify(raw=False, failed=None):
        ready()
        assert page.evaluate("""([raw,failed])=>{
            const ctx=document.createElement('canvas').getContext('2d');
            return [...tiles.values()].every(t=>{
                const i=+t.dataset.row,img=t.querySelector('img');
                if(i===failed)return !img&&t.innerText.includes('Unavailable');
                if(!img?.naturalWidth)return false;
                ctx.drawImage(img,0,0);
                const [r,g,b]=ctx.getImageData(0,0,1,1).data;
                return r+256*g+65536*(b-64*raw)===i;
            });
        }""", [raw, failed])

    page.goto('https://inspector.invalid/')
    page.wait_for_function('tiles.size && thumbnails.cache.size>=tiles.size+2*columns')
    verify()
    count = len(gallery.calls)
    requested = [i for kind, rows in gallery.calls for i in rows]
    assert len(requested) == len(set(requested)) and count < len(requested)//3
    # The first call includes the selected crop needed by both views.
    assert 0 in gallery.calls[0][1]
    print(f'{N:,} particles, {len(requested)} initial and prefetched thumbnails in {count} batches.')

    # Scrolling one row must reuse the warmed thumbnails immediately.
    assert page.evaluate("""()=>{
        scroll.scrollTop=pitch;
        paint();
        return [...tiles.values()].every(t=>!!t.querySelector('img'));
    }""")
    verify()
    page.evaluate('scroll.scrollTop=0;paint()')
    verify()
    assert not any(i < len(requested) for _, batch in gallery.calls[count:] for i in batch)

    # Hold both slots, jump far ahead repeatedly, and switch back to
    # denoised before releasing the delayed raw responses in reverse order.
    gallery.hold = True
    page.click('[data-kind=raw]')
    page.wait_for_function("!$('tileLoad').hidden && tilesLoading()")
    for _ in range(40):
        if len(gallery.held) == 2:
            break
        page.wait_for_timeout(25)
    assert len(gallery.held) == 2
    page.evaluate("for(let step=1;step<=20;step++){scroll.scrollTop=step*13000;paint()}")
    page.click('[data-kind=denoised]')
    page.wait_for_timeout(150)
    assert len(gallery.held) == 2 and page.evaluate('thumbnails.pending < 3*tiles.size+32')
    gallery.hold = False
    for route, data in reversed(gallery.held):
        route.fulfill(content_type='application/octet-stream', body=data)
    verify()
    assert sum(kind=='raw' for kind, _ in gallery.calls) == 2

    # An individual failed image must not shift subsequent rows or be cached.
    gallery.fail = page.evaluate('Math.min(...tiles.keys())+2')
    page.click('[data-kind=raw]')
    verify(True, gallery.fail)
    gallery.fail = None
    page.click('[data-kind=denoised]')
    verify()
    page.click('[data-kind=raw]')
    verify(True)
    assert page.evaluate("""()=>{
        const lru=createImageCache(10,3);
        lru.put('a',1,4);lru.put('b',2,5);lru.get('a');lru.put('c',3,5);
        if(lru.bytes!==9||lru.get('b')!==undefined)return false;
        lru.put('x',4,11);lru.put('y',5,0);lru.put('z',6,0);
        if(lru.get('x')!==undefined||lru.size!==3||lru.bytes!==5)return false;
        for(const bytes of [[1,0,0,0],[0,0,0,0,1],[0,0]]){
            try{decodeThumbnails(new Uint8Array(bytes).buffer,1);return false}catch{}
        }
        return cache.bytes>0&&thumbnails.cache.bytes>0;
    }""")

    # Compare the actual displayed URLs and batch requests, including when
    # cycling back to a previously cached image.
    def display(kind, contrast, lp, size=228, scale=1.6):
        verify(kind == 'raw')
        page.wait_for_function("fieldState?.img && document.querySelector('#magnify img')?.naturalWidth")
        controls, field, tile, enlarged = page.evaluate("""() => {
            function settings(url) {
                const q=new URL(url).searchParams;
                return [q.get('kind'), +q.get('contrast'), +q.get('lp'), +q.get('scale')];
            }
            return [
                [+$('contrast').value, +$('lp').value, +$('size').value, +$('scale').value, $('width').textContent],
                settings(fieldState.img.src),
                settings(document.querySelector('#tiles [data-row="0"] img').dataset.tileUrl),
                settings(document.querySelector('#magnify img').dataset.tileUrl)
            ];
        }""")
        assert controls == [contrast, lp, size, scale, f'{round(72*scale)} Å'], controls
        assert page.inner_text('#displayKind') == ('Original' if kind == 'raw' else 'Denoised')
        assert page.inner_text('#contrastValue') == f'{contrast:.1f}×'
        assert page.get_attribute(f'[data-kind="{kind}"]', 'aria-pressed') == 'true'
        assert field[:3] == [kind, contrast, lp], field
        assert tile == enlarged == [kind, contrast, lp, scale], (tile, enlarged)
        assert tuple(tile) in gallery.crop_settings

    page.click('#display')
    page.press('#size', 'End')
    page.press('#scale', 'ArrowRight')
    page.press('#contrast', 'ArrowRight')
    page.select_option('#lp', '30')
    display('raw', 1.1, 30)
    page.click('[data-kind=denoised]')
    display('denoised', 1, 0)
    page.press('#contrast', 'ArrowLeft')
    page.select_option('#lp', '15')
    display('denoised', .9, 15)
    page.focus('#scroll')
    page.keyboard.down('Space')
    display('raw', 1.1, 30)
    page.keyboard.up('Space')
    display('denoised', .9, 15)
    page.click('[data-kind=raw]')
    display('raw', 1.1, 30)
    page.click('#resetview')
    display('raw', 1, 0, 128, 1.5)
    page.click('[data-kind=denoised]')
    display('denoised', .9, 15, 128, 1.5)
    assert not errors, errors


def main():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel='chrome', args=['--disable-background-networking'])
        context = browser.new_context(offline=True, service_workers='block',
                                      viewport=dict(width=1440, height=960))
        gallery = Gallery()
        context.route('**/*', gallery.handle)
        check(context.new_page(), gallery)
        browser.close()
    print('Thumbnail batching, prefetch, stale responses, recovery, cache limits and display settings passed.')


if __name__ == '__main__':
    main()
