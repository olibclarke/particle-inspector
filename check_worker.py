"""Offline Chrome checks for large worker queries, exact selection and fallback."""
from urllib.parse import urlsplit

import numpy as np
from playwright.sync_api import sync_playwright

from particle_inspector import html
import inspector_wire as wire


N = 262_159


class Review:
    def __init__(self):
        self.page = html(dict(
            name='Worker check', identity='worker', livePreview=True, offline=False,
            token='test', revision=0, diameter=72, low=[15, 200], sources=['raw'],
            keys=['Value', 'Ascending'], radial=['Signal'], precompute=True,
            deferred=True, binary=True, count=N,
            images=[dict(uid=str(i), name=f'Field {i}', shape=[256, 256], psize_A=2)
                    for i in range((N+63)//64)]))
        i = np.arange(N)
        values = ((i*7919) % 1009).astype(float)
        values[::1009] = np.nan
        self.boot = wire.encode(dict(
            revision=0, doc=None, fields=i//64, uids=wire.ids([str(j) for j in i]),
            xy=wire.positions(np.full((N, 2), 128.)),
            metrics={'Value': values, 'Ascending': i}))
        self.calls = []
        self.held = None

    def handle(self, route):
        url = urlsplit(route.request.url)
        assert url.hostname == 'inspector.invalid'
        if url.path == '/':
            route.fulfill(content_type='text/html; charset=utf-8', body=self.page)
        elif url.path == '/bootstrap':
            route.fulfill(content_type=wire.MIME, body=self.boot)
        elif url.path in ('/field', '/tile'):
            route.fulfill(content_type='image/svg+xml', body=(
                '<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32"/>'))
        elif url.path == '/preparation':
            status = dict(kind='raw', diameter=72, done=N, total=N, state='ready')
            route.fulfill(json=dict(status, statistics=status))
        elif url.path == '/measurements':
            req = route.request.post_data_json
            start, limit = req['start'], req['limit']
            self.calls.append((start, limit))
            # Deliver measurements in reverse source order, with one measured null.
            rows = N-1-np.arange(start, min(start+limit, N))
            values = (rows % 10).astype(np.float32)
            values[rows == N-1] = np.nan
            payload = wire.encode(dict(start=start, done=N, rows=rows, metrics={'Signal': values}))
            if start == 16384:
                self.held = lambda: route.fulfill(content_type=wire.MIME, body=payload)
            else:
                route.fulfill(content_type=wire.MIME, body=payload)
        else:
            raise AssertionError(route.request.url)


def check(browser, blocked):
    review = Review()
    with browser.new_context(offline=True, service_workers='block') as context:
        context.route('**/*', review.handle)
        page = context.new_page()
        errors = []
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.set_default_timeout(30_000 if N>1_000_000 else 10_000)
        if blocked:
            page.add_init_script("window.Worker=class{constructor(){throw Error('Workers blocked')}}")
        else:
            page.add_init_script("""window.received=0;
                window.Worker = class extends Worker {
                    constructor(url){
                        super(url);
                        this.addEventListener('message',e=>{
                            if(!(e.data?.rank instanceof Int32Array))return;
                            received++;
                            if(window.hold){
                                e.stopImmediatePropagation();
                                window.release=()=>{window.hold=false;this.onmessage(e)};
                            }
                        });
                    }
                }""")
        page.goto('https://inspector.invalid/')
        page.wait_for_function('ready && !rebuilding && rows.length===n')
        if not blocked:
            assert page.evaluate('received === 1')
            # An older sort finishing after a second request must never repaint
            # or reset a selection while the latest query is pending.
            page.evaluate('window.hold=true')
            page.select_option('#sort', 'Value')
            page.wait_for_function("typeof window.release==='function'")
            page.click('#direction')
            page.evaluate('release()')
            page.wait_for_function('!rebuilding')
            assert page.evaluate('rows[0] % 1009 !== 0 && meta.Value[rows[0]]===1 && received===3')
            # Deliver a finished sort while the pointer is down on a tile.
            # It can move to a different rank only after that click lands.
            page.evaluate('window.hold=true;window.release=null')
            page.click('#direction')
            page.wait_for_function("typeof window.release==='function'")
            target = page.evaluate('rows[3]')
            page.locator(f'#tiles [data-row="{target}"]').hover()
            page.mouse.down()
            page.evaluate('release()')
            assert page.evaluate('i=>rebuilding && rows[3]===i', target)
            page.mouse.up()
            page.wait_for_function('!rebuilding')
            assert page.evaluate('i=>focus===i && chosen.has(i) && rankAt[i]>n/2', target)
            # A newer click on an about-to-be-filtered row must never be
            # silently reassigned to the first remaining particle.
            page.evaluate("""()=>{
                window.hold=true;window.release=null;
                filter={key:'Value',low:100};
                rebuild();
            }""")
            page.wait_for_function("typeof window.release==='function'")
            page.locator(f'#tiles [data-row="{target}"]').click()
            page.evaluate('release()')
            page.wait_for_function('!rebuilding')
            assert page.evaluate('chosen.size===0 && rankAt[focus]===0')
            page.evaluate('clearFilter();rebuild()')
        else:
            page.select_option('#sort', 'Value')
        page.wait_for_function('!rebuilding')
        assert page.evaluate("""rows.every((i,j)=>{
            const a=meta.Value[rows[j-1]],b=meta.Value[i];
            return rankAt[i]===j && (!j || (a??-1)>(b??-1) || (a===b && rows[j-1]<i));
        })""")
        page.click('#plots')
        page.wait_for_function("!rebuilding && plots.x")
        page.select_option('#plotX', 'Signal')
        page.wait_for_function("!rebuilding && $('plotStats').innerText.includes('16,383 plotted')")
        for _ in range(100):
            if review.held:
                break
            page.wait_for_timeout(25)
        assert review.held
        # Sparse pending rows and a measured null belong at the end for
        # both directions, including when Infinity encodes an unfilled slot.
        page.select_option('#sort', 'Signal')
        for direction in (-1, 1):
            if direction == 1:
                page.click('#direction')
            page.wait_for_function('!rebuilding')
            assert page.evaluate("""sign=>direction===sign && rows.every((i,j)=>{
                if(rankAt[i]!==j)return false;
                if(j>=16383)return i===(j===n-1?n-1:j-16383);
                if(i<n-16384||i===n-1)return false;
                const prev=rows[j-1];
                return !j||sign*(i%10-prev%10)>0||i%10===prev%10&&i>prev;
            })""", direction)
        page.select_option('#sort', 'Value')
        page.wait_for_function('!rebuilding')
        page.fill('#plotXMin', '3')
        page.fill('#plotXMax', '8')
        page.click('#plotApply')
        page.wait_for_function('!rebuilding')
        page.click('#plotSelect')
        before = page.evaluate('[...chosen]')
        assert before and all(N-16384 <= i < N-1 and 3 <= i % 10 <= 8 for i in before)
        review.held()
        page.wait_for_function('radialKey===statsKey() && !rebuilding')
        assert review.calls == [(0, 16384)] + [(i, 131072) for i in range(16384, N, 131072)]
        assert page.evaluate('[...chosen]') == before
        assert page.evaluate("""rows.length === Array.from(labels.keys()).filter(
            i=>i!==n-1&&i%10>=3&&i%10<=8).length &&
            rows.every(i=>i!==n-1&&i%10>=3&&i%10<=8) &&
            plots.x.counts.reduce((a,b)=>a+b,0)===n-1""")
        page.click('#plotSelect')
        assert page.evaluate("""()=>{
            if(chosen.size!==rows.length||!rows.every(i=>chosen.has(i)))return false;
            const i=rows[999],j=rankAt[0]===-1?0:1;
            choose(i,false,true);choose(j,false,true);
            const bits=atob(selectedMask());
            return chosen.size===rows.length && !chosen.has(i) && chosen.has(j) &&
              labels.every((_,k)=>!!(bits.charCodeAt(k>>>3)&(1<<(k&7)))===
                (k===j||k!==i&&rankAt[k]>=0));
        }""")
        # Retaining a large selection must intersect with the new filter and
        # preserve the original order, including a toggled-off row.
        assert page.evaluate("""async ()=>{
            focus=rows[0];
            const expected=[...chosen].filter(i=>meta.Value[i]>=10);
            filter={key:'Value',low:10};
            await rebuild(true);
            return chosen.size===expected.length && [...chosen].every((i,j)=>i===expected[j]);
        }""")
        page.click('#scatter')
        page.select_option('#plotY', 'Value')
        page.wait_for_function('!rebuilding && plots.y')
        for control, value in [('XMin', '3'), ('XMax', '8'), ('YMin', '200'), ('YMax', '900')]:
            page.fill('#plot' + control, value)
        page.click('#plotApply')
        page.wait_for_function('!rebuilding')
        page.click('#plotSelect')
        assert page.evaluate("""()=>{
            const bits=atob(selectedMask());
            let size=0;
            for(let i=0;i<n;i++){
                const v=(i*7919)%1009;
                const kept=i!==n-1 && i%10>=3 && i%10<=8 && v>=200 && v<=900;
                if(kept)size++;
                if(kept!==chosen.has(i)||kept!==(rankAt[i]>=0)||
                  kept!==!!(bits.charCodeAt(i>>>3)&(1<<(i&7))))return false;
            }
            return size===chosen.size && size===rows.length;
        }""")
        assert not errors, errors


if __name__ == '__main__':
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel='chrome', args=['--disable-background-networking'])
        check(browser, False)
        check(browser, True)
        browser.close()
    print(f'{N:,} rows passed in a real worker and fallback with progressive plots and exact selections.')
