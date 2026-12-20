"""Offline Chrome check for selected-particle 2D class comparisons."""
from tempfile import TemporaryDirectory

import numpy as np
from playwright.sync_api import sync_playwright

import particle_inspector as pc
from test_app import AppTests, fake_source


def assignment(i):
    if i == 3:
        return None
    return dict(class_id=10*i, probability=[.975, .4, None, None, 0., 1.][i],
                endpoint='J9:class_averages', pose=i*np.pi/4, shift_A=(-6., 4.),
                info=dict(file='classes.mrcs', idx=i, native_psize_A=2., native_shape=[96, 96]))


def template(info):
    y, x = np.mgrid[:96, :96] - 48
    a = np.exp(-((x+7)**2+(y-3)**2)/20)
    b = np.exp(-((x-6)**2+(y+4)**2)/48)
    return (a + .7*b).astype(np.float32)


class Review(pc.App):
    """Record requests while using the actual 2D reference renderer."""

    def post(self, op, body, **kwargs):
        if op == 'class2d':
            self.requests.append(body)
        return super().post(op, body, **kwargs)


def check(page, server, app):
    def assigned(i):
        page.wait_for_function("""i => focus===i && $('classPreview').querySelector('img')?.naturalWidth
            && $('classCaption').textContent==='2D class '+(10*i)""", arg=i)

    page.goto('https://inspector.invalid/')
    page.wait_for_function("ready && $('magnify').querySelector('img')?.naturalWidth")
    assert page.is_hidden('#classOption') and page.is_hidden('#class2d')
    server.app = app
    page.reload()
    assigned(0)
    assert len(app.requests) == 1 and app.requests[0]['scale'] == 1.5
    assert page.inner_text('#classProbability b') == '97.5%'
    for width, height in [(840, 700), (1440, 980)]:
        page.set_viewport_size(dict(width=width, height=height))
        assert page.evaluate("""() => {
          const a=$('magnify').getBoundingClientRect(),b=$('classPreview').getBoundingClientRect();
          return a.width===b.width && a.height===b.height && a.top===b.top && a.right<b.left &&
            $('inspect').scrollWidth<=$('inspect').clientWidth;
        }""")
    page.click('#class2d')
    page.wait_for_function("""$('classCompare').querySelectorAll('img').length===2 &&
        [...$('classCompare').querySelectorAll('img')].every(i=>i.naturalWidth)""")
    for text in ('Assigned 2D class', 'Particle #1', 'Posterior 97.5%', 'J9:class_averages', '108 Å'):
        assert text in page.inner_text('#dialog')
    assert page.evaluate("""$('classCompare').querySelectorAll('img')[1].src===
        $('classPreview').querySelector('img').src""")
    page.keyboard.press('Escape')
    page.click('[data-kind=raw]')
    assert len(app.requests) == 1 and page.inner_text('#cropCaption') == 'Original'

    # A slow response for a previously selected row must never replace the current class.
    page.evaluate("""() => {
      const previous=api;
      api=async (...args)=>{
        const result=await previous(...args);
        if(args[0]==='class2d' && args[1].i===1)await new Promise(r=>window.resume=r);
        return result;
      };
    }""")
    page.click('#tiles [data-row="1"]')
    page.wait_for_function('!!window.resume')
    assert page.is_hidden('#classPreview img') and page.is_hidden('#classProbability')
    page.keyboard.press('ArrowRight')
    assigned(2)
    page.evaluate('resume()')
    assert page.is_hidden('#classProbability') and page.inner_text('#classCaption') == '2D class 20'
    page.keyboard.press('ArrowRight')
    page.wait_for_function("$('classPreview').textContent==='No match'")
    assert page.get_attribute('#class2d', 'title') == 'No assigned class'
    assert page.is_disabled('#class2d') and page.is_hidden('#classPreview img')

    page.click('#display')
    page.uncheck('#showClass2d')
    page.click('#tiles [data-row="4"]')
    assert page.is_hidden('#class2d')
    page.locator('#scale').fill('2')
    page.check('#showClass2d')
    assigned(4)
    assert [q['i'] for q in app.requests] == [0, 1, 2, 3, 4]
    assert page.inner_text('#classProbability b') == '0%' and app.requests[-1]['scale'] == 2
    page.select_option('#positions', '2D')
    page.wait_for_function("!switching && alignment==='2D'")
    assigned(4)
    assert [app.requests[-1][k] for k in ('x', 'y')] == [63, 58]
    page.locator('#magnify img').click(position=dict(x=23, y=48))
    assigned(4)
    assert [app.requests[-1][k] for k in ('x', 'y')] == page.evaluate('position(4)')
    page.click('#undo')
    assigned(4)
    assert len(app.requests) == 7  # Undo reuses the previous comparison.
    page.evaluate('writing')


def main():
    pc.imports()
    src = fake_source()
    src.update(alignment='stored', positions={'stored': src['xy'], '2D': src['xy'] + [3., -2.]})
    with TemporaryDirectory() as directory, sync_playwright() as playwright:
        server = AppTests()
        server.app = pc.App(src, directory)
        app = Review(dict(src, class2d=assignment, class_origins=src['xy'], read_class=template), directory)
        app.requests = []
        browser = playwright.chromium.launch(channel='chrome', args=['--disable-background-networking'])
        context = browser.new_context(offline=True, service_workers='block')
        context.route('**/*', server.browser_request)
        page = context.new_page()
        page.set_default_timeout(5000)
        check(page, server, app)
        browser.close()
    print('Focused 2D class, comparison, navigation, centers, stale results and cache passed.')


if __name__ == '__main__':
    main()
