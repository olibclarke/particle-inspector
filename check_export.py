"""Verify CryoSPARC export controls with synthetic picks and a mock publisher.

Run python -B check_export.py. The entire browser runs offline with no sockets.
"""
from tempfile import TemporaryDirectory
from unittest.mock import Mock
from urllib.parse import urlsplit

from playwright.sync_api import sync_playwright

import particle_inspector as pc
from test_app import AppTests, fake_source


class Review(AppTests):
    def browser_request(self, route):
        request = route.request
        url = urlsplit(request.url)
        if url.path not in ('/prepare', '/publish'):
            return super().browser_request(route)
        assert url.hostname == 'inspector.invalid' and request.method == 'POST'
        assert isinstance(self.app.src['publish'], Mock)
        self.operations.append((url.path, request.post_data_json))
        mime, data = self.request(url.path, request.post_data_buffer, raw=True)
        route.fulfill(body=data, content_type=mime)


def check_outputs(page, expected):
    box = page.locator('.outputCounts')
    assert box.locator('th').all_text_contents() == ['Particles', 'Matching micrographs']
    assert box.locator('tbody tr').count() == len(expected)
    for row, (name, particles, fields) in zip(box.locator('tbody tr').all(), expected):
        assert row.locator('span').all_text_contents() == [
            name, str(particles), 'micrographs_' + name, str(fields)]
    assert box.evaluate('box => box.scrollWidth <= box.clientWidth')


def check(page, server, limited):
    src = server.app.src
    preview, publish = src['preview'], src['publish']
    page.goto('https://inspector.invalid/')
    page.wait_for_function('ready')
    assert ('limited' in page.inner_text('#mode')) == limited
    page.click('#accept')
    page.click('#reject')
    for i in (0, 1, 5):
        page.click(f'#tiles [data-row="{i}"]', modifiers=['Meta'] if i else [])
    page.evaluate('writing')
    assert server.app.doc['labels'] == [1, -1, 0, 0, 0, 0]
    page.click('#export')
    scope = page.inner_text('.jobScope')
    assert '3 micrographs' in scope and '6 particles' in scope
    assert ('Limited review' in scope) == limited
    assert ('excluded' in scope) == limited
    assert page.get_attribute('#jobGroups', 'aria-pressed') == 'true'
    assert '(3)' in page.inner_text('#jobSelected')
    assert 'Unreviewed' in page.inner_text('#jobNote')
    assert page.is_disabled('#previewJob')
    page.fill('#jobWorkspace', 'invalid')
    page.click('#previewJob')
    assert 'W1' in page.inner_text('#jobError')
    preview.assert_not_called()

    # Deliver a valid response after the user edits either input or closes the dialog.
    if limited:
        page.evaluate("""() => {
          const previous=api;
          api=async (...args)=>{
            const result=await previous(...args);
            if(args[0]==='prepare' && window.delay)await new Promise(r=>window.resume=r);
            return result;
          };
        }""")
        for edit in ('workspace', 'mode', 'close'):
            page.fill('#jobWorkspace', 'W1')
            page.evaluate('window.delay=true;window.resume=null')
            page.click('#previewJob')
            page.wait_for_function('!!window.resume')
            if edit == 'workspace':
                page.fill('#jobWorkspace', 'W2')
            elif edit == 'mode':
                page.click('#jobSelected')
            else:
                page.click('#close')
            page.evaluate('window.delay=false;window.resume()')
            if edit == 'close':
                assert not page.is_visible('#dialog')
                page.click('#export')
            page.wait_for_function("$('previewJob').textContent==='Preview job'")
            assert page.inner_text('#title') == 'Export review'
        publish.assert_not_called()

    page.click('#jobSelected')
    page.fill('#jobWorkspace', 'w3')
    page.click('#previewJob')
    run = page.get_by_role('button', name='Create job', exact=True)
    run.wait_for()
    assert scope == page.inner_text('.jobScope')
    assert server.operations[-1][1]['selection'] == 'Iw=='  # rows 0, 1 and 5
    check_outputs(page, [('selected', 3, 2)])
    assert 'original particle coordinates' in page.inner_text('#body')
    publish.assert_not_called()
    page.evaluate('choose(2);choose(3,false,true);choose(4,false,true)')
    assert run.is_disabled() and 'changed' in page.inner_text('.jobWarning')
    page.get_by_role('button', name='Back', exact=True).click()
    assert page.input_value('#jobWorkspace') == 'W3'
    page.click('#previewJob')
    run.wait_for()
    check_outputs(page, [('selected', 3, 3)])
    run.click()
    page.wait_for_function("$('title').textContent==='Export verified'")
    workspace, groups = publish.call_args.args
    assert workspace == 'W3' and list(groups) == ['selected']
    assert groups['selected'].tolist() == [2, 3, 4]
    assert server.operations[-1][0] == '/publish'
    assert set(server.operations[-1][1]) == {'ticket', 'token', 'revision'}
    assert server.app.doc['labels'] == [1, -1, 0, 0, 0, 0]
    page.click('#close')

    page.click('#deselect')
    page.click('#export')
    page.fill('#jobWorkspace', 'W7')
    page.click('#jobSelected')
    assert page.is_disabled('#previewJob') and 'Select particles' in page.inner_text('#jobNote')
    page.click('#jobGroups')
    page.click('#previewJob')
    run.wait_for()
    assert 'selection' not in server.operations[-1][1]
    expected = [('accepted', 1, 1), ('rejected', 1, 1), ('undecided', 4, 3)]
    check_outputs(page, expected)
    page.set_viewport_size(dict(width=390, height=760))
    check_outputs(page, expected)
    page.set_viewport_size(dict(width=1280, height=900))
    assert scope == page.inner_text('.jobScope')
    run.click()
    page.wait_for_function("$('title').textContent==='Export verified'")
    workspace, groups = publish.call_args.args
    assert workspace == 'W7' and publish.call_count == 2
    assert {k: v.tolist() for k, v in groups.items()} == {
        'accepted': [0], 'rejected': [1], 'undecided': [2, 3, 4, 5]}


def main():
    pc.imports()
    with sync_playwright() as playwright:
        server = Review()
        server.operations = []
        browser = playwright.chromium.launch(channel='chrome', args=['--disable-background-networking'])
        context = browser.new_context(offline=True, service_workers='block')
        context.route('**/*', server.browser_request)
        page = context.new_page()
        page.set_default_timeout(6000)
        for limited in (True, False):
            with TemporaryDirectory() as directory:
                src = dict(fake_source(), limited_fields=3 if limited else None)
                server.app = pc.App(src, directory)
                check(page, server, limited)
                server.app = pc.App(dict(src, publish=None), directory)
                page.reload()
                page.click('#export')
                assert 'read only' in page.inner_text('#mode')
                assert not page.is_visible('#jobEditor') and '--read-only' in page.inner_text('#body')
                assert page.get_by_role('button', name='Decisions CSV').is_visible()
        browser.close()
    print('Full, limited and read-only scopes, group and selection outputs, and stale previews passed.')


if __name__ == '__main__':
    main()
