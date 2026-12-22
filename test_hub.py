"""Exercise chooser and review routing through the real handler, without sockets."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import Mock, patch

import cs_bridge as cs
import inspector_hub
import particle_inspector as pc
import test_app


def boot(page):
    return json.loads(re.search(rb'<script [^>]*id="data"[^>]*>(.*?)</script>', page, re.S)[1])


class HubTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.object(pc.os, 'umask'))
        self.auth = self.root / 'private-login.json'
        self.client = Mock()
        self.client.find_projects.return_value = [Obj(uid='P1', title='Example')]
        self.picks = Obj(type='particle', num_items=6, slots=[Obj(name='location')], results=[])
        fields = Obj(type='exposure', num_items=3, results=[Obj(name=cs.RAW)], slots=[])
        self.jobs = dict(J3=Obj(status='completed', outputs=dict(particles=self.picks)),
                         J1=Obj(status='completed', outputs=dict(micrographs=fields)))
        self.client.find_project.return_value.find_job.side_effect = self.jobs.__getitem__
        self.connect = self.enterContext(patch.object(cs, 'client', return_value=(self.client, 'v5.1')))
        self.load = self.enterContext(patch('inspector_bridge.open_connected', side_effect=self.source))
        self.form = dict(project='P1', particles='J3', micrographs='J1', diameter=72)
        self.http = test_app.AppTests()
        self.request = self.http.request

    @staticmethod
    def source(*args, **options):
        src = test_app.fake_source()
        if options['read_only']:
            src['publish'] = None
        return src

    def launch(self, *argv):
        with patch.object(pc, 'serve_app') as serve:
            pc.main([*argv, '--no-precompute', '--instance-info', str(self.auth),
                     '--data', str(self.root), '--workers', '8'])
        args, self.http.app = serve.call_args.args
        if isinstance(self.http.app, inspector_hub.Chooser):
            self.addCleanup(self.http.app.close)
        return args, self.http.app

    def open_review(self, status=200, **changes):
        return self.request('/open-review', dict(token=self.http.app.token,
                            settings=dict(self.form, **changes)), status=status)

    def test_chooser_start_and_request_checks(self):
        _, hub = self.launch('--choose', 'P1', 'J3', 'J1', '--preview-fields', '2')
        self.assertIsInstance(hub, inspector_hub.Chooser)
        self.assertTrue(self.request('/health')['chooser'])
        page = self.request('/')
        self.assertNotIn(self.auth.name.encode(), page)
        self.assertEqual(boot(page)['defaults']['preview_fields'], 2)
        self.assertEqual(boot(page)['token'], hub.token)
        self.request('/projects', status=404)
        body = dict(token=hub.token)
        self.request('/projects', {}, status=400)
        self.request('/projects', body, host='untrusted.invalid', status=403)
        self.request('/projects', body, origin=None, status=403)
        self.request('/projects', body, origin='https://untrusted.invalid', status=403)
        self.request('/projects', body, mime='text/plain', status=400)
        self.request('/projects', dict(body, extra='a'*16384), status=400)
        self.request('/save', body, status=404)
        self.request('/review/invalid/', status=404)
        self.connect.assert_not_called()
        self.assertEqual(self.request('/projects', body), {'projects': [{'project':'P1', 'title':'Example'}]})
        self.connect.assert_called_once_with(self.auth)
        self.load.assert_not_called()

    def test_check_open_and_recheck_completed_outputs(self):
        _, hub = self.launch('--choose')
        self.jobs['J3'].outputs['subset'] = self.picks
        checked = self.request('/check-source', dict(token=hub.token, settings=self.form))
        self.assertEqual(len(checked['outputs']['particles']), 2)
        self.open_review(status=400)
        self.jobs['J3'].status = 'running'
        self.open_review(particles='J3:subset', status=400)
        self.load.assert_not_called()
        self.jobs['J3'].status = 'completed'
        first = self.open_review(particles='J3:subset')
        self.assertEqual(first, self.open_review(particles='J3:subset', micrographs='J1:micrographs'))
        self.load.assert_called_once()
        opts = self.load.call_args.kwargs
        self.assertEqual(opts['instance_info'], self.auth)
        self.assertEqual(opts['particles'], 'J3:subset')
        self.assertEqual(opts['micrographs'], 'J1:micrographs')
        self.assertEqual(boot(self.request('/'))['reviews'], [first])
        self.assertEqual(self.request(first['url']+'health')['fields'], 3)
        state = self.request(first['url']+'preparation')
        self.assertEqual((state['paused'], state['workers']), (True, 8))

    def test_rerun_after_check_and_after_open_keeps_original_session(self):
        _, hub = self.launch()
        body = dict(token=hub.token, settings=self.form)
        checked = self.request('/check-source', body)['outputs']
        versions = {key: rows[0]['revision'] for key, rows in checked.items()}
        self.jobs['J3'].model = Obj(completed_count=2)
        reply = self.request('/open-review', dict(body, revisions=versions), status=400)
        self.assertIn('changed', reply['error'])
        self.load.assert_not_called()
        first = self.open_review()
        review = hub.reviews[first['id']].app
        checked = self.request('/check-source', body)['outputs']
        review.src['output_revisions'] = {key: rows[0]['revision'] for key, rows in checked.items()}
        self.assertEqual(first, self.open_review())
        self.picks.slots[0].versions = [42]
        self.assertIn('fresh review', self.open_review(status=400)['error'])
        self.load.assert_called_once()
        self.assertEqual(boot(self.request(first['url']))['token'], review.token)

    def test_review_paths_and_tokens_are_isolated(self):
        _, hub = self.launch('--choose')
        a = self.open_review(review_name='first')['url']
        b = self.open_review(review_name='second')['url']
        self.assertNotEqual(a, b)
        self.assertRegex(a, r'^/review/[a-f0-9]{24}/$')
        one, two = boot(self.request(a)), boot(self.request(b))
        self.assertTrue(one['chooser'])
        self.assertEqual(len({one['token'], two['token'], hub.token}), 3)
        payload = dict(token=one['token'])
        self.request('/projects', payload, status=400)
        self.request(b+'bootstrap', payload, accept=pc.wire.MIME, status=400)
        self.request(a+'bootstrap', payload, accept=pc.wire.MIME, origin=None, status=403)
        mime, data = self.request(a+'bootstrap', payload, accept=pc.wire.MIME, raw=True)
        self.assertEqual(mime, pc.wire.MIME)
        self.assertTrue(data.startswith(b'PC01'))
        path = 'field?i=0&kind=raw&lp=0&contrast=1'
        self.request('/'+path, status=404)
        self.request(a+path, host='untrusted.invalid', status=403)
        self.assertEqual(self.request(a+path, raw=True)[0], 'image/png')
        self.assertEqual(self.request(b+'column?key=test%2Fa'), [.2, .9, None, 0, None, .3])
        self.request(a+'../health', status=404)

    def test_close_reopen_and_stale_tabs(self):
        _, hub = self.launch('--choose')
        first = self.open_review()
        payload = dict(token=hub.token, id=first['id'])
        with hub.review(first['id']) as old:
            self.request('/close-review', payload, status=400)
            self.assertFalse(old.preparation.closed)
        self.assertTrue(self.request('/close-review', payload)['closed'])
        self.assertTrue(old.preparation.closed)
        second = self.open_review()
        self.assertNotEqual(first['url'], second['url'])
        self.request('/close-review', payload, status=400)
        self.assertIn(b'href="/"', self.request(first['url'], status=410))
        self.request(first['url']+'field?i=0', status=410)
        self.request(first['url']+'save', dict(token=old.token, revision=0), status=410)
        self.assertEqual(boot(self.request('/'))['reviews'], [second])
        self.assertEqual(boot(self.request(second['url']))['revision'], 0)

    def test_launch_read_only_is_enforced_but_saving_is_local(self):
        _, hub = self.launch('--choose', '--read-only')
        self.assertFalse(self.request('/health')['can_publish'])
        item = self.open_review(read_only=False)
        self.assertTrue(self.load.call_args.kwargs['read_only'])
        self.assertTrue(item['read_only'])
        url = item['url']
        self.assertFalse(self.request(url+'health')['can_publish'])
        review = boot(self.request(url))
        self.assertFalse(review['connected'])
        doc = dict(identity='abc123', classes=[], labels=[1, 0, 0, -1, 0, 0], positive=[], negative=[],
                   kind='denoised', diameter=72.)
        session = dict(token=review['token'], revision=0)
        saved = self.request(url+'save', dict(session, doc=doc))
        session['revision'] = saved['revision']
        self.request(url+'prepare', dict(session, workspace='W1'), status=400)
        self.request(url+'publish', dict(session, ticket='missing'), status=400)
        with hub.review(item['id']) as app:
            self.assertTrue(app.session.exists())
            app.src['preview'].assert_not_called()
        self.request('/close-review', dict(token=hub.token, id=item['id']))
        resumed = self.open_review()
        with hub.review(resumed['id']) as app:
            self.assertEqual(app.doc['labels'], doc['labels'])
            self.assertNotEqual(app.token, review['token'])

    def test_busy_load_and_conflicting_review_name(self):
        _, hub = self.launch('--choose')
        with hub.opening:
            self.open_review(status=400)
        self.load.assert_not_called()
        initial = self.open_review(read_only=True)
        self.open_review(read_only=False, status=400)
        self.assertFalse(self.request(initial['url']+'health')['can_publish'])
        self.assertEqual(boot(self.request('/'))['reviews'], [initial])

    def test_launcher_shutdown(self):
        args, hub = self.launch('--choose')
        item = self.open_review()
        with hub.review(item['id']) as app:
            worker = app.preparation
        with patch.object(pc, 'ThreadingHTTPServer') as server:
            http = server.return_value.__enter__.return_value
            http.serve_forever.side_effect = KeyboardInterrupt
            pc.serve_app(args, hub)
            self.assertIs(http.app, hub)
        self.assertTrue(worker.closed)
        self.assertFalse(hub.reviews)

    def test_default_when_no_ids_and_partial_direct_inputs(self):
        with patch.object(pc, 'account', return_value=self.auth), patch.object(pc, 'serve_app') as serve:
            pc.main([])
        args, self.http.app = serve.call_args.args
        self.addCleanup(self.http.app.close)
        self.assertTrue(args.choose)
        self.assertTrue(self.request('/health')['chooser'])
        self.assertEqual(boot(self.request('/'))['reviews'], [])
        self.request('/choose', status=404)
        self.connect.assert_not_called()
        self.load.assert_not_called()
        for args in (['P1'], ['P1', 'J3'], ['P1', 'J3', 'J1']):
            with self.subTest(args=args), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                pc.main(args)

    def test_direct_review_keeps_url_and_permissions(self):
        with patch.object(pc, 'account', return_value=self.auth) as account:
            args, hub = self.launch('p1', 'J3', 'J1', '--diameter', '72', '--read-only')
            root = boot(self.request('/'))
            self.assertEqual(root['chooser'], '/choose')
            self.assertTrue(root['livePreview'])
            health = self.request('/health')
            self.assertTrue(health['open_review'])
            self.assertEqual(health['particles'], 6)
            self.assertFalse(health['can_publish'])
            self.assertNotIn('chooser', health)
            page = boot(self.request('/choose'))
            primary, = page['reviews']
            self.assertEqual(primary['url'], '/')
            self.assertTrue(primary['read_only'])
            self.assertEqual(page['defaults'], dict(project='P1', alignment='stored', read_only=True))
            self.request('/projects', dict(token=root['token']), status=400)
            self.request('/close-review', dict(token=hub.token, id=primary['id']), status=400)
            self.assertEqual(self.open_review(read_only=False), primary)
            self.load.assert_called_once()
            item = self.open_review(review_name='new', read_only=False)
            self.assertTrue(item['read_only'])
            self.assertEqual(boot(self.request(item['url']))['chooser'], '/choose')
            self.assertNotEqual(root['token'], boot(self.request(item['url']))['token'])
            self.request('/close-review', dict(token=hub.token, id=item['id']))
            self.assertIn(b'href="/choose"', self.request(item['url'], status=410))
            self.assertEqual(root['token'], boot(self.request('/'))['token'])
            account.assert_called_once()
        with patch.object(pc, 'ThreadingHTTPServer') as server:
            http = server.return_value.__enter__.return_value
            http.serve_forever.side_effect = KeyboardInterrupt
            pc.serve_app(args, hub)
            self.assertTrue(hub.primary.preparation.closed)

    def test_direct_job_options_stay_with_original_project_and_review(self):
        _, hub = self.launch('P1', 'J3:particles', 'J1:micrographs', '--diameter', '72',
                             '--stats-on', 'denoised', '--score-on', 'denoised',
                             '--project-dir', str(self.root), '--preview-fields', '3',
                             '--review-name', 'initial', '--overlay', 'J4')
        self.assertEqual(hub.primary.src['initial_overlays'], ['J4'])
        self.assertEqual(hub.primary.initial_stats, 'denoised')
        self.assertEqual(self.load.call_args.kwargs['project_dir'], self.root)
        self.open_review(review_name='same-project')
        self.assertEqual(self.load.call_args.kwargs['project_dir'], self.root)
        self.load.side_effect = lambda **kw: dict(self.source(**kw), sources=['raw'])
        item = self.open_review(project='P2', review_name='other-project')
        self.assertIsNone(self.load.call_args.kwargs['project_dir'])
        self.assertIsNone(self.load.call_args.kwargs['preview_fields'])
        with hub.review(item['id']) as child:
            self.assertNotIn('initial_overlays', child.src)
            self.assertEqual((child.initial_kind, child.initial_stats), ('raw', 'raw'))

    def test_forwarded_launcher_uses_private_socket(self):
        path = self.root / 'review.sock'
        args, hub = self.launch('--choose', '--socket', str(path), '--port', '18895')
        with patch.object(pc, 'PrivateServer') as private, patch.object(pc, 'ThreadingHTTPServer') as tcp:
            pc.serve_app(args, hub)
            private.assert_called_once_with(path, 18895)
            tcp.assert_not_called()
            self.assertIs(private.return_value.__enter__.return_value.app, hub)
        self.connect.assert_not_called()

    def test_incompatible_launcher_options(self):
        for flags in (['--star', 'input.star'], ['--offline', 'output.html'], ['--preview', 'manifest'],
                      ['--overlay', 'J8'], ['--preview-fields', '0']):
            with self.subTest(flags=flags), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                pc.main(['--choose', *flags])
        self.connect.assert_not_called()
        self.load.assert_not_called()


if __name__ == '__main__':
    unittest.main()
