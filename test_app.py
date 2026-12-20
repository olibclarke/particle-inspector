"""In-process HTTP and session tests. No sockets, account or CryoSPARC writes."""
import base64
from contextlib import redirect_stdout
from http.client import HTTPResponse
from io import BytesIO, StringIO
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.parse import urlencode, urlsplit

import numpy as np
from PIL import Image

import particle_inspector as pc


HOST = '127.0.0.1:8793'


class Wire:
    """Pass raw HTTP through the actual handler using only in-memory streams."""
    def __init__(self, data):
        self.data = data
        self.sent = BytesIO()

    def makefile(self, *args):
        return BytesIO(self.data)

    def sendall(self, data):
        self.sent.write(data)


def fake_source():
    planes = np.random.default_rng(123).normal(size=(3, 172, 192)).astype(np.float32)
    return dict(
        name='Test P1 / J3', identity='abc123', diameter=72.,
        images=[dict(uid=str(2**63 + i), name=f'Field {i}', psize_A=2., shape=[172, 192])
                for i in range(3)],
        fields=np.array([1, 0, 0, 1, 2, 0]),
        xy=np.array([[50., 70.], [70., 50.], [70., 50.], [53., 74.], [60., 60.], [80., 50.]]),
        uids=[str(2**64 - i - 1) for i in range(6)], sources=['raw', 'denoised'],
        read=lambda field, kind: planes[field] * (1 if kind == 'raw' else -1),
        metrics={'test/a': np.array([.2, .9, np.nan, 0, np.inf, .3])},
        endpoints={'particles': 'J3:particles', 'micrographs': 'J1:micrographs'},
        preview=Mock(side_effect=lambda groups: {k: len(v) for k, v in groups.items()}),
        publish=Mock(return_value='J4'))


class AppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pc.imports()

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.src = fake_source()
        self.app = pc.App(self.src, self.root)
        # An empty capsid is a counterexample and a valid accepted particle.
        self.doc = dict(identity=self.src['identity'], classes=['Full', 'Empty'],
                        labels=[2, -1, 3, 1, 0, 2], positive=[0], negative=[2],
                        kind='denoised', diameter=72.)

    def request(self, path, body=None, status=200, host=HOST, origin='http://' + HOST,
                mime='application/json', accept=None, raw=False):
        method = 'GET' if body is None else 'POST'
        payload = body if isinstance(body, bytes) else b'' if body is None else pc.encode(body).encode()
        headers = [f'{method} {path} HTTP/1.1', f'Host: {host}', 'Connection: close',
                   f'Content-Type: {mime}', f'Content-Length: {len(payload)}']
        if origin is not None:
            headers.append('Origin: ' + origin)
        if accept:
            headers.append('Accept: ' + accept)
        request = Wire(('\r\n'.join(headers) + '\r\n\r\n').encode() + payload)
        pc.Handler(request, ('127.0.0.1', 12345), SimpleNamespace(server_port=8793, app=self.app))
        response = HTTPResponse(Wire(request.sent.getvalue()))
        response.begin()
        data = response.read()
        self.assertEqual(response.status, status, data[:250])
        self.assertEqual(int(response.headers['Content-Length']), len(data))
        self.assertEqual(response.headers['Cache-Control'], 'no-store')
        if raw:
            return response.headers['Content-Type'], data
        if response.headers.get_content_type() == 'application/json':
            return json.loads(data)
        return data

    def browser_request(self, route):
        """Serve offline browser checks with the same JSON and binary HTTP bodies as live."""
        request = route.request
        url = urlsplit(request.url)
        assert url.hostname == 'inspector.invalid' and url.path not in ('/prepare', '/publish')
        mime, data = self.request(request.url.removeprefix('https://inspector.invalid'),
                                  request.post_data_buffer, raw=True,
                                  mime=request.headers.get('content-type', 'application/json'),
                                  accept=request.headers.get('accept'))
        route.fulfill(body=data, content_type=mime)

    def post(self, name, status=200, **kwargs):
        body = dict(token=self.app.token, revision=self.app.rev)
        body.update(kwargs)
        return self.request('/' + name, body, status)

    def test_review_root_preserves_existing_data_by_dataset(self):
        with patch.object(Path, 'home', return_value=self.root):
            new = self.root / '.particle-inspector'
            old = self.root / '.particle-curator'
            key = self.src['identity']
            self.assertEqual(pc.review_root(key), new)
            self.app = pc.App(self.src, old, review_name='pilot')
            self.post('save', doc=self.doc)
            self.assertEqual(pc.review_root(key), old)
            reopened = pc.App(self.src, pc.review_root(key), review_name='pilot')
            self.assertEqual(reopened.session, self.app.session)
            self.assertEqual(reopened.doc['labels'], self.doc['labels'])
            self.assertFalse(new.exists())
            self.assertEqual(pc.review_root('new-dataset'), new)
            self.assertEqual(pc.review_root(key, new), new)
            (new / key).mkdir(parents=True)
            self.assertEqual(pc.review_root(key), new)
            self.assertEqual(pc.review_root(key, old), old)

    def test_legacy_probe_is_opt_in_and_keeps_current_name(self):
        with patch.dict('os.environ', INSPECTOR_LEGACY_PROBE='1'):
            mime, body = self.request('/health', raw=True)
            self.assertEqual(json.loads(body)['app'], 'Particle Inspector')
            self.assertIn(b'"app":"Particle Curator"', body)
        with patch.dict('os.environ', INSPECTOR_LEGACY_PROBE='0'):
            self.assertNotIn('legacy', self.request('/health'))

    def test_limited_live_status_and_publication(self):
        self.app = pc.App(dict(self.src, publish=None), self.root)
        self.assertTrue(self.app.metadata()['livePreview'])
        self.assertFalse(self.app.metadata()['connected'])
        self.assertEqual(self.request('/health'), dict(app='Particle Inspector', particles=6,
                         fields=3, live=True, can_publish=False))
        self.post('save', doc=self.doc)
        self.post('prepare', status=400, workspace='W1')
        self.src['publish'].assert_not_called()

    def test_assigned_class_request_includes_only_safe_metadata(self):
        self.assertFalse(self.app.metadata()['class2D'])
        info = dict(file='private/path/stack.mrc', idx=7, native_shape=[64, 64], native_psize_A=2.)
        plane = np.random.default_rng(3).normal(size=(64, 64)).astype('f')
        self.src.update(class2d=lambda i: dict(class_id=7, probability=.875, info=info, pose=.4,
                                               shift_A=(2., 4.), endpoint='J7:class_averages') if i == 0 else None,
                        class_origins=self.src['xy'], read_class=Mock(return_value=plane))
        self.assertTrue(self.app.metadata()['class2D'])
        self.assertFalse(self.app.metadata(offline=True)['class2D'])
        for args in (dict(i=-1), dict(i=6), dict(i=False), dict(x=12), dict(x=-100, y=0),
                     dict(scale=True), dict(scale=0), dict(scale=3.01)):
            self.post('class2d', status=400, **(dict(i=0, scale=1.5) | args))
        self.assertIsNone(self.post('class2d', i=1, scale=1.5)['image'])
        self.assertIsNone(self.post('class2d', i=0, scale=1.5, x=180, y=120)['image'])
        self.src['read_class'].assert_not_called()
        result = self.post('class2d', i=0, scale=1.5)
        with Image.open(BytesIO(base64.b64decode(result.pop('image').split(',')[1]))) as im:
            self.assertEqual(im.size, (256, 256))
        self.assertEqual(result, dict(classId=7, probability=.875, endpoint='J7:class_averages'))
        self.assertIsNone(self.app.doc)
        self.assertEqual(self.app.rev, 0)

    def test_selection_ticket_preserves_original_rows_and_unreviewed_choices(self):
        self.src['limited_fields'] = 3
        self.assertTrue(self.app.metadata()['connected'])
        self.assertEqual(self.app.metadata()['limitedFields'], 3)
        self.post('save', doc=self.doc)
        # Rows 1, 4 and 5 have different review decisions and nonsequential UIDs.
        selection = base64.b64encode(bytes([0b110010])).decode()
        plan = self.post('prepare', workspace='W3', selection=selection)
        self.assertEqual(plan['counts'], {'selected': 3})
        self.assertEqual(plan['micrographs'], {'selected': 2})
        self.src['publish'].assert_not_called()
        self.post('publish', ticket=plan['ticket'])
        workspace, groups = self.src['publish'].call_args.args
        self.assertEqual(workspace, 'W3')
        self.assertEqual(set(groups), {'selected'})
        np.testing.assert_array_equal(groups['selected'], [1, 4, 5])
        record = json.loads(next(self.app.directory.glob('export-*.json')).read_text())
        self.assertEqual(record['selected_uids'], [self.src['uids'][i] for i in [1, 4, 5]])
        self.assertEqual(self.doc, self.app.doc)
        self.post('publish', status=400, ticket=plan['ticket'])
        self.src['publish'].assert_called_once()

    def test_selection_preview_rejects_wrong_sizes_padding_and_changes(self):
        self.post('save', doc=self.doc)
        for bad in [None, [], 0, '', '!!!?', 'AA==', '/w==', 'AQA=', 'AAAA', 'AAAAAA==']:
            self.post('prepare', workspace='W3', selection=bad, status=400)
        first = self.post('prepare', workspace='W3', selection='AQ==')
        second = self.post('prepare', workspace='W3', selection='Ag==')
        self.post('publish', ticket=first['ticket'], status=400)
        self.post('publish', ticket=second['ticket'], selection='AQ==', status=400)
        self.src['publish'].assert_not_called()
        chosen = [0, 7, 8, 63, 1234, 100027]
        mask = np.zeros(100028, np.uint8)
        mask[chosen] = 1
        packed = base64.b64encode(np.packbits(mask, bitorder='little')).decode()
        self.assertEqual(len(packed), 16672)
        np.testing.assert_array_equal(pc.selected_rows(packed, len(mask)), chosen)

    def wait_prepared(self, *, statistics=True):
        worker = self.app.preparation
        with worker.condition:
            self.assertTrue(worker.condition.wait_for(
                lambda: worker.state == 'ready' and
                (not statistics or worker.status()['statistics']['state'] == 'ready'),
                timeout=5), worker.status())
        status = self.request('/preparation')
        self.assertEqual(status['done'], len(self.src['uids']))
        return status

    def test_auto_prepare_first_search_and_saved_settings(self):
        self.app = pc.App(dict(self.src, publish=None), self.root)
        self.app.start_preparation()
        self.addCleanup(self.app.preparation.close)
        self.assertTrue(self.app.metadata()['precompute'])
        self.assertFalse(self.app.metadata(offline=True)['precompute'])
        status = self.wait_prepared()
        self.assertEqual(status['kind'], 'denoised')
        self.assertEqual(status['statistics'], dict(kind='raw', done=6, total=6, state='ready'))
        self.assertEqual(self.app.metadata()['initialStats'], 'raw')
        self.assertFalse(self.app.session.exists())
        with patch.object(self.app.images, 'crops', side_effect=AssertionError('warm cache missed')):
            result = self.post('analysis', run='interactive', includeMetrics=False,
                               kind='denoised', diameter=72., positive=[0], negative=[4])
            self.assertEqual(len(result['scores']), 6)
            self.assertIsNone(result['metrics'])
            statistics = self.post('analysis', kind='raw', diameter=72.)
            self.assertEqual(set(statistics['metrics']), set(pc.ncc.METRICS))
        self.post('save', doc=dict(self.doc, diameter=54.))
        status = self.wait_prepared()
        self.assertEqual((status['kind'], status['diameter']), ('denoised', 54.))
        self.app.preparation.close()
        self.app = pc.App(self.src, self.root)
        with patch.object(self.app.images, 'crops', side_effect=AssertionError('restored cache missed')):
            self.app.start_preparation()
            self.addCleanup(self.app.preparation.close)
            self.assertEqual(self.app.metadata()['initialKind'], 'denoised')
            self.assertEqual(self.wait_prepared(), status)
        self.src['publish'].assert_not_called()

    def test_independent_analysis_defaults_and_saved_sources(self):
        only_raw = dict(self.src, sources=['raw'])
        app = pc.App(only_raw, self.root)
        self.assertEqual(app.metadata()['initialKind'], 'raw')
        self.assertEqual(app.metadata()['initialStats'], 'raw')
        for key in ['score_on', 'stats_on']:
            with self.assertRaisesRegex(ValueError, 'available micrographs'):
                pc.App(only_raw, self.root, **{key: 'denoised'})
        self.app = pc.App(self.src, self.root, score_on='raw', stats_on='denoised')
        self.assertEqual(self.app.metadata()['initialKind'], 'raw')
        self.assertEqual(self.app.metadata()['initialStats'], 'denoised')
        self.post('save', doc=dict(self.doc, statsKind='unknown'), status=400)
        self.post('save', doc=self.doc)  # Legacy reviews omit statsKind.
        self.post('save', patch=dict(identity=self.src['identity'], statsKind='denoised'))
        self.post('save', patch=dict(identity=self.src['identity'], kind='raw'))
        self.app = pc.App(self.src, self.root)
        self.app.start_preparation()
        self.addCleanup(self.app.preparation.close)
        status = self.wait_prepared()
        self.assertEqual(status['kind'], 'raw')
        self.assertEqual(status['statistics']['kind'], 'denoised')
        self.assertEqual(self.app.bootstrap()['doc']['statsKind'], 'denoised')
        self.post('save', patch=dict(identity=self.src['identity'], statsKind='raw'))
        self.assertEqual(self.wait_prepared()['statistics']['kind'], 'raw')
        self.assertEqual(len(list(self.app.directory.glob('features-*.npy'))), 2)

    def test_position_cache_selection_and_reuse(self):
        xy = self.src['xy']
        positions = {'stored': xy, '2D': xy+[2., 1.], '3D': xy+[8., -4.]}
        self.app = pc.App(dict(self.src, alignment='stored', positions=positions), self.root)
        self.app.start_preparation('raw')
        self.addCleanup(self.app.preparation.close)
        self.assertEqual(self.wait_prepared()['alignment'], 'stored')
        settings = dict(kind='raw', diameter=72)
        self.post('positions', status=400, alignment='4D', **settings)
        for mode in ['2D', '3D', 'stored', '2D']:
            view = self.post('positions', alignment=mode, **settings)
            np.testing.assert_allclose(view['xy'], positions[mode])
            self.assertEqual(self.wait_prepared()['alignment'], mode)
            crops = pc.Images(dict(self.src, xy=positions[mode])).crops(range(len(xy)), 'raw')
            expected = pc.ncc.rank(pc.ncc.describe(crops)[0], [0], [])
            # A ready report must mean the requested bank is complete.
            with patch.object(self.app.banks[mode].images, 'crops', side_effect=AssertionError('cache missed')):
                result = self.post('analysis', alignment=mode, positive=[0], **settings)
            np.testing.assert_allclose(result['scores'], expected, atol=1e-6)
        self.assertEqual(len(list(self.app.directory.glob('features-*.npy'))), 3)
        self.assertFalse(self.app.session.exists())
        self.assertEqual(self.app.rev, 0)

    def test_background_statistics_follow_positions_and_recentered_picks(self):
        xy = self.src['xy']
        positions = {'stored': xy, '3D': xy+[3., 2.]}
        self.app = pc.App(dict(self.src, alignment='stored', positions=positions), self.root)
        self.app.start_preparation(paused=True)
        self.addCleanup(self.app.preparation.close)
        params = dict(kind='denoised', diameter=72., alignment='3D')
        self.post('positions', **params)
        self.post('preparation', paused=False)
        self.assertEqual(self.wait_prepared()['alignment'], '3D')
        edited = {'0': [65., 80.]}
        self.post('save', doc=dict(self.doc, centers=edited), alignment='3D')
        self.wait_prepared()
        bank = self.app.banks['3D']
        expected = pc.ncc.describe(bank.images.crops(range(6), 'raw', centers={0: edited['0']}))[1]
        with patch.object(bank.images, 'crops', side_effect=AssertionError('expected warm statistics')):
            result = self.post('analysis', kind='raw', diameter=72., alignment='3D')
        for name, values in expected.items():
            np.testing.assert_array_equal(result['metrics'][name], values)

    def test_foreground_measurements_while_paused_are_reused_on_resume(self):
        self.app.start_preparation(paused=True)
        self.addCleanup(self.app.preparation.close)
        self.post('analysis', kind='raw', diameter=72.)
        status = self.request('/preparation')
        self.assertEqual((status['state'], status['statistics']['state']), ('paused', 'ready'))
        with patch.object(self.app.features, 'get', wraps=self.app.features.get) as calls:
            self.post('preparation', paused=False)
            self.wait_prepared()
            self.assertEqual([c.args[0] for c in calls.call_args_list], ['denoised'])

    def test_neighbor_counts_use_input_diameter_per_field_and_follow_centers(self):
        key = 'Neighbors within 1 diameter'
        # On field 0 two rows coincide, and a third sits exactly 72 Å away.
        # Field 2 has only one row, even though its coordinates overlap field 0.
        self.src['images'][0]['psize_A'] = 3.
        xy = self.src['xy']
        xy[5] = [94., 50.]
        xy[4] = xy[1]
        shifted = xy.copy()
        shifted[5, 0] += .001
        positions = {'stored': xy, '3D': shifted}
        self.app = pc.App(dict(self.src, alignment='stored', positions=positions), self.root)
        self.assertIn(key, self.app.metadata()['keys'])
        path = '/column?' + urlencode({'key': key})
        self.assertEqual(self.request(path), [1, 2, 2, 1, 0, 2])

        settings = dict(kind='raw', diameter=36.)
        view = self.post('positions', alignment='3D', **settings)
        self.assertEqual(view['columns'][key], [1, 1, 1, 1, 0, 0])
        doc = dict(self.doc, **settings)
        moved = dict(doc, centers={'1': [118., 50.]})
        changes = self.post('save', alignment='3D', doc=moved)['geometry']
        self.assertEqual(changes['rows'], [1, 2, 5])
        self.assertEqual(changes['columns'][key], [1, 0, 1])
        stored = self.post('positions', alignment='stored', **settings)
        self.assertEqual(stored['columns'][key], [1, 1, 1, 1, 0, 2])
        self.assertEqual(self.request(path), stored['columns'][key])
        undo = self.post('save', alignment='stored', doc=doc)['geometry']
        self.assertEqual(undo['columns'][key], [2, 2, 2])

    def test_workers_are_shared_across_banks_and_do_not_invalidate_scores(self):
        positions = {'stored': self.src['xy'], '2D': self.src['xy'] + 1.}
        self.app = pc.App(dict(self.src, positions=positions, alignment='stored'), self.root)
        self.app.start_preparation(paused=True)
        self.addCleanup(self.app.preparation.close)
        other = self.app.bank(dict(alignment='2D'))
        self.assertEqual(self.app.metadata()['workers'], 4)
        self.assertIsNone(self.app.metadata(offline=True)['workers'])
        for invalid in (True, None, 1, 2, 5, 16, 8.0, '8'):
            self.post('preparation', status=400, workers=invalid)
        self.post('preparation', status=400, workers=8, paused=False)
        self.post('preparation', status=400, workers=8, token='invalid')
        self.post('preparation', status=400, workers=8, revision=123)
        self.assertEqual(self.request('/preparation')['workers'], 4)
        state = self.post('preparation', workers=8)
        self.assertTrue(state['paused'])
        self.assertEqual((state['workers'], other.images.workers), (8, 8))
        self.post('preparation', paused=False)
        ready = self.wait_prepared()
        self.assertEqual(ready['workers'], 8)
        self.assertEqual(self.post('preparation', workers=4), dict(ready, workers=4))
        self.assertEqual(self.app.rev, 0)
        self.assertFalse(self.app.session.exists())
        with patch.object(self.app.images, 'crops', side_effect=AssertionError('cache missed')):
            result = self.post('analysis', kind='denoised', diameter=72., positive=[0])
        self.assertEqual(len(result['scores']), 6)

    def test_pause_only_controls_background_preparation(self):
        self.app.start_preparation('denoised', paused=True)
        self.addCleanup(self.app.preparation.close)
        self.assertEqual(self.request('/preparation')['state'], 'paused')
        self.post('preparation', paused='no', status=400)
        self.post('preparation', paused=False, token='wrong', status=400)
        self.post('preparation', paused=False, revision=99, status=400)
        self.assertGreater(self.post('analysis', **self.doc)['scores'][0], 0)
        status = self.wait_prepared(statistics=False)
        self.assertTrue(status['paused'])
        self.assertEqual(status['statistics']['state'], 'paused')
        self.post('save', doc=dict(self.doc, kind='raw'))
        self.assertEqual(self.request('/preparation')['state'], 'paused')
        self.post('preparation', paused=False)
        self.assertEqual(self.wait_prepared()['kind'], 'raw')
        self.assertEqual(self.app.rev, 1)

    def test_private_server_rejects_shared_directory(self):
        private = self.root / 'shared'
        private.mkdir()
        private.chmod(0o755)
        with self.assertRaisesRegex(ValueError, "owner-only"):
            pc.PrivateServer(private / 'test.sock', 18894)

    def test_home_columns_and_missing_values(self):
        page = self.request('/', origin=None).decode()
        self.assertIn('function offlineRank(', page)
        self.assertIn('function exportDialog()', page)
        self.assertNotIn('/* CLIENT */', page)
        boot = json.loads(re.search('<script type="application/json" id="data">(.*?)</script>', page)[1])
        self.assertTrue(boot['connected'])
        self.assertEqual(boot['uids'][0], '18446744073709551615')
        self.assertNotEqual(boot['uids'][1], boot['uids'][2])
        self.assertEqual(boot['xy'][1], boot['xy'][2])
        self.assertEqual(boot['token'], self.app.token)
        near = self.request('/column?' + urlencode({'key': 'Nearest neighbor (Å)'}))
        self.assertEqual([10., 0., 0., 10., None, 20.], near)
        self.assertEqual(self.request('/column?key=test%2Fa'), [.2, .9, None, 0., None, .3])
        self.request('/column?key=missing', status=400)
        self.request('/missing', status=404)

    def test_boot_source_cannot_close_script_tag(self):
        self.src['name'] = '</script><p>test</p>'
        page = self.request('/', origin=None).decode()
        self.assertNotIn(self.src['name'], page)
        boot = json.loads(re.search('<script type="application/json" id="data">(.*?)</script>', page)[1])
        self.assertEqual(boot['name'], self.src['name'])

    def test_local_origin_and_session_token(self):
        body = dict(token=self.app.token, revision=0, doc=self.doc)
        self.request('/save', body, status=403, host='other.local')
        self.request('/save', body, status=403, origin=None)
        self.request('/save', body, status=403, origin='https://example.org')
        self.request('/save', body, status=400, mime='text/plain')
        self.post('save', status=400, token='wrong', doc=self.doc)
        self.assertFalse(self.app.session.exists())

    def test_session_validation_and_resume(self):
        for change in [dict(identity='different'), dict(labels=[0]), dict(labels=[True]*6),
                       dict(labels=[4]*6), dict(classes=['Full', 'full']), dict(classes=['..']),
                       dict(positive=[2]), dict(negative=[6]), dict(kind='unknown'), dict(diameter=0)]:
            with self.subTest(change=change):
                self.post('save', status=400, doc=dict(self.doc, **change))
        self.assertFalse(self.app.session.exists())
        self.assertEqual(self.post('save', doc=self.doc)['revision'], 1)
        self.post('save', status=400, revision=0, doc=dict(self.doc, labels=[0]*6))
        old_token = self.app.token
        self.app = pc.App(self.src, self.root)
        self.assertEqual(self.app.rev, 1)
        self.assertEqual(self.app.doc, self.doc)
        self.assertNotEqual(self.app.token, old_token)
        self.assertIsNone(pc.App(dict(self.src, identity='other'), self.root).doc)
        self.post('save', status=400, token=old_token, doc=self.doc)

    def test_independent_servers_cannot_overwrite_or_publish_stale_reviews(self):
        stale = pc.App(self.src, self.root)
        self.post('save', doc=self.doc)
        with self.assertRaisesRegex(ValueError, 'Another server'):
            stale.post('save', dict(token=stale.token, revision=0, doc=self.doc))
        second = pc.App(self.src, self.root)
        plan = self.post('prepare', workspace='W1')
        changed = dict(self.doc, labels=[0]*6)
        second.post('save', dict(token=second.token, revision=1, doc=changed))
        for op, params in [('prepare', dict(workspace='W1')),
                           ('publish', dict(ticket=plan['ticket'])), ('save', dict(doc=self.doc))]:
            with self.subTest(op=op):
                self.assertIn('Another server', self.post(op, status=400, **params)['error'])
        self.src['publish'].assert_not_called()
        self.assertEqual(pc.App(self.src, self.root).doc, changed)

    def test_move_only_recalculates_one_row_and_undo_restores_base(self):
        original = self.src['xy'].copy()
        center = [54.25, 73.5]
        params = dict(kind='denoised', diameter=72., positive=[0], negative=[2])
        before = self.post('analysis', **params)
        old_crop = '/tile?i=0&kind=denoised&lp=0&contrast=1&scale=1.5'
        old_png = self.request(old_crop)
        changed_png = self.request(old_crop + '&x=54.25&y=73.5')
        self.assertNotEqual(changed_png, old_png)
        self.assertEqual(self.request(old_crop), old_png)
        doc = dict(self.doc, centers={'0': center})
        with patch.object(self.app.images, 'crops', wraps=self.app.images.crops) as crops:
            answer = self.post('save', doc=doc)
            self.assertEqual(crops.call_count, 1)
            self.assertEqual(list(crops.call_args.args[0]), [0])
            self.assertEqual(crops.call_args.kwargs['centers'], {0: tuple(center)})
            self.assertEqual(answer['geometry']['rows'], [0, 3])
            expected = 2 * np.hypot(1.25, .5)
            near = self.request('/column?' + urlencode({'key': 'Nearest neighbor (Å)'}))
            self.assertAlmostEqual(near[0], expected)
            self.assertAlmostEqual(near[3], expected)
            self.post('save', doc=dict(doc, labels=[0] * 6))
            after = self.post('analysis', run='moved', **params)
            self.assertNotEqual(after['scores'], before['scores'])
            self.assertEqual(self.post('analysis', centers={}, **params), before)
            self.post('save', doc=self.doc)
            self.assertEqual(self.post('analysis', **params), before)
            self.post('save', doc=doc)
            self.assertEqual(self.post('analysis', **params), after)
            self.assertEqual(crops.call_count, 1)
        self.app = pc.App(self.src, self.root)
        self.assertEqual(self.app.doc, doc)
        self.app.start_preparation()
        self.addCleanup(self.app.preparation.close)
        self.wait_prepared()
        with patch.object(self.app.images, 'crops', side_effect=AssertionError('cache miss')):
            self.assertEqual(self.post('analysis', **params), after)
        np.testing.assert_array_equal(original, self.src['xy'])
        self.src['publish'].assert_not_called()

    def test_edited_example_stream_matches_fresh_scoring_and_new_diameter(self):
        centers = {'1': [68.25, 49.5], '4': [64., 57.], '5': [69., 49.]}
        self.post('save', doc=dict(self.doc, centers=centers))
        fresh = dict(self.src, xy=self.src['xy'].copy())
        for key, xy in centers.items():
            fresh['xy'][int(key)] = xy
        images = pc.Images(fresh)
        for kind, diameter in [('raw', 72.), ('denoised', 72.), ('denoised', 58.)]:
            refs = [1, 0]
            crops = images.crops(range(6), kind, diameter=diameter)
            vectors, metrics = pc.ncc.describe(crops)
            expected = pc.ncc.rank(vectors, refs, [4])
            args = dict(kind=kind, diameter=diameter, positive=refs, negative=[4])
            with patch('inspector_features._BATCH', 2), patch.object(
                    pc.ncc, 'Scorer', wraps=pc.ncc.Scorer) as scorer:
                cold = self.post('analysis', run='stream', **args)
                np.testing.assert_array_equal(scorer.call_args_list[0].args[0], vectors[[1, 0, 4]])
            np.testing.assert_array_equal(cold['scores'], expected)
            for key, values in metrics.items():
                np.testing.assert_array_equal(cold['metrics'][key], values)
            self.assertEqual(self.post('analysis', **args), cold)

    def test_bad_centers_and_failed_descriptor_read_leave_review_unchanged(self):
        self.post('save', doc=self.doc)
        saved = self.app.session.read_bytes()
        for invalid in ([], None, {'2': [-.6, 1]}, {'03': [20, 30]}, {'-1': [0, 0]},
                        {'1': [1, True]}, {'1': [1]}, {'6': [2, 3]}, {'0': [191.5, 4]}):
            self.post('save', status=400, doc=dict(self.doc, centers=invalid))
            self.post('analysis', status=400, **dict(self.doc, centers=invalid))
        path = '/tile?i=0&kind=raw&lp=0&contrast=1&scale=1.5'
        for q in ('&x=1', '&x=NaN&y=2', '&x=1&y=9999'):
            self.request(path + q, status=400)
        with patch.object(self.app.images, 'crops', side_effect=RuntimeError('Read failed')):
            self.post('save', status=400, doc=dict(self.doc, centers={'0': [77, 55]}))
        self.assertEqual(self.app.session.read_bytes(), saved)
        self.assertEqual(self.app.centers, {})
        self.assertEqual(self.app.rev, 1)

    def test_separate_review_reuses_cache_and_keeps_original_decisions(self):
        self.post('save', doc=self.doc)
        baseline = self.post('analysis', **self.doc)
        original = self.app
        self.app = pc.App(self.src, self.root, 'recentered')
        self.assertEqual(self.app.doc, self.doc)
        self.assertEqual(self.app.directory, original.directory)
        self.assertNotEqual(self.app.session, original.session)
        with patch.object(self.app.images, 'crops', side_effect=AssertionError('cache miss')):
            self.assertEqual(self.post('analysis', **self.doc), baseline)
        updated = dict(self.doc, centers={'0': [23., 56.]})
        self.post('save', doc=updated)
        self.assertEqual(pc.App(self.src, self.root, 'recentered').doc, updated)
        self.assertEqual(pc.App(self.src, self.root).doc, self.doc)
        with self.assertRaises(ValueError):
            pc.App(self.src, self.root, '../bad')

    def test_ranking_failure_releases_busy_flag(self):
        with self.app.busy:
            self.post('analysis', status=400, **self.doc)
        with patch.object(self.app.features, 'get', side_effect=RuntimeError('Failed read')):
            self.post('analysis', status=400, **self.doc)
        self.assertIsNone(self.request('/progress'))
        self.assertFalse(self.app.busy.locked())
        result = self.post('analysis', kind='raw', diameter=72., positive=[])
        self.assertIsNone(result['scores'])
        self.assertEqual(set(result['metrics']), set(pc.ncc.METRICS))
        self.assertFalse(self.app.session.exists())

    def test_search_progress_is_scoped_and_preserves_final_scores(self):
        seen = []
        original = pc.ncc.Scorer.score

        def score(scorer, block, **kwargs):
            progress = self.request('/progress?run=test-1')
            self.assertIsNone(self.request('/progress?run=other-tab'))
            self.assertEqual(self.request('/progress'), [progress['done'], progress['total']])
            seen.append(progress)
            return original(scorer, block, **kwargs)

        args = dict(kind='raw', diameter=64., positive=[0], negative=[4])
        with patch('inspector_features._BATCH', 2), patch.object(pc.ncc.Scorer, 'score', score):
            cold = self.post('analysis', run='test-1', **args)
        previews = [item for item in seen if item['phase'] == 'scoring']
        self.assertEqual([(p['done'], p['total']) for p in previews], [(2, 6)])
        # Stable field order starts with input rows 1 and 2, which share a center.
        self.assertEqual(previews[0]['best'], [1, 2])
        np.testing.assert_allclose(previews[0]['bestScores'], cold['scores'][1:3], atol=1.e-6)
        self.assertEqual(seen[0]['bestScores'], [])
        self.assertEqual(seen[-1]['phase'], 'finalizing')
        self.assertIsNone(self.request('/progress?run=test-1'))
        with patch.object(self.app.images, 'crops', side_effect=AssertionError('cache miss')):
            hot = self.post('analysis', run='test-2', includeMetrics=False, **args)
            legacy = self.post('analysis', **args)
        self.assertIsNone(hot['metrics'])
        self.assertEqual(hot['scores'], cold['scores'])
        self.assertEqual(legacy, cold)
        self.assertFalse(self.app.session.exists())

    def test_preview_capped_and_ordered_across_field_batches(self):
        # Identical crop copies give exact ties at the cutoff. Fields arrive
        # out of source order and both examples occur in the first batch.
        n = 6 * 70
        src = dict(self.src, fields=np.tile(self.src['fields'], 70),
                   xy=np.tile(self.src['xy'], (70, 1)), uids=list(map(str, range(n))),
                   metrics={})
        self.app = pc.App(src, self.root)
        order = np.argsort(src['fields'], kind='stable')
        seen, streamed = {}, []
        original = pc.ncc.Scorer.score

        def score(scorer, block, **kwargs):
            p = self.request('/progress?run=cold')
            if p['phase'] == 'scoring':
                seen[p['done']] = p
            scores = original(scorer, block, **kwargs)
            if p['phase'] != 'finalizing':
                streamed.append(scores)
            return scores

        args = dict(kind='raw', diameter=72., positive=[1], negative=[5])
        with patch.object(pc.ncc.Scorer, 'score', score):
            cold = self.post('analysis', run='cold', **args)
        self.assertEqual(self.post('analysis', **args), cold)
        self.assertTrue(any(k > 120 for k in seen))
        # Provisional scores can differ by a few ULPs between block sizes.
        provisional = dict(zip(order.tolist(), np.concatenate(streamed).tolist()))
        for done, p in seen.items():
            eligible = set(order[:done].tolist()) - {1, 5}
            expected = sorted(eligible, key=lambda i: (-provisional[i], i))[:120]
            self.assertEqual(p['best'], expected)
            self.assertEqual(p['bestScores'], [provisional[i] for i in expected])

    def test_preview_updates_cached_blocks_and_breaks_ties_by_row(self):
        # Feed known scores through the warm-cache slice callback. The two
        # highest scores are examples. Later blocks must displace weaker hits.
        scores = np.repeat(np.array([-.2, -.5, -.2, .3], dtype=np.float32), 150)
        scores[4], scores[9] = .9, .7
        self.app.src['uids'] = list(map(str, range(len(scores))))
        seen = []

        def rank(desc, positive, negative, *, on_batch):
            for start in range(0, len(scores), 100):
                sl = slice(start, start + 100)
                on_batch(sl, scores[sl])
                if sl.stop < len(scores):
                    seen.append(self.request('/progress?run=warm'))
            return scores

        with patch.object(self.app.features, 'get', return_value=(None, {})), \
                patch.object(pc.ncc, 'rank', rank):
            result = self.post('analysis', run='warm', kind='raw', diameter=72.,
                               positive=[4], negative=[9])
        self.assertEqual(result['scores'], scores.tolist())
        self.assertEqual(len(seen), 5)
        for p in seen:
            eligible = set(range(p['done'])) - {4, 9}
            expected = sorted(eligible, key=lambda i: (-scores[i], i))[:120]
            self.assertEqual(p['best'], expected)
            self.assertEqual(p['bestScores'], scores[expected].tolist())
            self.assertNotIn('matches', p)
        self.assertIsNone(self.request('/progress?run=warm'))

    def test_stream_failure_clears_preview_and_resumes(self):
        args = dict(kind='raw', diameter=72., positive=[1], negative=[0], run='stream')
        with patch('inspector_features._BATCH', 2), patch.object(
                pc.ncc.Scorer, 'score', side_effect=RuntimeError('scoring failed')):
            self.post('analysis', status=400, **args)
        self.assertIsNone(self.request('/progress?run=stream'))
        self.assertFalse(self.app.busy.locked())
        with patch('inspector_features._BATCH', 2):
            resumed = self.post('analysis', **args)
        expected = pc.ncc.rank(pc.ncc.describe(self.app.images.crops(range(6), 'raw'))[0], [1], [0])
        np.testing.assert_array_equal(resumed['scores'], expected)

    def test_dry_run_ticket_pins_destination_and_exact_partition(self):
        self.post('prepare', status=400, workspace='W8')
        self.post('save', doc=self.doc)
        self.post('publish', status=400)
        self.post('prepare', status=400, workspace='invalid')
        plan = self.post('prepare', workspace='w8')
        self.assertEqual(plan['counts'], dict(accepted=4, rejected=1, undecided=1,
                                              class_full=2, class_empty=1))
        self.assertEqual(plan['micrographs'], dict(accepted=2, rejected=1, undecided=1,
                                                   class_full=2, class_empty=1))
        self.src['publish'].assert_not_called()
        result = self.post('publish', ticket=plan['ticket'], workspace='W1')
        self.assertEqual(result, {'job': 'J4'})
        workspace, rows = self.src['publish'].call_args.args
        self.assertEqual(workspace, 'W8')
        self.assertEqual({k: v.tolist() for k, v in rows.items()},
                         dict(accepted=[0, 2, 3, 5], rejected=[1], undecided=[4],
                              class_full=[0, 5], class_empty=[2]))
        self.post('publish', status=400, ticket=plan['ticket'])
        self.src['publish'].assert_called_once()
        record = json.loads(next(self.app.directory.glob('export-*.json')).read_text())
        self.assertEqual(record['job'], 'J4')
        self.assertEqual(record['review'], self.doc)
        self.assertEqual(record['revision'], 1)
        self.assertNotIn(self.app.token, pc.encode(record))

    def test_ticket_expiry_session_change_and_empty_outputs(self):
        self.post('save', doc=self.doc)
        ticket = self.post('prepare', workspace='W9')['ticket']
        with patch.object(pc.time, 'monotonic', return_value=pc.time.monotonic() + 1000):
            self.post('publish', status=400, ticket=ticket)
        ticket = self.post('prepare', workspace='W9')['ticket']
        self.post('save', doc=dict(self.doc, labels=[0]*6))
        self.post('publish', status=400, ticket=ticket)
        plan = self.post('prepare', workspace='W9')
        counts = plan['counts']
        self.assertEqual(plan['micrographs'], dict(accepted=0, rejected=0, undecided=3,
                                                   class_full=0, class_empty=0))
        self.assertEqual(counts, dict(accepted=0, rejected=0, undecided=6,
                                      class_full=0, class_empty=0))
        self.src['publish'].assert_not_called()

    def test_export_failure_consumes_ticket(self):
        self.post('save', doc=self.doc)
        self.src['publish'].side_effect = RuntimeError('Source changed')
        ticket = self.post('prepare', workspace='W1')['ticket']
        self.post('publish', status=400, ticket=ticket)
        self.post('publish', status=400, ticket=ticket)
        self.src['publish'].assert_called_once()

    def test_offline_bundle_omits_session_and_disables_writes(self):
        path = self.root / 'offline.html'
        with self.assertRaises(ValueError):
            self.app.offline(path, [72.])
        self.app = pc.App(dict(self.src, publish=None), self.root)
        self.post('save', doc=self.doc)
        self.post('prepare', status=400, workspace='W1')
        self.src['preview'].assert_not_called()
        with redirect_stdout(StringIO()):
            self.app.offline(path, [72., 72.])
        page = path.read_text()
        self.assertNotIn(self.app.token, page)
        boot = json.loads(re.search('<script type="application/json" id="data">(.*?)</script>', page)[1])
        self.assertTrue(boot['offline'])
        self.assertFalse(boot['connected'])
        self.assertIsNone(boot['token'])
        self.assertIsNone(boot['doc'])
        self.assertEqual(set(boot['banks']), {'raw/72', 'denoised/72'})
        self.assertEqual(len(boot['planes']['raw']), 3)
        self.assertTrue(boot['planes']['denoised'][0].startswith('data:image/jpeg;base64,'))


if __name__ == '__main__':
    unittest.main()
