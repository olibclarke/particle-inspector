"""Transport parity and malformed-input tests. No network or project data."""
import json
from pathlib import Path
import shutil
import struct
import subprocess
import unittest
from unittest.mock import Mock

import numpy as np

import inspector_wire as wire
import particle_inspector as pc
import test_app


JS = Path(__file__).with_name('inspector_wire.js').read_text(encoding='utf8')


def attachment(settings, suffix):
    header = pc.encode(settings).encode()
    return struct.pack('<4sI', b'PC01', len(header)) + header + suffix


def header(packet):
    magic, size = struct.unpack_from('<4sI', packet)
    assert magic == b'PC01'
    return json.loads(packet[8:8+size])


@unittest.skipUnless(shutil.which('node'), 'Requires Node.js')
class BrowserCodecTests(unittest.TestCase):
    def decode(self, packet):
        script = JS + """
        const raw=require('fs').readFileSync(0);
        const buf=raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.byteLength);
        try{process.stdout.write(JSON.stringify(inspectorWire.decode(buf)))}
        catch(e){process.stdout.write(JSON.stringify({error:e.message}))}
        """
        return json.loads(subprocess.check_output(['node', '-e', script], input=packet))

    def test_mixed_arrays(self):
        ids = ['0', str(2**64-1), str(2**53+1)]
        packet = wire.encode({
            'uid': wire.ids(ids), 'other': wire.ids(['001', 'star:1']),
            'wide': wire.positions([[26000.123456, 3.00001]]),
            'xy': wire.positions([[-.5, 908.123456], [20480.99999, .000001]]),
            'Å': np.array([1, 99, np.nan, 99, np.inf, 99, -np.inf], dtype='>f4')[::2],
            'mask': np.array([True, False]), 'empty': np.array([], dtype=np.int32),
            'labels': np.array([-1, 0, 121], dtype=np.int8),
            'fields': np.array([0, 3839], dtype=np.int64),
            'overlay': np.array([[1.000000001, 4.5]], dtype='>f8'),
        })
        frame = header(packet)
        self.assertEqual(frame['labels']['$pc'][1], 'i1')
        self.assertEqual(frame['fields']['$pc'][1], 'u2')
        self.assertEqual(frame['xy']['$pc'][1], 'xy5')
        self.assertEqual(frame['wide']['$pc'][1], 'xy64')
        self.assertEqual(self.decode(packet), {
            'uid': ids, 'other': ['001', 'star:1'], 'wide': [[26000.12346, 3.00001]],
            'xy': [[-.5, 908.12346], [20480.99999, 0]], 'Å': [1, None, None, None],
            'mask': [True, False], 'empty': [], 'labels': [-1, 0, 121], 'fields': [0, 3839],
            'overlay': [[1.000000001, 4.5]],
        })

    def test_invalid_responses(self):
        for bad in (b'X', wire.encode(np.zeros(4, dtype='f4'))[:-1],
                    wire.encode({'$pc': [1, 'u1', 0]}), wire.encode({'$pc': [0, 'typo', 0]})):
            self.assertIn('error', self.decode(bad))

    def test_browser_star_request(self):
        script = JS + """
        const {Blob}=require('buffer');
        const rows=Array.from({length:256},(_,i)=>99999-i);
        const init=inspectorWire.post('star',{token:'é',rows},true);
        init.body.arrayBuffer().then(bytes=>process.stdout.write(Buffer.from(bytes)));
        """
        raw = subprocess.check_output(['node', '-e', script])
        self.assertEqual(wire.decode_request('/star', raw, 100000),
                         dict(token='é', rows=list(range(99999, 99743, -1))))


class WireHandlerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pc.imports()

    def setUp(self):
        server = test_app.AppTests()
        self.addCleanup(server.doCleanups)
        server.setUp()
        self.server, self.app = server, server.app
        self.args = dict(token=self.app.token, revision=0)

    def get(self, path, body=None):
        mime, raw = self.server.request(path, body, accept=wire.MIME, raw=True)
        self.assertEqual(mime, wire.MIME)
        return raw

    def test_bootstrap_and_compatibility(self):
        self.server.post('save', doc=self.server.doc)
        shell = self.app.metadata(defer=True)
        self.assertEqual(shell['count'], 6)
        for key in ('uids', 'fields', 'xy', 'doc'):
            self.assertIsNone(shell[key])
        self.assertEqual(self.app.metadata(True, defer=True)['uids'], self.app.src['uids'])
        boot = header(self.get('/bootstrap', self.args))
        self.assertEqual(boot['revision'], 1)
        self.assertEqual(boot['doc']['labels']['$pc'][1:], ['i1', 6])
        self.assertEqual(boot['uids']['$pc'][1:], ['uid', 6])
        self.server.request('/bootstrap', {}, status=400, accept=wire.MIME)
        self.server.request('/analysis', dict(self.args, kind='raw', diameter=72.,
                                              useSavedCenters=True), status=400, accept=wire.MIME)

    def test_numeric_responses_and_json_fallback(self):
        url = '/column?key=test%2Fa'
        self.assertEqual(self.get(url), wire.encode(self.app.metrics['test/a']))
        self.assertEqual(self.server.request(url), [.2, .9, None, 0, None, .3])
        body = dict(self.args, kind='raw', diameter=72., positive=[0])
        legacy = self.server.request('/analysis', body)
        fast = self.get('/analysis', body)
        self.assertEqual(fast, wire.encode(dict(scores=np.array(legacy['scores'], dtype='<f4'),
                                                metrics={k: np.array(v, dtype='<f4')
                                                         for k, v in legacy['metrics'].items()})))
        result = header(self.get('/analysis', dict(body, includeMetrics=False)))
        self.assertIsNone(result['metrics'])
        self.assertEqual(result['scores']['$pc'][1:], ['f4', 6])

    def test_plot_measurements_only_return_committed_rows_in_field_order(self):
        body = dict(self.args, kind='raw', diameter=72., start=0, done=6)
        empty = self.server.request('/measurements', body)
        self.assertEqual((empty['done'], empty['rows']), (0, []))
        self.assertFalse(list(self.app.directory.glob('features-*')))
        _, metrics = self.app.features.get('raw', 72.)
        expected = [1, 2, 5, 0, 3, 4]
        for limit in (2, 131072):
            self.assertEqual(self.server.request('/measurements', dict(body, limit=limit))['rows'],
                             expected[:limit])
        for limit in (False, -2, 0, 1.5, 131073):
            self.server.request('/measurements', dict(body, limit=limit), status=400)
        for start in (0, 3, 6):
            body['start'] = start
            rows = expected[start:]
            reply = self.server.request('/measurements', body)
            self.assertEqual((reply['start'], reply['done'], reply['rows']), (start, 6, rows))
            for name, values in metrics.items():
                self.assertEqual(reply['metrics'][name], values[rows].tolist())
            payload = self.get('/measurements', body)
            self.assertEqual(payload, wire.encode(dict(start=start, done=6,
                             rows=np.array(rows, dtype=np.int32),
                             metrics={name: v[rows] for name, v in metrics.items()}, paused=False)))
        self.assertEqual(self.app.rev, 0)

    def test_plot_measurement_validation_and_source_changes(self):
        body = dict(self.args, kind='raw', diameter=72., start=0)
        for key, value in [('revision', 2), ('token', 'wrong'), ('diameter', 0), ('kind', 'bad'),
                           ('alignment', 'bad'), ('start', 7), ('start', -1), ('start', True),
                           ('start', 1.5), ('centers', {'3': [-10, 50]})]:
            self.server.request('/measurements', dict(body, **{key:value}), status=400)
        _, metrics = self.app.features.get('raw', 72.)
        self.assertEqual(self.server.request('/measurements', dict(body, kind='denoised'))['done'], 0)
        self.assertEqual(self.server.request('/measurements', dict(body, diameter=48.))['done'], 0)
        moved = self.server.request('/measurements', dict(body, centers={'0': [101., 50.]}))
        at = moved['rows'].index(0)
        self.assertNotEqual(moved['metrics']['Background SD'][at], metrics['Background SD'][0])
        self.assertFalse(self.app.centers)

    def test_packed_save_and_star(self):
        patch = dict(self.args, patch=dict(identity=self.app.src['identity']))
        save = attachment(patch, b'\x21\x01\xff')
        result = self.server.request('/save', save, mime=wire.MIME, accept=wire.MIME)
        self.assertEqual(result, dict(revision=1))
        self.assertEqual(self.app.doc['labels'], [1, 0, 0, 0, 0, -1])
        self.server.request('/save', save, mime=wire.MIME, status=400)
        star = self.app.src['star'] = Mock()
        star.subset.return_value = b'data_particles\n'
        data = attachment(self.args, struct.pack('<II', 4, 2))
        self.assertEqual(self.server.request('/star', data, mime=wire.MIME), star.subset.return_value)
        star.subset.assert_called_once_with([4, 2])

    def test_invalid_requests(self):
        args = self.args
        for path, raw in (
                ('/save', b'PC01'), ('/save', attachment(args, b'\x01')),
                ('/save', attachment(dict(args, patch={'labels': []}), b'\xff')),
                ('/save', attachment(dict(args, patch={}), b'x'*8)),
                ('/save', attachment(dict(args, patch={'identity': 'abc123'}), b'\x40\x01')),
                ('/star', attachment(dict(args, rows=[1]), bytes(4))),
                ('/star', attachment(args, bytes(3))), ('/star', attachment(args, bytes(28))),
                ('/analysis', attachment(args, bytes(4)))):
            self.server.request(path, raw, mime=wire.MIME, status=400)
        self.assertEqual(self.app.rev, 0)

    def test_tiles_http(self):
        body = dict(self.args, kind='raw', lp=0, contrast=1., scale=1.5, items=[[0], [1]])
        mime, data = self.server.request('/tiles', body, raw=True)
        self.assertEqual(mime, 'application/octet-stream')
        self.assertEqual(data, self.app.images.tiles(body))
        self.server.request('/tiles', dict(body, token='other'), status=400)
        self.server.request('/tiles', dict(body, items=[[0]]*17), status=400)
        self.server.request('/tiles', dict(body, extra='x'*16384), status=400)


if __name__ == '__main__':
    unittest.main()
