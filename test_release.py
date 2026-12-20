"""Launch a fresh release ZIP outside the checkout, without opening a port."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import mrcfile
import numpy as np
from PIL import Image

import build_release


# Exercise the actual CLI and app startup. Replace only the HTTP listener.
CHOOSER_SMOKE = """
import runpy
from types import SimpleNamespace
from unittest.mock import patch

def inspect_chooser():
    hub = http.app
    assert hub.primary is None and hub.path == '/'
    page = hub.page()
    assert 'id="checkSource"' in page and 'function refreshProjects(' in page
    assert '/* CLIENT */' not in page and '/* DATA */' not in page
    with patch('cs_bridge.client') as client:
        client.return_value = (client, 'v5.1')
        client.find_projects.return_value = [SimpleNamespace(uid='P1', title='Example')]
        result = hub.post('projects', dict(token=hub.token))
        assert result == {'projects': [{'project': 'P1', 'title': 'Example'}]}

with patch('http.server.ThreadingHTTPServer') as server:
    http = server.return_value.__enter__.return_value
    http.serve_forever.side_effect = inspect_chooser
    runpy.run_path('app.zip', run_name='__main__')
    http.serve_forever.assert_called_once()
"""


SMOKE = """
from io import BytesIO
from pathlib import Path
import runpy, sys
from unittest.mock import patch
from PIL import Image

def inspect_session():
    app = http.app
    module = sys.modules[type(app).__module__]
    for name in ('inspector_relion', 'inspector_star', 'relion_mrc', 'inspector_images', 'teach_display'):
        assert Path(sys.modules[name].__file__).resolve().parent == module.HERE, name
    metadata = app.metadata()
    assert metadata['workers'] == 8
    assert app.preparation.status()['workers'] == 8
    assert metadata['starName'] == 'picks'
    assert metadata['xy'] == [[60, 64], [72, 80]]
    assert 'Particle Inspector' in module.html(metadata)
    with Image.open(BytesIO(app.images.tile(1, 'raw'))) as crop:
        low, high = crop.convert('L').getextrema()
        assert low < high
    subset = app.post('star', dict(token=app.token, rows=[1]))
    assert subset.splitlines()[-1] == b'field.mrc 72 80'
    assert b'field.mrc 60 64' not in subset

with patch('http.server.ThreadingHTTPServer') as server:
    http = server.return_value.__enter__.return_value
    http.serve_forever.side_effect = inspect_session
    runpy.run_path('app.zip', run_name='__main__')
    http.serve_forever.assert_called_once()
"""


class ReleaseTests(unittest.TestCase):
    def test_readme_recordings_have_accessible_stills(self):
        root = Path(__file__).parent
        readme = (root / 'README.md').read_text(encoding='utf-8')
        self.assertTrue(readme.startswith('# Particle Inspector\n'))
        self.assertIn('prefers-reduced-motion: reduce', readme)
        for stem in ('similarity', 'ranges'):
            motion = f'docs/{stem}.webp'
            still = f'docs/{stem}-still.webp'
            for asset in (motion, still):
                self.assertIn(asset, build_release.REPOSITORY)
                self.assertIn(asset, readme)
            with Image.open(root / motion) as clip, Image.open(root / still) as poster:
                self.assertGreater(clip.n_frames, 1)
                self.assertEqual(clip.info['loop'], 0)
                self.assertEqual(poster.n_frames, 1)
                self.assertEqual(poster.size, clip.size)
                clip.seek(clip.n_frames - 1)
                clip.load()
                poster.load()

    def test_isolated_chooser_and_relion_launch(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            archive = root / 'app.zip'
            build_release.build(archive)
            with ZipFile(archive) as bundle:
                self.assertCountEqual(bundle.namelist(), ['__main__.py'] + [
                    'particle-inspector/' + name for name in build_release.APP])
                self.assertIn(b'<title>Particle Inspector</title>',
                              bundle.read('particle-inspector/inspector.html'))
            pixels = np.arange(128**2, dtype=np.float32).reshape(128, 128)
            with mrcfile.new(root / 'field.mrc', data=pixels) as image:
                image.voxel_size = 1.25
            (root / 'picks.star').write_text(
                'data_particles\nloop_\n_rlnMicrographName\n_rlnCoordinateX\n_rlnCoordinateY\n'
                'field.mrc 60 64\nfield.mrc 72 80\n')

            def launch(*args):
                result = subprocess.run([sys.executable, '-I', '-B', *args], cwd=root,
                    env=dict(os.environ, HOME=folder, LIVE_PICKER_SOURCE=str(root / 'absent')),
                    capture_output=True, text=True, timeout=60)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                return result.stdout

            help_text = launch('app.zip', '--help')
            self.assertIn('--star', help_text)
            self.assertIn('--choose', help_text)
            self.assertIn('Particle Inspector', help_text)
            launch('-c', CHOOSER_SMOKE, '--instance-info', 'unused.json')
            launch('-c', SMOKE, '--star', 'picks.star', '--diameter', '80', '--no-precompute',
                   '--workers', '8')


if __name__ == '__main__':
    unittest.main()
