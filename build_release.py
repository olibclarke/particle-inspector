"""Build a runnable, source-only Particle Inspector ZIP and optionally stage a clean repository."""
import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
# Never glob a working directory. It may contain credentials, cached data,
# reviews, deployment scripts or local previews with embedded micrographs.
APP = (
    'particle_inspector.py', 'inspector_bridge.py', 'inspector_class2d.py', 'inspector_features.py', 'inspector_images.py',
    'inspector_log.py', 'inspector_pixels.py', 'inspector_rank.py', 'inspector_star.py', 'inspector_relion.py', 'relion_mrc.py',
    'inspector_hub.py', 'inspector_choices.py', 'inspector_chooser.html', 'inspector_chooser.js',
    'cs_bridge.py', 'picker_login.py', 'teach_display.py', 'teach_import.py',
    'inspector.css', 'inspector.html', 'inspector.js', 'inspector_rank.js', 'inspector_plots.js',
    'inspector_worker.js', 'inspector_display.js', 'inspector_cuda.py', 'inspector_cuda_prep.py',
    'inspector_overlays.js', 'inspector_wire.js', 'inspector_wire.py', 'inspector_thumbs.js',
    'requirements.txt', 'LICENSE', 'NOTICE', 'GUIDE.md',
)
REPOSITORY = APP + (
    'README.md', 'build_release.py', '.gitignore', '.github/workflows/test.yml',
    'test_app.py', 'test_class2d.py', 'check_class2d.py', 'check_export.py',
    'test_choices.py', 'test_hub.py', 'check_chooser.py',
    'test_cuda.py', 'test_cuda_prep.py', 'check_worker.py', 'check_display.py', 'check_combinations.py',
    'test_unusable.py', 'check_unusable.py',
    'test_inspector_bridge.py', 'test_inspector_features.py',
    'test_inspector_images.py', 'test_inspector_rank.py', 'test_inspector_relion.py',
    'test_inspector_star.py', 'test_offline_rank.py', 'test_relion_mrc.py', 'test_release.py',
    'test_decisions.py', 'test_wire.py', 'test_parallel.py', 'check_thumbs.py', 'check_decisions.py',
    'check_live_gallery.py', 'check_recenter.py', 'check_plots.py', 'check_relion.py',
    'check_overlays.py', 'check_sources.py', 'docs/similarity.webp', 'docs/similarity-still.webp',
    'docs/ranges.webp', 'docs/ranges-still.webp',
)
ENTRY = '''"""Extract source alongside its static assets in a temporary private directory."""
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

with TemporaryDirectory(prefix='particle-inspector-') as tmp:
    with ZipFile(Path(sys.argv[0]).resolve()) as archive:
        archive.extractall(tmp)
    app = Path(tmp) / 'particle-inspector'
    sys.path.insert(0, str(app))
    runpy.run_path(str(app / 'particle_inspector.py'), run_name='__main__')
'''


def contents(name):
    path = HERE / name
    if path.resolve() != path or not path.is_file():
        raise ValueError(f'Missing release file or unexpected symlink: {name}')
    return path.read_bytes()


def build(output):
    """Write reproducible source archives and replace an older build only on success."""
    output = Path(output)
    if output.suffix.lower() != '.zip':
        raise ValueError('Choose a .zip output path.')
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(dir=output.parent, delete=False)
    path = Path(tmp.name)
    try:
        with tmp, ZipFile(tmp, 'w') as archive:
            def add(name, data):
                entry = ZipInfo(name)
                entry.external_attr = 0o100644 << 16
                archive.writestr(entry, data, compress_type=ZIP_DEFLATED, compresslevel=8)

            add('__main__.py', ENTRY)
            for name in APP:
                add('particle-inspector/' + name, contents(name))
        with ZipFile(path) as result:
            if result.testzip() is not None:
                raise ValueError('Archive verification failed.')
        path.replace(output)
    finally:
        path.unlink(missing_ok=True)


def stage(directory):
    """Copy the public sources, docs and tests into a new folder, leaving existing checkouts alone."""
    directory = Path(directory)
    files = {name: contents(name) for name in REPOSITORY}
    directory.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'dist/Particle_Inspector.zip')
    parser.add_argument('--github-dir', type=Path, help='Stage the public repository in a new directory.')
    args = parser.parse_args()
    build(args.output)
    print(f'{args.output} ({args.output.stat().st_size:,} bytes)')
    if args.github_dir:
        stage(args.github_dir)
        print(f'Staged {len(REPOSITORY)} files under {args.github_dir}')
