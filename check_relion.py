"""Exercise RELION class filters, micrograph crops, ranking, plots and STAR download.

Run with python -B check_relion.py. Chrome is offline.
The real HTTP handler reads synthetic images and a temporary review only.
"""
import csv
from pathlib import Path
import shlex
from tempfile import TemporaryDirectory

import mrcfile
import numpy as np
from playwright.sync_api import sync_playwright

import particle_inspector as pc
from test_app import AppTests


CLASSES = [2, 7, 2, 21, 2, 7]
HEADER = """# version 30001
data_optics

loop_
_rlnOpticsGroup #1
_rlnOpticsGroupName #2
_rlnMicrographPixelSize #3
_rlnImagePixelSize #4
1 opticsGroup1 1.5 3.0
2 opticsGroup2 2.0 4.0

data_particles

loop_
_rlnImageName #1
_rlnMicrographName #2
_rlnOpticsGroup #3
_rlnCoordinateX #4
_rlnCoordinateY #5
_rlnOriginXAngst #6
_rlnOriginYAngst #7
_rlnClassNumber #8
_rlnDefocusU #9
_rlnDefocusV #10
"""


def fixture(root):
    # No extracted stack exists. Both fields have the same coordinates but
    # different sampling and opposite contrast at the particle centers.
    rng = np.random.default_rng(37)
    rows = []
    for group, pixel, indices in [(1, 1.5, [0, 1, 4]), (2, 2., [2, 3, 5])]:
        name = f'MotionCorr/job001/Grid {group}.mrc'
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        image = rng.normal(size=(216, 232)).astype(np.float32)
        for i, (x, y) in zip(indices, [(60, 60), (140, 60), (60, 140)]):
            image[y-5:y+6, x-5:x+6] = 12 if group == 1 else -12
            rows.append(f"{i+1:06d}@Extract/job002/stack.mrcs '{name}' {group} "
                        f"{x}.0000 {y}.0000 1.23456789 -0.375 {CLASSES[i]} "
                        f"{12000+i} {12400+i}\n")
        with mrcfile.new(path, data=image) as mrc:
            mrc.voxel_size = pixel
    rows.sort()
    star = root / 'particles.star'
    star.write_text(HEADER + ''.join(rows), encoding='utf-8')
    return star, rows


def tokens(text):
    # Compare every label and value independently of the app's STAR reader.
    return shlex.split(text, comments=True)


def check_classes(page):
    def included():
        return page.locator('[data-relion-class][aria-pressed="true"]').evaluate_all(
            'buttons => buttons.map(b => +b.dataset.relionClass).sort((a,b) => a-b)')

    def tile_colors():
        return page.evaluate("""() => rows.map((i,j) =>
            getComputedStyle(tiles.get(j)).getPropertyValue('--class-color').trim())""")

    assert page.locator('#relionClasses').is_visible()
    assert page.locator('#relionPanel').is_visible()
    assert included() == [2, 7, 21]
    page.check('#classColors')
    colors = tile_colors()
    assert all(colors) and len(set(colors)) == 3
    assert colors[0] == colors[2] == colors[4] and colors[1] == colors[5]
    for i, cls in enumerate(CLASSES):
        tag = page.locator(f'#tiles [data-row="{i}"] .relionTag')
        assert tag.is_visible() and tag.inner_text() == f'C{cls}'
    page.uncheck('#classColors')
    assert tile_colors() != colors
    page.check('#classColors')
    assert tile_colors() == colors
    page.click('#relionNone')
    assert included() == [] and page.evaluate('rows') == []
    page.click('[data-relion-class="21"]')
    assert included() == [21] and page.evaluate('rows') == [3]
    page.click('[data-relion-class="2"]')
    assert included() == [2, 21] and page.evaluate('rows') == [0, 2, 3, 4]
    page.click('#relionClasses')
    assert page.locator('#relionPanel').is_hidden()
    assert page.evaluate('rows') == [0, 2, 3, 4]
    page.click('#relionClasses')
    page.click('#relionAll')
    assert included() == [2, 7, 21] and page.evaluate('rows') == list(range(6))
    assert tile_colors() == colors
    assert page.evaluate('!labels.some(Boolean) && !change && !revision')


def check(page, original):
    errors = []
    page.on('pageerror', lambda exc: errors.append(str(exc)))
    page.goto('https://inspector.invalid/')
    page.wait_for_function('rows.length === 6 && tiles.size === 6')
    assert page.evaluate('!data.connected && !data.livePreview')
    check_classes(page)
    np.testing.assert_allclose(page.evaluate("meta['Nearest neighbor (Å)']"),
                               [120, 120, 160, 160, 120, 160])
    for i in (2, 0):
        page.click(f'#tiles [data-row="{i}"]')
        page.wait_for_function('i => fieldState.i === i && fieldState.img?.naturalWidth', arg=i)
        center = page.locator('#magnify img').evaluate("""async img => {
            await img.decode();
            const ctx = document.createElement('canvas').getContext('2d');
            ctx.drawImage(img,0,0,100,100);
            return ctx.getImageData(50,50,1,1).data[0];
        }""")
        assert (center > 190 if i == 0 else center < 65), center

    page.keyboard.press('p')
    page.evaluate('writing')
    page.click('#rank')
    page.wait_for_function('!busy && meta.Similarity?.length === 6')
    assert page.evaluate('meta.Similarity.every(Number.isFinite) && meta.Similarity[0] > .99')
    assert page.evaluate("meta['Neighbors within 1 diameter'].every(Number.isInteger)")
    page.select_option('#sort', 'Signal offset (% D)')
    page.wait_for_function("!busy && radialKey===statsKey() && sortKey==='Signal offset (% D)'")
    assert page.evaluate("rows.every((i,j)=>!j||val(sortKey,i)<=val(sortKey,rows[j-1]))")
    page.click('#plots')
    page.select_option('#plotX', 'Gradient coherence')
    page.click('#scatter')
    page.select_option('#plotY', 'Outer signal fraction')
    page.wait_for_function("!!plots.frame && !!plots.y")
    assert page.evaluate("plots.y.min>=0 && plots.y.max<=1 && plots.x.min>=0 && plots.x.max<=1")
    page.click('#histogram')
    page.click('#plotClose')
    # An edited center belongs to the review. Its source coordinate and
    # alignment shift must still match the extracted stack in the STAR.
    page.click('#tiles [data-row="2"]')
    crop = page.locator('#magnify img')
    crop.evaluate('img => img.decode()')
    crop.click(position={'x': 40, 'y': 30})
    page.evaluate('writing')
    assert page.evaluate('!!centers[2] && centerKey !== scoredCenters')
    page.select_option('#sort', 'rlnDefocusU')
    page.click('[data-relion-class="7"]')
    assert page.evaluate('rows') == [4, 3, 2, 0]
    page.click('#plots')
    page.select_option('#plotX', 'rlnClassNumber')
    page.wait_for_function('plots.frame && plots.x.min === 2 && plots.x.max === 21')
    assert page.evaluate('Array.from(plots.x.counts).reduce((a,b)=>a+b,0)') == 4
    # Class 7 lies inside the plot range but is excluded by the class filter.
    page.fill('#plotXMin', '2')
    page.fill('#plotXMax', '7')
    page.click('#plotApply')
    page.wait_for_function('rows.length === 3')
    assert page.evaluate('rows') == [4, 2, 0]
    page.click('[data-relion-class="7"]')
    assert page.evaluate('rows') == [5, 4, 2, 1, 0]
    page.click('[data-relion-class="7"]')
    assert page.evaluate('rows') == [4, 2, 0]
    page.click('#plotSelect')
    assert page.evaluate('chosen.size === 3')
    page.click('#tiles [data-row="4"]', modifiers=['ControlOrMeta'])
    assert page.evaluate('[...chosen]') == [2, 0]
    assert page.evaluate('!labels.some(Boolean)')

    page.click('#export')
    assert not page.get_by_role('button', name='Preview job').count()
    page.check('.exportMetrics input')
    with page.expect_download() as event:
        page.get_by_role('button', name='Decisions CSV').click()
    with event.value.path().open(encoding='utf-8') as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 6 and 'Similarity' not in rows[0]
    for key in ('Neighbors within 1 diameter', 'Gradient coherence', 'Outer signal fraction',
                'Signal offset (% D)', 'Peak contrast (σ)'):
        expected = page.evaluate('key => data.uids.map((_, i)=>val(key,i))', key)
        np.testing.assert_allclose([float(row[key]) for row in rows], expected)
    with page.expect_download() as event:
        page.click('#starSelected')
    result = event.value
    assert result.suggested_filename.endswith('.star')
    assert tokens(result.path().read_text(encoding='utf-8-sig')) == tokens(
        HEADER + original[0] + original[2])
    page.click('#close')
    page.click('#deselect')
    page.click('#export')
    assert page.locator('#starSelected').is_disabled()
    assert not errors, errors


def main():
    pc.imports()
    from inspector_relion import open_relion

    server = AppTests()

    with TemporaryDirectory() as directory, sync_playwright() as playwright:
        root = Path(directory)
        path, original = fixture(root)
        source = open_relion(path, diameter=60, project_dir=root)
        server.app = pc.App(source, root / 'reviews')
        browser = playwright.chromium.launch(channel='chrome', args=['--disable-background-networking'])
        context = browser.new_context(offline=True, service_workers='block',
                                      viewport={'width': 1440, 'height': 980})
        context.route('**/*', server.browser_request)
        page = context.new_page()
        page.set_default_timeout(8000)
        check(page, original)
        browser.close()
        assert path.read_text(encoding='utf-8') == HEADER + ''.join(original)
    print('RELION classes, colors, crops, geometry, ranking, filtered selection and STAR export passed.')


if __name__ == '__main__':
    main()
