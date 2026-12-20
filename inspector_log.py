"""Bounded visual record of the exported picks for a CryoSPARC External job."""
from io import BytesIO
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from inspector_images import _crop
from teach_display import lowpass, render, standardize


_COLORS = dict(selected='#ffdc51', accepted='#79e6b6', rejected='#ff9ba9', undecided='#b9d9eb')
_BG, _PANEL, _INK, _MUTED = '#08111e', '#111f30', '#eef6ff', '#afc3d8'


def _samples(fields, groups, exposures):
    """Balance up to three panels across primary groups, without counting classes twice."""
    candidates = {k: exposures['micrographs_' + k] for k in _COLORS if k in groups and len(groups[k])}
    quota = {k: 1 for k in candidates}
    while sum(quota.values()) < 3:
        available = [k for k, indices in candidates.items() if len(indices) > quota[k]]
        if not available:
            break
        quota[max(available, key=lambda k: len(candidates[k]) / quota[k])] += 1
    for name, indices in candidates.items():
        rows = groups[name]
        keys = fields[rows]
        n = quota[name]
        for i in range(n):
            field = int(indices[(2*i+1) * len(indices) // (2*n)])
            members = rows[keys == field]
            count = min(4, len(members))
            picks = members[np.linspace(0, len(members)-1, count, dtype=np.intp)]
            yield name, field, picks, len(members)


def _font(size):
    try:
        return ImageFont.truetype('DejaVuSans.ttf', size)
    except OSError:
        # Pillow 10.1+ ships a scalable fallback for headless hosts.
        try:
            return ImageFont.load_default(size=size)
        except TypeError:
            return ImageFont.load_default()


def _pixels(plane, contrast):
    with Image.open(BytesIO(render(plane, contrast))) as image:
        return image.convert('RGB')


def _display(read, field, pixel, denoised):
    if denoised:
        try:
            return standardize(read(field, 'denoised')), 'Denoised'
        except Exception:
            pass  # A missing denoised image can still have a valid original.
    resolution = max(2 * pixel, 20.)
    original = lowpass(read(field, 'raw'), pixel, resolution)
    return standardize(original), f'Original, {resolution:g} Å low-pass'


def _panel(snap, name, field, picks, total, plane, kind, diameter):
    image = snap.images[field]
    pixel = image['psize_A']
    color = _COLORS[name]
    panel = Image.new('RGB', (1480, 392), _PANEL)
    draw = ImageDraw.Draw(panel)
    label, number = _font(22), _font(18)
    draw.text((16, 10), f'{name.upper()}    M{field+1}    ·    {len(picks)} of {total:,} picks',
              font=label, fill=color)
    draw.text((514, 10), f"{kind}    ·    Micrograph UID {image['uid']}", font=label, fill=_MUTED)
    h, w = plane.shape
    scale = min(480 / w, 328 / h)
    width, height = round(w * scale), round(h * scale)
    left, top = 16 + (480-width)//2, 48 + (328-height)//2
    overview = Image.fromarray(plane).resize((width, height), Image.Resampling.LANCZOS)
    panel.paste(_pixels(np.asarray(overview), 1.6), (left, top))
    # The bar is in the margin below the crops, so it cannot hide a pick.
    side = 224
    for i, row in enumerate(picks):
        x, y = snap.xy[row]
        cx, cy = left + (x+.5)*width/w - .5, top + (y+.5)*height/h - .5
        radius = max(5, diameter*scale/(2*pixel))
        draw.ellipse((cx-radius, cy-radius, cx+radius, cy+radius), outline=color, width=3)
        nx = min(left+width-12, max(left+12, cx+radius))
        ny = min(top+height-12, max(top+12, cy-radius))
        draw.ellipse((nx-12, ny-12, nx+12, ny+12), fill=_BG)
        draw.text((nx, ny), str(i+1), anchor='mm', fill=color, font=number)
        tile = _crop(plane, (x, y), 1.5*diameter/pixel, side, True)
        tx = 514 + i*242
        panel.paste(_pixels(tile, 1.3), (tx, 82))
        draw.text((tx, 320), f'{i+1}    #{row+1:,}', font=label, fill=color)
    unit = 10 ** math.floor(math.log10(diameter / 2))
    length = max(v*unit for v in (1, 2, 5) if v*unit <= diameter/2)
    bar = length * side / (1.5*diameter)
    draw.line((514, 365, 514+bar, 365), fill=_INK, width=4)
    draw.text((525+bar, 365), f'{length:g} Å in crops', font=number, anchor='lm', fill=_MUTED)
    return panel


def _png(image):
    stream = BytesIO()
    image.save(stream, 'PNG')
    stream.seek(0)
    return stream


def log_examples(job, snap, groups, exposures, read, diameter, alignment):
    """Attach the large event image and a separate tile. Never read a particle stack."""
    panels = []
    for name, field, picks, total in _samples(snap.fields, groups, exposures):
        try:
            plane, kind = _display(read, field, snap.images[field]['psize_A'], 'denoised' in snap.sources)
            panels.append(_panel(snap, name, field, picks, total, plane, kind, diameter))
        except Exception as exc:
            job.log(f'Skipped visual sample for {name} on M{field+1} ({type(exc).__name__}).')
    if not panels:
        job.log('No sample images available for the visual record.')
        return
    sheet = Image.new('RGB', (1512, 78 + 408*len(panels)), _BG)
    draw = ImageDraw.Draw(sheet)
    draw.text((20, 19), f"Particle Inspector    ·    {snap.endpoints['particles']}", font=_font(30), fill=_INK)
    centers = 'Stored centers' if alignment == 'stored' else f'{alignment} shifts'
    draw.text((1492, 36), f'{centers}    ·    {1.5*diameter:g} Å crops    ·    # review row',
              anchor='rm', font=_font(22), fill=_MUTED)
    for i, panel in enumerate(panels):
        sheet.paste(panel, (16, 78+408*i))
    try:
        job.log_plot(_png(sheet), text='Exported particles and matching micrographs', formats=['png'])
    except Exception as exc:
        job.log(f'Could not attach the visual record to the event log ({type(exc).__name__}).')
    try:
        sheet.thumbnail((800, 800), Image.Resampling.LANCZOS)
        job.set_tile_image(_png(sheet))
    except Exception as exc:
        job.log(f'Could not set the job thumbnail ({type(exc).__name__}).')
