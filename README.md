# Particle Inspector

**Interactive particle curation for cryo-EM.** Review picks from CryoSPARC or a RELION STAR file in your browser. Particle Inspector crops the original micrographs directly, so you can start before extracting a particle stack.

## Find similar particles

Select a particle and press **P** to mark it as an example. Mark unwanted lookalikes with **N**, then press **Enter**. The gallery ranks particles by rotational similarity. Double-click any hit to see it on its micrograph.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/similarity-still.webp">
  <img src="docs/similarity.webp" width="100%" alt="The reviewer marks one example, ranks 3,069 picks by similarity and checks a match on its micrograph before accepting it.">
</picture>

## Explore the measurements

Open **Plots** to see a histogram or compare two measurements. Click a bin and Shift-click a second bin to select a range, or draw a rectangle on the scatter plot. The gallery updates as measurements arrive. **Select matches** selects the particles in range at that moment.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/ranges-still.webp">
  <img src="docs/ranges.webp" width="100%" alt="A histogram of signal offset changes to a scatter plot against gradient coherence. Drawing a rectangle filters the gallery to the matching particles.">
</picture>

Both recordings use real cryo-EM images with identifying labels removed. See [how the measurements are calculated](GUIDE.md#measurements).

## Get started

[Download the source](https://github.com/olibclarke/particle-inspector/archive/refs/heads/main.zip) and unzip it. From the project folder on macOS or Linux, use Python 3.11 or 3.12.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

You can also [download the runnable ZIP](https://github.com/olibclarke/particle-inspector/releases/latest/download/Particle_Inspector.zip). Leave it zipped and follow the [ZIP setup instructions](GUIDE.md#particle-inspector-guide) to install its Python dependencies.

### CryoSPARC

Install `cryosparc-tools` matching your server’s v5 minor version. This example uses 5.1. Replace the project, particle output, aligned exposures and particle diameter in Å with your own.

```sh
python -m pip install 'cryosparc-tools~=5.1.0'
python particle_inspector.py P1 J12:particles J3:exposures \
  --diameter 180 --preview-fields 32 --open
```

This opens a **read-only preview** of up to 32 occupied micrographs. Omit `--preview-fields 32` for the full dataset. Use **Overlays** to compare picking methods or **Centers** to apply 2D or 3D alignment shifts.

### RELION

The STAR file needs `_rlnMicrographName`, `_rlnCoordinateX` and `_rlnCoordinateY`. Run from a machine that can read the referenced micrographs.

```sh
python particle_inspector.py --star /path/to/particles.star \
  --project-dir /path/to/relion --diameter 180 --open
```

If the file contains `_rlnClassNumber`, open **Classes** to filter and color particles by class. Use **Export → Selected STAR** to save a subset with its original metadata and optics.

## Review and save

- **A** accepts, **X** rejects and **U** returns a particle to undecided. Decisions autosave on the machine running Python.
- Recenter a pick by clicking the enlarged crop or dragging its marker. **Recentering affects review and scoring only.** STAR and CryoSPARC subsets keep the source coordinates. The decisions CSV includes center shifts.
- On large datasets, run Python close to the micrographs. Similarity uses denoised images when available. Statistics use originals by default. Change either independently in **Find similar**.

Keep the terminal open while reviewing. Stop the server with Ctrl+C. Only **Preview job → Create job** in a full CryoSPARC review creates an External job. That export path has been tested with simulated controllers only.

[User guide](GUIDE.md) · [Remote access](GUIDE.md#remote-access) · [Keyboard shortcuts](GUIDE.md#review-and-search) · [AGPL-3.0-only](LICENSE) · [Credits](NOTICE)
