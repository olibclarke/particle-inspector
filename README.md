# Particle Inspector

Review cryo-EM picks from **CryoSPARC** or a **RELION STAR file** in your browser. Find particles that look like an example, inspect them on their micrographs and export a subset. Inspector reads crops directly from micrographs, so you can start before extracting a particle stack.

[Get started](#get-started) · [Download the runnable ZIP](https://github.com/olibclarke/particle-inspector/releases/latest/download/Particle_Inspector.zip) · [User guide](GUIDE.md)

## Find similar particles

Select a particle and press **P** to mark it as an example. Mark unwanted lookalikes with **N**, then press **Enter**. Inspector compares crops across 64 rotations and shows the best matches as it searches. Double-click a hit to see it on its micrograph.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/similarity-still.webp">
  <img src="docs/similarity.webp" width="100%" alt="The reviewer marks one example, ranks 3,069 picks by similarity and checks a match on its micrograph before accepting it.">
</picture>

## Compare images

Hold **Space** in the gallery to switch between original and denoised images. In **Display**, adjust contrast and Gaussian low-pass separately for each source. Tile size and crop width stay linked, so you can compare the same region at the same scale.

For CryoSPARC particles with a linked [2D classification](GUIDE.md#assigned-2d-class), select a particle to see its assigned class average rotated into the particle frame. Click the average to enlarge both images. Use **Centers** to check alignment shifts or **Overlays** to compare picking methods.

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

Using the runnable ZIP instead? Leave it zipped, [install the dependencies](GUIDE.md#particle-inspector-guide) and replace `python particle_inspector.py` with `python Particle_Inspector.zip` below.

### CryoSPARC

Install `cryosparc-tools` matching your server’s v5 minor version. This example uses 5.1. Replace the project, particle output, aligned exposures and particle diameter in Å with your own. Add `--login` to [sign in](GUIDE.md#cryosparc) if needed.

```sh
python -m pip install 'cryosparc-tools~=5.1.0'
python particle_inspector.py P1 J12:particles J3:exposures \
  --diameter 180 --preview-fields 32 --open
```

This limits review **and export** to the first 32 matching micrographs with picks. Omit `--preview-fields 32` for the full dataset. **Add `--read-only` to disable job creation** in either mode. If denoised images come from a separate job, add `--denoised J4:exposures` using your own job ID.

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
- On large datasets, [run Python close to the micrographs](GUIDE.md#remote-access). Similarity uses denoised images when available. Statistics use originals by default. Change either independently in **Find similar**. Display settings leave both calculations unchanged.

### Export to CryoSPARC

In **Export**, choose **Reviewed groups** for all loaded particles or **Selected particles** for just the highlighted picks, regardless of decision. Each particle output has a matching micrograph output. Six picks from two micrographs give six rows in `selected` and two in `micrographs_selected`.

Check both counts in **Preview job**. Only **Create job** writes to CryoSPARC. The [External job](GUIDE.md#cryosparc-external-jobs) log and thumbnail show sample crops beside numbered picks on their micrographs. Live testing covered review and export previews on 1.7 million particles. Job creation and image uploads were tested with simulated controllers only.

Keep the terminal open while reviewing. Stop the server with Ctrl+C.

[User guide](GUIDE.md) · [Remote access](GUIDE.md#remote-access) · [Keyboard shortcuts](GUIDE.md#review-and-search) · [AGPL-3.0-only](LICENSE) · [Credits](NOTICE)
