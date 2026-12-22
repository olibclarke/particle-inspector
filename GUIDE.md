# Particle Inspector guide

Use Python 3.11 or 3.12 on macOS or Linux. From the source directory, create a virtual environment and install the dependencies.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python particle_inspector.py --help
```

The runnable ZIP uses the same dependencies. Substitute `python Particle_Inspector.zip` for `python particle_inspector.py` in the commands below. Standalone ZIP users can install the base packages with `python -m pip install 'numpy>=1.26' 'scipy>=1.11' 'Pillow>=10' 'mrcfile>=1.5,<2'`.

## CryoSPARC

Install the `cryosparc-tools` release matching your v5 server's minor version. For instance, a 5.1 server uses `python -m pip install 'cryosparc-tools~=5.1.0'`. Use an existing SDK session or add `--login` to sign in through the official CLI. An explicit `--instance-info PATH` or an existing `~/instance_info.json` supplies connection settings instead. Keep credentials out of the repository.

### Choose jobs in the browser

Launch without job IDs to start in the chooser. Use the command for your download.

```sh
# Source checkout
python particle_inspector.py --open

# Runnable ZIP
python Particle_Inspector.zip --open
```

1. Search for a project by name or ID. If the list is unavailable, enter the ID directly.
2. Enter job IDs, paste CryoSPARC job links or specify outputs such as `J12:particles`. Supply particles and aligned micrographs from the same project. You can add a separate denoising job or a particle metrics job.
3. Enter the particle diameter in Å. Choose the starting coordinates and optionally limit the number of occupied micrographs. Leave the limit blank to review the full set. **Read-only in CryoSPARC** disables job creation while keeping local edits and downloads available. Launch with `--read-only` to enforce this for every review.
4. Click **Check sources** to inspect completed jobs and compatible output counts. These counts cover the source outputs before any micrograph limit. Choose among matching outputs and click **Open review** to load the data.

Use **Open review** in any CryoSPARC gallery to open the chooser in a new tab. The original gallery keeps its URL and decisions. To review the same particles independently, give the second review a different name. A new named review starts with a copy of the default review's saved decisions, if any. Subsequent edits stay separate.

**Active reviews** lists the reviews on this server. **Resume** reopens a gallery. Closing a browser tab leaves its background workers running. Once edits are saved, use **Close** in this list to release a review for all tabs. A job launched directly stays available until the server stops. After a restart, reopen the same dataset and review name to restore saved decisions.

### Open jobs directly

Supply the project, particle job, aligned micrograph job and diameter to go straight to the gallery. Add `--choose` to prefill the chooser instead.

```sh
python particle_inspector.py P1 J12:particles J3:exposures \
  --diameter 180 --denoised J4:exposures --preview-fields 32 --open
```

From a direct launch, **Open review** starts a fresh form with the project preselected. You can switch projects. Enter new jobs, diameter and any micrograph limit for the new review. The initial job's overlays and image settings stay with it. A launch with `--read-only` keeps every review on that server read-only in CryoSPARC.

Replace the IDs with completed jobs from one project. The exposure output must contain the aligned micrographs. Omit `--denoised` if you have no separate denoising job. You can supply job IDs alone and choose among compatible outputs in the terminal. Use `--project-dir` for a different local mount of the project. Otherwise the app can fetch missing project files via CryoSPARC.

- `--preview-fields N` limits the review and export to all picks on the first N matching, occupied fields. The app reads metadata across the particle output but loads fewer columns on startup. Add `--read-only` to prevent CryoSPARC job creation in limited or full reviews.
- `--metrics J20:particles` joins scalar scores by particle UID. This can include scores calculated by a separate particle analysis job. Unmatched values remain blank.
- `--alignment 2D` or `--alignment 3D` sets the starting coordinates. **Centers** lets you switch among available views. A shifted view subtracts that alignment's shift times its own pixel size from stored coordinates. Use **Raw coordinates** if the shifts were already incorporated. A manual edit takes priority until you reset it.
- **Overlays** adds picks from another job on shared micrographs. Each comparison has its own visibility, color and coordinates. Dashed circles mark comparisons. Counts refer to shared fields, without matching individual picks. Only the primary particles enter scoring, edits and export. Repeat `--overlay J15:particles` with different jobs to preload comparisons.

### Assigned 2D class

Select a particle to see its assigned class average alongside the crop. Click the average to enlarge both images. **Display → 2D class** hides or restores the comparison. The class ID comes from CryoSPARC. The percentage is the reported posterior for the assigned class, when available. A single stored posterior cannot establish which class has the highest marginal probability.

Inspector follows the particle alignment back to a matching stack, including selected classes with nonconsecutive IDs. If the source is ambiguous or the pose is missing, Inspector omits the comparison. The class appears at the same physical scale as the crop, with contrast inverted for dark particles. Its rotation uses the stored 2D pose. Its center is the stored position minus the 2D shift at the alignment pixel size. Changing the crop, coordinate mode or manual center keeps the two views registered. The reference image has no effect on scoring or decisions.

### Remote access

Run the app on the machine with access to the data. Omit `--open` there. On a private workstation, forward the default port with `ssh -N -L 18894:127.0.0.1:18894 user@host` and open [the local address](http://127.0.0.1:18894/). The app has no user login of its own. A loopback port can be reached by other accounts on the same host.

On a shared server, use a private Unix socket. Start the chooser in the remote terminal. To open a job directly, add the project, particle job, micrograph job and diameter as above.

```sh
mkdir -p -m 700 "$HOME/.particle-inspector"
python particle_inspector.py --socket "$HOME/.particle-inspector/review.sock" --port 18894
```

From the client, run `ssh -N -L 127.0.0.1:18894:/home/user/.particle-inspector/review.sock user@host`, substituting the actual absolute socket path and account. The local port must match `--port`. Keep the server and tunnel open until you finish.

## RELION

```sh
python particle_inspector.py --star Select/job012/particles.star \
  --project-dir . --diameter 180 --open
```

Use an ordinary legacy particle loop or a `data_particles` block with `data_optics`. The required columns are `_rlnMicrographName`, `_rlnCoordinateX` and `_rlnCoordinateY`. Each micrograph must be readable as a single-plane MRC or MRCS. Multiline STAR values are unsupported. Relative micrograph paths are usually relative to the RELION project root.

Inspector reads micrograph sampling from the metadata, including original pixel size times binning, then checks the MRC header and legacy detector metadata if needed. `--micrograph-pixel-size 1.25` overrides **all fields** in Å/px. Use micrograph sampling here, which can differ from extracted particle sampling.

Stored X/Y coordinates are the default. `--apply-origins` subtracts the RELION X/Y origins for review. Legacy pixel origins require the extracted image sampling. Avoid applying shifts twice.

If `_rlnClassNumber` is present, open **Classes**. Shift-click to isolate a class and click other classes to include them. Class colors link the gallery, enlarged crop and micrograph. The yellow highlight marks the selection. **Assign review class** assigns your own decision independently.

## Review and search

| Action | Control |
| --- | --- |
| Select, extend, toggle | Click, Shift-click, ⌘/Ctrl-click |
| Move or extend selection | Arrow keys, Shift + arrows |
| Select filtered particles | ⌘/Ctrl + A or enter first and last ranks |
| Add examples or counterexamples | P or N |
| Rank particles | **Find similar** or Enter from the gallery |
| Accept, reject, undecided | A, X, U |
| Undo or redo | ⌘/Ctrl + Z or ⌘/Ctrl + Shift + Z |
| Inspect a field | Double-click a tile, drag the background to pan, scroll to zoom, H to toggle picks |
| Compare original and denoised | Hold Space in the gallery |
| Move one pick | Click the enlarged crop or drag the pick on the micrograph. Escape cancels a drag |

Examples teach the search what to retrieve. For example, to isolate overlaps, mark overlaps with P and well-separated particles with N. Inspect both sides of a possible cutoff before making a decision. A review class counts as an acceptance. Bulk decisions show a sample for confirmation.

During a longer search, the gallery updates with up to 120 top hits so far, excluding the examples. **Hold order** keeps that group in place while scoring continues. Changes to the examples affect the next search. The completed ranking includes the examples unless you hide them under **Filter**.

**Find similar** has two independent image selectors. **Similarity** uses denoised micrographs when available and otherwise uses originals. **Statistics** defaults to originals for all eight image measurements. Both use the same diameter and particle centers. Changing **Statistics** updates active plots, sorting and filters while keeping the NCC scores. Rerun **Find similar** after changing the similarity source, diameter, centers or examples.

**Display** keeps separate contrast and Gaussian low-pass settings for **Original** and **Denoised** while the tab is open. Switch sources or hold Space in the gallery to compare. **Tile** and **Crop** stay linked. **Reset** restores the shared sizes and the active source’s contrast and low-pass. Display changes leave similarity scores and measurements unchanged.

During a slider drag, **Preview** indicates an approximate WebGL 2 rendering of the images already in the browser. A sharper setting may need fresh pixels. **On release** means the browser will wait for the server. After you release or pause, Inspector replaces the preview with images calculated from the source. Wait for **Updating…** to clear before comparing fine details.

## Unavailable images

When an entire micrograph is constant, varies only within float32 rounding error or contains NaN or infinity, Inspector flags that image and continues with the remaining fields. Expand the warning under **Find similar** for counts, reasons and example micrographs. A flat crop on an otherwise usable image stays in the search.

Original and denoised images are checked separately. Switch the display, **Similarity** or **Statistics** to the usable source as needed. Remove unavailable examples before searching that source. Affected scores or measurements sort last, stay out of plots and appear blank in CSV. All particle rows, decisions and center edits are retained.

Missing files, truncated stacks and inconsistent geometry stop the affected calculation. Restore access and choose **Retry** for a temporary read error. If a CryoSPARC job was rerun or a RELION file was replaced, reopen the inputs. The chooser checks job outputs again when opening a review. STAR export checks the micrographs used by the selected particles.

## Measurements

Open **Plots** while statistics are running and choose an image measurement such as **Background SD**. The plot fills in as batches arrive. Try **Peak contrast (σ)** on the second axis to see how the two measurements vary together. The count distinguishes particles still pending from measured particles with missing values. Early results come from the first micrographs processed and may differ from the full dataset.

Click the first histogram bar and **Shift-click** the last to filter the gallery. Both bars are included. Shift-click again to move the endpoint, or click without Shift to start a new range. You can also drag across bars or box a region in **X–Y scatter**.

Your numeric bounds stay fixed as the axes rescale. Newly measured particles inside the bounds join the gallery automatically. **Select matches** selects the current matches, including offscreen rows. Later arrivals stay unselected until you select them. To select the entire range, click **Select matches** once the pending count disappears.

Closing the plot retains its range. **Clear range** removes just that restriction. Manually entered bounds are inclusive. Histogram bins include their left edge and the last bin includes its right edge.

Density and Pearson correlation use finite pairs in the current tab and filters before the plot range is applied. A dense cell can represent many particles. Click to inspect a nearby particle. Missing values sort last.

Inspector lists source metadata only when at least two distinct finite values occur across the loaded particles. Narrowing a selection leaves that list unchanged. Original STAR rows and CryoSPARC particle metadata are preserved on export.

Geometry uses the primary picks on each micrograph, including hidden or rejected picks. Changing coordinates refreshes the affected geometry. **Neighbors within 1 diameter** counts other picks within the **input** diameter, including coincident picks. The radius stays fixed when tuning the scoring diameter.

Image measurements use a 96 × 96 crop spanning 1.5 scoring diameters. D below means the **scoring** diameter. The first three differences use the input polarity, so reversing contrast reverses their signs.

| Measurement | How to read it |
| --- | --- |
| Interior, shell and background differences | Differences between mean intensities in radial bands of 0–0.30 D, 0.38–0.50 D and 0.57–0.70 D, divided by background SD. Positive means the first region is brighter. |
| Background SD | Variation in the outer annulus in input intensity units. High values can indicate neighbors or uneven background. |
| Signal offset (% D) | Distance from the pick to the centroid of absolute contrast, as a percentage of D. A large offset suggests an asymmetric crop. Inspect before recentering. |
| Outer signal fraction | Fraction of absolute contrast at radii 0.50–0.70 D. Larger values mean more signal lies outside the nominal particle. |
| Gradient coherence | Directional agreement of image gradients, from 0 to 1. High values can indicate a straight edge or an elongated particle. |
| Peak contrast (σ) | Largest absolute departure from the local background mean in smoothed background SD units. A high value can indicate a compact feature or unusually quiet background. |

The last four metrics reuse the Gaussian-smoothed search image sampled on a 32 × 32 grid. They use a disk of radius 0.70 D and a 0.57–0.70 D background annulus. Absolute contrast is the magnitude of the deviation from the annular mean. The SD denominators have a floor of 10% of the corresponding overall SD. Uniform crops return zero. Off-image pixels are filled with the in-field mean during scoring. Check **Edge distance (Å)**, compare similar views and inspect the micrograph before treating an outlier as contamination. No metric automatically rejects particles.

Rotational normalized cross-correlation (NCC) searches 64 angles without translation. A regularized fit combines up to 64 examples and counterexamples. Similarity gives a relative ordering and can fall outside 0–1.

## Saving and exporting

The app autosaves decisions, classes, examples, scoring settings and manual centers on the host running Python. New datasets use `~/.particle-inspector`. Reopen the same inputs and launch settings to resume. `--review-name NAME` creates an independent review initialized from the default one, if present. Undo history, plot filters and temporary coordinate switches belong to the tab.

**Upgrading an existing review.** Inspector rebuilds older descriptors once to record image availability. Existing decisions and center edits remain in place. If a dataset already has a folder in `~/.particle-curator`, Inspector reuses that folder. If the dataset exists in both locations, `~/.particle-inspector` takes priority. An explicit `--data PATH` always takes precedence. Keep review folders private.

- **Session JSON** backs up a review for the identical source rows. **Decisions CSV** lists all rows in input order with loaded metrics. Check **Include image measurements in CSV** to compute and include all eight image measurements, even if you have not run a search. Import long UIDs as text in spreadsheets. After center edits, `review_dx_A` and `review_dy_A` measure shifts from the launch coordinates, positive right and down. Stale similarity values are omitted.
- **Selected STAR** writes the selected rows in input order with original metadata, coordinates, image references and optics. To export all accepted rows, clear filters, open **Accepted** and select all.

Use the session or CSV for manual center edits. The app performs no re-extraction.

### CryoSPARC External jobs

Open **Export** and choose an output mode.

- **Reviewed groups** partitions every loaded particle into accepted, rejected or undecided, regardless of filters. Named review classes are additional subsets of accepted particles.
- **Selected particles** writes highlighted picks to `selected` in original row order, regardless of decision. For a plot range, click **Select matches** first. Merely filtering the gallery does not select the matching rows.

Each particle output has a matching exposure output, such as `selected` and `micrographs_selected` or `accepted` and `micrographs_accepted`. Connect the matching pair downstream. Each referenced micrograph appears once per group in the order of the aligned input. A micrograph can belong to multiple groups. Empty groups have empty micrograph outputs.

Inspector matches particles to exposures by `location/micrograph_uid`. It preserves the original image references and exposure metadata, including CTF and motion when available. If you supplied a separate denoised source, its matching denoised images are linked in the same output. No image files are copied.

For either mode, a limited review excludes particles on all other micrographs, even from the undecided group. Enter the destination workspace, choose **Preview job**, then check the scope and counts. Only **Create job** writes to CryoSPARC. To prevent job creation, launch with `--read-only`.

**Visual record.** The job log shows up to three micrographs with numbered markers beside their matching crops. Inspector samples up to four picks per panel from the exported selection or from each nonempty decision group. Review classes are already represented in accepted. The job tile shows a smaller copy.

The images use the launch centers and a crop width of 1.5 times the launch diameter. The labels identify the micrograph UID, the source image type and the particle number in the review. Inspector uses denoised images when available and low-pass filters originals for display otherwise. A missing image or failed preview upload generates a log warning and leaves the exported data intact.

Inspector checks the sources again, reloads any omitted particle metadata, matches the original rows by UID and verifies the outputs after creation. Stack references, original coordinates and other particle metadata pass through. If an export reports an error, check the workspace before retrying. Job creation has been tested with simulated controllers only.

## Troubleshooting

- **No crops**. Confirm the micrograph paths are readable on the host running Python. Pass `--project-dir` to resolve a relocated project. If coordinates look shifted, check pixel sampling and whether alignment shifts were already applied.
- **Another server edited this review**. Download **Session JSON** first. Reopen the inputs in one server or launch a new review name. Import the JSON only if you intend to replace that review.
- **Port in use**. A local launch with `--port 0 --open` selects a free port.

## Performance and checks

**Background preparation.** Inspector prepares similarity descriptors first, then starts the eight image statistics automatically. If both selectors use the same micrographs, one pass prepares both. The progress bars under **Find similar** show which source is being read and how many particles are ready. **Pause** and **Resume** control the background work.

**Exploring a partial review.** You can sort, filter and plot while measurements arrive. Sorting by an image statistic keeps pending and missing values last in either direction. A histogram of source metadata can still show the whole gallery. A numeric filter or plot range includes only measured matches and updates as new ones arrive. **Select matches** keeps the particles selected at that moment. Click it again to include later matches. If preparation is paused, use **Resume** to continue. Exporting a CSV with image measurements requests the complete set, even while paused.

Run Python close to the micrographs. Reading full-size originals can take several minutes on large stacks. Inspector caches about 106 MB per 100,000 particles per image source, diameter and coordinate mode. **Retry** resumes a failed pass without discarding a completed one.

**Startup options.** For a new review, set `--score-on` and `--stats-on` independently to `raw` or `denoised`. Saved choices take priority. Older reviews keep their similarity source and start with original-image statistics. Use `--no-precompute` to start paused. Sorting, filtering and plotting use the available values. **Find similar** and CSV exports with measurements can still compute missing data while paused.

**CPU workers.** The server starts with **4 workers**. Choose **8 workers** beside **Find similar** or add `--workers 8` at launch if the machine has spare cores and memory. Changes take effect as batches finish and apply to every tab on that server until it stops. Switching preserves the current progress, existing descriptors and review decisions. Extra workers help most when preparing denoised images. Original micrographs have a separate limit of two simultaneous reads. Gallery requests take priority over queued descriptor reads.

**Gallery.** Each request carries up to 16 thumbnails. Visible crops take priority. After scrolling settles, Inspector fetches up to two more rows in the direction of travel. Each tab keeps recent thumbnails (up to 96 MiB or 8,192 PNGs) and micrographs (up to 192 MiB or 96 decoded images). Reloading clears these caches. The server caches raw planes, filtered views and PNGs with a combined limit of 576 MiB, or 832 MiB for limited or read-only CryoSPARC reviews. It reserves a separate cache of up to 64 MiB for class averages. These limits apply to cached image data only.

**Transfers.** Large numeric columns, coordinates and similarity scores travel in binary. The browser sends edits by source row, so sorting and filtering do not change their meaning. A contiguous selection can use a single range. For scattered edits the browser can send a bitmap and a decision byte per changed particle. The server still writes a complete review atomically after each save. Session JSON and CSV exports retain their usual formats.

**Large reviews.** At 100,000 particles, the browser starts using a Web Worker for plots, filtering and sorting. The current gallery remains interactive while the next result is calculated. Large selections use a compact mask keyed by source row. If workers are unavailable, the same calculations run on the main browser thread.

### Optional NVIDIA acceleration

Search runs on the CPU by default. On Linux, use a GPU designated for interactive work. This option does **not** reserve a scheduler slot. Check which GPU you can use with your administrator before enabling it on a shared server.

Use a Python environment with a driver-compatible CuPy installation and CUDA compiler (NVRTC or `nvcc`). Find the physical PCI bus ID with `nvidia-smi --query-gpu=pci.bus_id,name --format=csv`. Substitute the designated ID in this example. These flags work with the chooser and direct launches.

```sh
python particle_inspector.py --cuda-device 0000:01:00.0 --cuda-prep
```

- **`--cuda-device`** enables batched rotational NCC on cached descriptors. Under 16,384 particles the CPU handles the search. Up to 262,143 particles the CPU also handles a first search while the helper starts. Both paths evaluate 64 rotations. Rounding can change the order of nearly tied hits.
- **`--cuda-prep`** also offloads eligible crop filtering and resampling, plus binning of compatible half-precision CryoSPARC originals. The CPU still computes the descriptors and measurements. Benefits depend on image size, storage speed and file caching.
- Only one Inspector helper per GPU can run at a time on the host. It processes one batch at a time, with up to 8,192 candidates and 65,536 candidate–example pairs, or 16 MiB of image input. Its CuPy allocation pool is capped at 128 MiB. The CUDA context consumes additional memory. The helper exits after 10 idle seconds.
- The helper checks the device UUID, available memory, temperature and utilization. It needs at least 4 GiB and 25% free, a temperature below 78 °C and utilization below 25% at each telemetry check. Missing telemetry, contention, an incompatible device mask or a failed batch sends work back to the CPU. If `CUDA_VISIBLE_DEVICES` is set, it must contain just the designated GPU's full UUID.

Open `health` relative to the review URL to check the `cuda` counters for scored particles, prepared crops and binned fields. An idle helper shows `active: false`. Browser previews and workers work independently of server acceleration.

### Tests

To exercise the designated device from a source checkout, run `python test_cuda_prep.py --cuda-device 0000:01:00.0` with its actual bus ID. This compares small generated images, descriptors, measurements and scores with the CPU results. The hardware check reports a failure if the helper falls back to CPU.

Run `python -m unittest discover` from the source directory. Node.js enables the JavaScript scoring and binary format checks. For browser checks, install Google Chrome and `python -m pip install playwright`, then run the `check_*.py` scripts from the public source. They use generated fixtures without a CryoSPARC account. `python build_release.py` writes `dist/Particle_Inspector.zip`.
