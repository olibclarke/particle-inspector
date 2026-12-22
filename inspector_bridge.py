"""Read-only CryoSPARC sources and explicit, UID-preserving subset publication.

No particle stack is opened, even for refined or extracted particle inputs.
"""
from hashlib import sha256
import json
from pathlib import Path
import re
from types import SimpleNamespace
from urllib.parse import urlsplit

import numpy as np

import cs_bridge as cs


PRIMARY = ("accepted", "rejected", "undecided")


def endpoint(value, project, server=None):
    """Extract CryoSPARC IDs as in Live Picker. Never follow pasted links."""
    text = str(value).strip()
    if re.match(r"https?://", text, re.I):
        url = urlsplit(text)
        if not url.hostname or url.username or url.password:
            raise ValueError("Paste a CryoSPARC job link without credentials.")
        if server and url.netloc.lower() != urlsplit(server).netloc.lower():
            raise ValueError("The job link points to a different CryoSPARC server.")
        job = (re.search(r"#job\((P\d+)-(J\d+)\)", text, re.I)
               or re.search(r"\b(P\d+)(?:-W\d+)?-(J\d+)\b", text, re.I)
               or re.search(r"\b(P\d+)/(?:workspaces/W\d+/)?(?:jobs/)?(J\d+)\b", text, re.I))
        if not job or job[1].upper() != project:
            raise ValueError(f"Choose a job link in {project}.")
        text = job[2]
    if not re.fullmatch(r"[Jj]?[1-9][0-9]*(?::[A-Za-z0-9_.-]+)?", text):
        raise ValueError("Enter a job ID, job link or job and output such as J12:particles.")
    number, sep, group = text.partition(":")
    return cs.ident(number, "J") + sep + group


def _particles(project, job, field, required):
    # Include custom slots with arbitrary names, even ones inherited via
    # passthrough. load_output transfers CS metadata only, never .mrcs pixels.
    specs = project.find_job(job.partition(":")[0]).outputs
    extra = {r.name for spec in specs.values() if spec.type == "particle"
             for r in (*spec.slots, *spec.results)} - set(required)
    return cs.source(project, job, "particle", required, sorted(extra), field=field)


def _micrograph_uids(picks):
    if "location/micrograph_uid" not in cs.columns(picks.data):
        raise ValueError(f"{picks.endpoint} lacks location/micrograph_uid.")
    mids = np.asarray(picks.data["location/micrograph_uid"])
    if mids.shape != (len(picks.data["uid"]),) or mids.dtype.kind not in "iu" or (mids < 0).any():
        raise ValueError(f"Invalid micrograph UIDs in {picks.endpoint}.")
    return mids.astype(np.uint64, copy=False)


def _limit_fields(sources, limit):
    """Retain every source row on the first occupied, matched exposures."""
    picks, raw = sources["particles"], sources["micrographs"]
    mids = _micrograph_uids(picks)
    eligible = np.asarray(raw.data["uid"], np.uint64)
    if "denoised" in sources:
        den_ids = np.asarray(sources["denoised"].data["uid"], np.uint64)
        eligible = eligible[np.isin(eligible, den_ids, assume_unique=True)]
    selected = eligible[np.isin(eligible, np.unique(mids), assume_unique=True)][:limit]
    if not selected.size:
        raise ValueError("No picked micrographs match the requested preview sources. Check the particle and exposure jobs.")
    picks.data = picks.data.take(np.flatnonzero(np.isin(mids, selected)))
    if "metrics" in sources:
        donor = sources["metrics"]
        matched = np.isin(np.asarray(donor.data["uid"], np.uint64),
                          np.asarray(picks.data["uid"], np.uint64), assume_unique=True)
        if not matched.any():
            raise ValueError("The metrics output shares no particle UIDs with the preview. Try more fields or omit metrics.")
        donor.data = donor.data.take(np.flatnonzero(matched))


def _sources(project, jobs, alignment, preview_fields=None):
    slots = ["location"] + (["alignments" + alignment] if alignment else [])
    if preview_fields is None:
        picks = _particles(project, jobs["particles"], "particles", slots)
    else:
        # CryoSPARC loads by slot across the whole output. Leave stack, CTF,
        # motion and unused alignment metadata out of a quick preview.
        picks = cs.source(project, jobs["particles"], "particle", slots, ["pick_stats"], field="particles")
    raw = cs.source(project, jobs["micrographs"], "exposure", [cs.RAW],
                    [] if jobs["denoised"] else [cs.DENOISED],
                    field="micrographs", review_ctf=True)
    sources = {"particles": picks, "micrographs": raw}
    if jobs["denoised"]:
        sources["denoised"] = cs.source(project, jobs["denoised"], "exposure",
                                        [cs.RAW, cs.DENOISED], field="denoised")
    elif cs.DENOISED + "/path" in cs.columns(raw.data):
        sources["denoised"] = raw
    if jobs["metrics"]:
        sources["metrics"] = _particles(project, jobs["metrics"], "metrics", [])
    for src in sources.values():
        if src.job.status != "completed":
            raise ValueError(f"Choose a completed job. {src.endpoint} is {src.job.status}.")
        if not len(src.data["uid"]):
            raise ValueError(f"{src.endpoint} has no rows.")
    if preview_fields is not None:
        _limit_fields(sources, preview_fields)
    return sources


def _check_field(data, rows, info, root, source, alignment=None):
    # Live Picker checks one pick. Validate all others on this field in bulk.
    if info["idx"] and "location/micrograph_idx" not in data:
        raise ValueError(f"Particles lack a stack index for micrograph UID {info['uid']} in {source}.")
    cs.reference_fraction(data, rows[0], info, alignment)
    path = data["location/micrograph_path"]
    expected = cs.plane_path(info["file"], root)
    if (cs.plane_path(path[rows[0]], root) != expected
            or any(cs.plane_path(path[j], root) != expected for j in rows[path[rows] != path[rows[0]]])
            or np.any(data["location/micrograph_shape"][rows] != info["native_shape"])
            or not np.allclose(data["location/micrograph_psize_A"][rows], info["native_psize_A"],
                               rtol=1.e-6, atol=0)
            or ("location/micrograph_idx" in data and np.any(data["location/micrograph_idx"][rows] != info["idx"]))):
        raise ValueError(f"Particle metadata disagrees with {source} at micrograph UID {info['uid']}. Check the aligned source.")


def _index(project, sources, diameter, alignment):
    picks, raw, den = sources["particles"], sources["micrographs"], sources.get("denoised")
    data = cs.reference_columns(picks, alignment)
    mids, inverse = np.unique(data["location/micrograph_uid"], return_inverse=True)
    indices = np.array([raw.rows.get(str(int(uid)), -1) for uid in mids])
    if np.any(indices < 0):
        missing = mids[indices < 0]
        raise ValueError(f"{raw.endpoint} lacks {len(missing):,} required micrographs, including UID {missing[0]}.")
    # Compact only the referenced exposures, preserving their original ordering.
    order = indices.argsort()
    fields = order.argsort()[inverse.ravel()].astype(np.int32)
    by_field = fields.argsort(kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(fields))]
    xy = np.column_stack([data["location/center_" + k + "_frac"] for k in "xy"]).astype(float)
    if xy.shape != (len(fields), 2) or not np.all((xy >= 0) & (xy < 1)):
        raise ValueError("Expected finite particle centers within the source micrographs.")
    if alignment:
        shift = np.asarray(data["alignments" + alignment + "/shift"], dtype=float)
        scale = np.asarray(data["alignments" + alignment + "/psize_A"], dtype=float)
        if (shift.shape != xy.shape or scale.shape != fields.shape or
                not np.isfinite(shift).all() or not np.isfinite(scale).all() or np.any(scale <= 0)):
            raise ValueError(f"Invalid {alignment} shifts or sampling. Use stored centers instead.")
    # Access potentially lazy string columns once, not once per micrograph.
    def geometry_columns(src):
        return {key: src.data[key] for key in cs.columns(src.data)
                if key.startswith((cs.RAW + "/", cs.DENOISED + "/"))}
    aligned = geometry_columns(raw)
    other = geometry_columns(den) if den else None
    planes, images = [], []
    edge = np.empty(len(fields))
    root = Path(project.dir)
    for i, group in enumerate(order):
        key = str(int(mids[group]))
        info = dict(uid=key, **cs.geometry(aligned, indices[group]))
        clean = None
        if den:
            if key not in den.rows:
                raise ValueError(f"{den.endpoint} lacks denoised micrograph UID {key}.")
            j = den.rows[key]
            cs.same_exposure(info, other, j, root)
            clean = cs.geometry(other, j, cs.DENOISED)
            cs.check_extent(info, clean)
        h, w = info["native_shape"]
        pixel = info["native_psize_A"]
        if diameter > min(w, h) * pixel:
            raise ValueError(f"The particle diameter exceeds the size of micrograph UID {key}. Check Å units.")
        factor = max(1, round(diameter / (96 * pixel)))
        rows = by_field[bounds[i]:bounds[i+1]]
        _check_field(data, rows, info, root, raw.endpoint, alignment)
        centers = xy[rows] * (w, h)
        if alignment:
            centers -= shift[rows] * scale[rows, None] / pixel
            if not np.all((centers >= 0) & (centers < (w, h))):
                raise ValueError(f"{alignment} shifts move centers outside micrograph {key}. Use stored centers.")
        # Keep edge picks. Drop to native sampling for this field if binning
        # would discard a partial bin containing a center.
        high = np.max(centers, axis=0) + .5
        if np.any(high >= (w, h)):
            raise ValueError(f"A particle lies beyond the pixel grid of micrograph UID {key}. Check the centers.")
        while factor > 1 and np.any(high >= np.array([w, h]) // factor * factor):
            factor -= 1
        edge[rows] = np.minimum(centers + .5, np.array([w, h]) - centers - .5).min(axis=1) * pixel
        xy[rows] = (centers + .5) / factor - .5
        images.append(dict(uid=key, source_index=int(indices[group]),
                           name=Path(info["file"]).stem, shape=[h//factor, w//factor],
                           psize_A=pixel*factor, extent_A=(w*pixel, h*pixel)))
        if den:
            images[-1]["denoised_source_index"] = j
        planes.append((info, clean, factor))
    return images, planes, fields, xy, edge


def _scalars(data):
    columns = cs.columns(data)
    n = len(data["uid"])
    out = {}
    for key in sorted(columns):
        if key == "uid" or key.endswith("_uid"):
            continue
        x = np.asarray(data[key])
        if x.shape == (n,) and x.dtype.kind in "buif":
            out[key] = x.copy()
    for slot in ("alignments2D", "alignments3D"):
        if slot + "/shift" in columns and slot + "/psize_A" in out:
            shift = np.asarray(data[slot + "/shift"])
            if shift.shape == (n, 2) and shift.dtype.kind in "iuf":
                out[slot + "/shift_A"] = np.linalg.norm(shift, axis=1) * out[slot + "/psize_A"]
    for key in ("surface2d/sc2d", "surface2d/masked_ncc"):
        if key in out:
            for flag in ("surface2d/valid", "surface2d/scored"):
                if flag in out:
                    out[key] = np.where(out[flag] == 1, out[key], np.nan)
    return out


def _match_rows(data, target):
    """Return source row indices and a match mask in target UID order."""
    ids = np.asarray(data["uid"], np.uint64)
    if not len(ids):
        raise ValueError("No particle UIDs to match.")
    order = np.argsort(ids)
    match = order[np.minimum(np.searchsorted(ids[order], target), len(ids)-1)]
    return match, ids[match] == target


def _scores(sources, images, fields):
    data, raw = sources["particles"].data, sources["micrographs"]
    values = _scalars(data)
    if "metrics" in sources:
        donor = sources["metrics"].data
        target = np.asarray(data["uid"], np.uint64)
        match, found = _match_rows(donor, target)
        if not found.any():
            raise ValueError("The metrics output shares no particle UIDs with the selected particles.")
        for key, scores in _scalars(donor).items():
            mapped = scores[match]
            if key in values:
                if np.array_equal(values[key][found], mapped[found], equal_nan=True):
                    continue
                key = "metrics/" + key
            values[key] = mapped if found.all() else np.where(found, mapped, np.nan)
    # Prefer per-particle defocus and fall back to the exposure pair where
    # values are missing or the CTF slot is present but unpopulated.
    for source in (raw.data, values):
        if not {"ctf/df1_A", "ctf/df2_A"} <= cs.columns(source):
            continue
        idx = (np.array([raw.rows[item["uid"]] for item in images])[fields]
               if source is raw.data else slice(None))
        a, b = [np.asarray(source[k], dtype=float)[idx] for k in ("ctf/df1_A", "ctf/df2_A")]
        valid = np.isfinite(a) & np.isfinite(b) & ((a != 0) | (b != 0))
        values["defocus_A"] = np.where(valid, (a + b) / 2, values.get("defocus_A", np.nan))
    return values


class _ProjectFiles:
    """Pin the directory used for metadata checks and every read in one snapshot."""
    def __init__(self, project):
        self.dir = project.dir  # This property can make a CryoSPARC API request.
        self._project = project

    def download_file(self, path, target):
        return self._project.download_file(path, target)


def _fingerprint_columns(digest, data, keys):
    for key in sorted(keys):
        x = np.asarray(data[key])
        digest.update(str((key, x.dtype.str, x.shape)).encode())
        if x.dtype.hasobject:
            for start in range(0, len(x), 8192):
                digest.update(repr(x[start:start+8192].tolist()).encode())
        else:
            digest.update(np.ascontiguousarray(x))
    return digest


def _snapshot(project, project_id, jobs, diameter, alignment, preview_fields=None):
    sources = _sources(project, jobs, alignment, preview_fields)
    try:
        files = _ProjectFiles(project)
        if "denoised" in sources and not cs.validate_denoised_mapping(
                Path(files.dir), sources["micrographs"], sources["denoised"], automatic=not jobs["denoised"]):
            del sources["denoised"]
        images, planes, fields, xy, edge = _index(files, sources, diameter, alignment)
        scores = _scores(sources, images, fields)
        scores["Edge distance (Å)"] = edge
        scores["Picks on field"] = np.bincount(fields)[fields]
    except (KeyError, IndexError, TypeError, OverflowError) as exc:
        raise ValueError(f"Invalid image or particle metadata. Check the source slots ({exc}).") from exc
    endpoints = {name: src.endpoint for name, src in sources.items()}
    digest = sha256(json.dumps([project_id, str(files.dir), endpoints, planes, diameter, alignment],
                               sort_keys=True).encode())
    if preview_fields is not None:
        # Keep the original namespace so existing limited reviews reopen.
        digest.update(f"read-only preview:{preview_fields}".encode())
    data = sources["particles"].data
    ids = np.asarray(data["uid"], np.uint64)
    for key, x in [("uid", ids), ("fields", fields), ("xy", xy), *sorted(scores.items())]:
        digest.update(str((key, x.dtype.str, x.shape)).encode())
        digest.update(np.ascontiguousarray(x))
    # A job re-run can keep UIDs and scalar metrics while changing stack
    # references, orientations or other vectors. Fingerprint those fields too.
    _fingerprint_columns(digest, data, cs.columns(data) - scores.keys() - {"uid"})
    return SimpleNamespace(identity=digest.hexdigest(), sources=sources, endpoints=endpoints, files=files,
                           limited_fields=len(images) if preview_fields is not None else None,
                           revisions={name: _revision(src) for name, src in sources.items()},
                           planes=planes, images=images, fields=fields, xy=xy, scores=scores, ids=ids)


def _revision(src):
    """Detect reruns and changed output slots without loading omitted columns."""
    model = getattr(src.job, "model", None)
    if model is None:
        model = getattr(src.job, "doc", None)
    spec = src.job.outputs[src.group]
    slots = sorted((r.name, str(getattr(r, "dtype", None)), str(getattr(r, "versions", None)),
                    str(getattr(r, "metafiles", None))) for r in (*spec.slots, *spec.results))

    def value(key):
        return model.get(key) if isinstance(model, dict) else getattr(model, key, None)

    return (value("completed_at"), value("completed_count"), spec.num_items, slots)


def _revision_digest(value):
    return sha256(json.dumps(value, default=str, sort_keys=True).encode()).hexdigest()


def revision_token(job, group):
    """Opaque chooser check for one output without exposing its file paths."""
    return _revision_digest(_revision(SimpleNamespace(job=job, group=group)))


def _verify_revision(project, endpoints, revisions):
    """Recheck job runs and wiring without reading any particle or image tables."""
    jobs = {}
    for key, endpoint in endpoints.items():
        uid, group = endpoint.split(":")
        try:
            if uid not in jobs:
                jobs[uid] = project.find_job(uid)
            job = jobs[uid]
            unchanged = (job.status == "completed" and group in job.outputs
                         and _revision(SimpleNamespace(job=job, group=group)) == revisions[key])
        except Exception:
            raise ValueError(f"Cannot verify {endpoint}. Check your CryoSPARC connection and access.") from None
        if not unchanged:
            raise ValueError(f"Source {endpoint} changed during review. Reopen the dataset.")


def _complete_subset(project, snap, alignment_keys, alignment_digest):
    """Restore every original particle slot, restricted to the reviewed UID order."""
    subset = snap.sources["particles"]
    full = _particles(project, subset.endpoint, "particles", ["location"])
    changed = "Particle source changed during review. Reopen the dataset before publishing."
    if (full.endpoint != subset.endpoint or full.job.status != "completed"
            or _revision(full) != snap.revisions["particles"]):
        raise ValueError(changed)
    # load_output reads whole slots. Discard all unreviewed rows before
    # preparing an External job, even if the full result has a different order.
    rows, matched = _match_rows(full.data, snap.ids)
    if not matched.all():
        raise ValueError(changed)
    full.data = full.data.take(rows)
    fields = cs.columns(full.data)
    if (not (cs.columns(subset.data) | alignment_keys) <= fields
            or _fingerprint_columns(sha256(), full.data, alignment_keys).digest() != alignment_digest):
        raise ValueError(changed)
    for key in cs.columns(subset.data):
        if not _equal(np.asarray(subset.data[key]), np.asarray(full.data[key])):
            raise ValueError(changed)
    snap.sources["particles"] = full


def _alignment_data(project, picks, slot, *, classes=False):
    """Use one UID join for the optional coordinate view and its class assignments."""
    data, rows = picks.data, slice(None)
    shift_key, scale_key = slot + "/shift", slot + "/psize_A"
    if not {shift_key, scale_key} <= cs.columns(data):
        # Quick previews deliberately omit unused slots from the snapshot.
        # Keep optional views out of the review identity, but check them on export.
        spec = picks.job.outputs[picks.group]
        if not any(s.name == slot for s in (*spec.slots, *spec.results)):
            return {}
        try:
            other = cs.source(project, picks.endpoint, "particle", [slot])
        except Exception:
            # A broken optional passthrough must not block the launch mode.
            return {}
        if (other.job.status != "completed" or not len(other.data["uid"])
                or not {shift_key, scale_key} <= cs.columns(other.data)):
            return {}
        target = np.asarray(data["uid"], np.uint64)
        data = other.data
        if not np.array_equal(target, np.asarray(data["uid"], np.uint64)):
            rows, matched = _match_rows(data, target)
            if not matched.all():
                return {}
    keys = {shift_key, scale_key}
    if classes:
        keys.update({slot + "/" + k for k in ("pose", "class", "class_posterior")} & cs.columns(data))
    return {key: np.asarray(data[key])[rows] for key in keys
            if np.shape(data[key])[:1] == (len(data["uid"]),)}


def _shifts(data, slot, n):
    """Convert validated shifts to Å in particle order."""
    shift_key, scale_key = slot + "/shift", slot + "/psize_A"
    if not {shift_key, scale_key} <= data.keys():
        return None
    shift, scale = np.asarray(data[shift_key]), np.asarray(data[scale_key])
    if (shift.shape != (n, 2) or scale.shape != (n,)
            or shift.dtype.kind not in "iuf" or scale.dtype.kind not in "iuf"):
        return None
    shift, scale = shift.astype(float, copy=False), scale.astype(float, copy=False)
    if not (np.isfinite(shift).all() and np.isfinite(scale).all() and (scale > 0).all()):
        return None
    return shift * scale[:, None]


def _positions(project, picks, planes, fields, launch=None, xy=None, alignments=None):
    """Express all complete coordinate modes on the fixed launch image grids."""
    shape = np.array([raw["native_shape"][::-1] for raw, _, _ in planes])[fields]
    pixel = np.array([raw["native_psize_A"] for raw, _, _ in planes])[fields, None]
    factor = np.array([f for _, _, f in planes])[fields, None]
    limit = shape // factor * factor
    frac = np.column_stack([picks.data["location/center_" + k + "_frac"] for k in "xy"]).astype(float)
    if frac.shape != shape.shape or not np.all((frac >= 0) & (frac < 1)):
        raise ValueError("Expected finite particle centers within the source micrographs.")
    stored = frac * shape
    positions = {}
    for mode in ("stored", "2D", "3D"):
        if mode == launch:
            positions[mode] = xy.copy()
            continue
        centers = stored
        if mode != "stored":
            slot = "alignments" + mode
            data = alignments[mode] if alignments is not None else _alignment_data(project, picks, slot)
            shifts = _shifts(data, slot, len(fields))
            if shifts is None:
                continue
            centers = stored - shifts / pixel
        # The original reader drops incomplete bins at the bottom and right.
        # Never re-bin, clip markers, or silently lose rows when switching modes.
        if np.all((centers >= 0) & (centers + .5 < limit)):
            positions[mode] = (centers + .5) / factor - .5
    if not positions:
        raise ValueError("No coordinate mode fits the displayed micrograph grids.")
    return positions


def _overlay(project, job, planes, root, *, arrays=False):
    """Join a read-only particle output to the primary fields in overlay row order."""
    picks = cs.source(project, job, "particle", ["location"], field="overlay")
    if picks.job.status != "completed":
        raise ValueError(f"Choose a completed job. {picks.endpoint} is {picks.job.status}.")
    mids = _micrograph_uids(picks)
    total = len(mids)
    field_ids = np.array([int(raw["uid"]) for raw, _, _ in planes], np.uint64)
    order = np.argsort(field_ids)
    fields = order[np.minimum(np.searchsorted(field_ids[order], mids), len(order)-1)]
    rows = np.flatnonzero(field_ids[fields] == mids)
    if not len(rows):
        raise ValueError(f"{picks.endpoint} shares no micrographs with this review.")
    fields = fields[rows]
    # Resolve lazy paths only after dropping rows outside the review.
    if len(rows) != total:
        picks.data = picks.data.take(rows)
    del rows, mids
    data = cs.reference_columns(picks, None)
    by_field = fields.argsort(kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(fields))]
    for i in np.flatnonzero(np.diff(bounds)):
        info = planes[i][0]
        _check_field(data, by_field[bounds[i]:bounds[i+1]], info, root, "the review")
    positions = _positions(project, picks, planes, fields)
    if arrays:
        return dict(name=picks.endpoint, total=total, fields=fields, positions=positions)
    return dict(name=picks.endpoint, total=total, fields=fields.tolist(),
                positions={mode: xy.tolist() for mode, xy in positions.items()})


def _rows(name, requested, n):
    # NumPy promotes mixed lists such as [False, 2] to integer indices.
    if isinstance(requested, (list, tuple)) and any(isinstance(v, (bool, np.bool_)) for v in requested):
        raise ValueError(f"{name} must contain integer row indices.")
    rows = np.asarray(requested)
    if (rows.ndim != 1 or (rows.size and (rows.dtype.kind not in "iu" or rows[0] < 0 or
            rows[-1] >= n or np.any(rows[1:] <= rows[:-1])))):
        raise ValueError(f"{name} must contain unique source rows in increasing order.")
    return rows.astype(np.intp, copy=True)


def _groups(groups, n):
    if isinstance(groups, dict) and groups.keys() == {"selected"}:
        rows = _rows("selected", groups["selected"], n)
        if not len(rows):
            raise ValueError("Select at least one particle to export.")
        return {"selected": rows}
    if not isinstance(groups, dict) or not set(PRIMARY) <= groups.keys():
        raise ValueError("Provide either selected rows or accepted, rejected and undecided rows.")
    state = np.zeros(n, np.uint8)
    result = {}
    for name in (*PRIMARY, *(k for k in groups if k not in PRIMARY)):
        if name not in PRIMARY and (not isinstance(name, str) or not re.fullmatch(r"class_[A-Za-z0-9_]+", name)):
            raise ValueError("Use class_ followed by a name containing letters, digits or underscores.")
        result[name] = rows = _rows(name, groups[name], n)
        if name in PRIMARY:
            if state[rows].any():
                raise ValueError("Accepted, rejected and undecided groups overlap.")
            state[rows] = 1 if name == "accepted" else 2
        else:
            if np.any(state[rows] != 1):
                raise ValueError("Named classes must be disjoint subsets of accepted particles.")
            state[rows] = 3
    if not state.all():
        raise ValueError("Accepted, rejected and undecided must cover the entire source.")
    return result


def _slots(src, names):
    spec = src.job.outputs[src.group]
    types = {s.name: s.dtype for s in (*spec.slots, *spec.results)}
    if any(not types.get(k) for k in names):
        raise ValueError(f"Missing CryoSPARC slot types on {src.endpoint}. Check the source.")
    return [dict(name=k, dtype=types[k]) for k in sorted(names)]


def _checked_prefixes(src, data):
    prefixes = set(data.prefixes())
    populated = {r.name for r in src.job.outputs[src.group].results
                 if getattr(r, "num_items", None) is None or np.any(r.num_items)}
    if not populated <= prefixes:
        raise ValueError(f"Missing {src.job.outputs[src.group].type} slots from {src.endpoint}. "
                         "Reopen the dataset before publishing.")
    return prefixes


def field_groups(fields, groups):
    """One row per occupied exposure in each output, in aligned source order."""
    # _index assigns compact field indices in aligned exposure order.
    return {name: np.unique(fields[rows]) for name, rows in groups.items()}


def _exposure_plan(snap, groups):
    """Prepare matching exposure outputs without opening any image stacks."""
    raw = snap.sources["micrographs"]
    den = snap.sources.get("denoised")
    separate = den is not None and den.endpoint != raw.endpoint
    # Resolve all original exposure slots only on export. Some controllers
    # return a different row order when loading extra slots.
    full = raw.job.load_output(raw.group)
    prefixes = _checked_prefixes(raw, full)
    ids = np.asarray(full["uid"])
    if (ids.ndim != 1 or not ids.size or ids.dtype.kind not in "iu" or np.any(ids < 0)
            or np.unique(ids).size != len(ids)):
        raise ValueError(f"Invalid or duplicate micrograph UIDs in {raw.endpoint}.")
    uids = np.array([int(image["uid"]) for image in snap.images], dtype=np.uint64)
    if not np.array_equal(uids[snap.fields], _micrograph_uids(snap.sources["particles"])):
        raise ValueError("Particle and micrograph UIDs disagree. Reopen the review before exporting.")
    indices, found = _match_rows(full, uids)
    if not found.all():
        raise ValueError(f"Missing reviewed micrographs in {raw.endpoint}.")
    # Stay on the compact field grid. Source rows and denoised rows can
    # both have gaps, even when all three datasets contain the same UIDs.
    original = full.take(indices)
    original_keys = cs.columns(original)
    raw_rows = np.array([raw.rows[image["uid"]] for image in snap.images], dtype=np.intp)
    for key in cs.columns(raw.data):
        if key not in original_keys or not _equal(np.asarray(raw.data[key])[raw_rows], original[key]):
            raise ValueError(f"Exposure metadata changed in {raw.endpoint}. Reopen the dataset before publishing.")

    # Pass through CTF, motion, masks, non-dose-weighted references and all
    # other original metadata by UID. Write exactly one complete blob slot.
    if separate:
        prefixes.discard(cs.DENOISED)
        den_rows = np.array([den.rows[image["uid"]] for image in snap.images], dtype=np.intp)
        payload = den.data.filter_prefixes([cs.DENOISED], copy=True).take(den_rows)
        if not np.array_equal(payload["uid"], uids):
            raise ValueError("Denoised micrograph UIDs changed. Reopen the review before exporting.")
        slots = _slots(den, [cs.DENOISED])
    else:
        payload = original.filter_prefixes([cs.RAW], copy=True)
        slots = _slots(raw, [cs.RAW])
    expected = {k: original[k] for k in original_keys if k.partition("/")[0] in prefixes}
    expected.update({k: payload[k] for k in cs.columns(payload)})
    rows = {"micrographs_" + name: fields for name, fields in field_groups(snap.fields, groups).items()}
    return SimpleNamespace(rows=rows, inputs=_slots(raw, prefixes), slots=slots,
                           payload=payload, expected=expected)


def _equal(a, b):
    return a.dtype == b.dtype and np.array_equal(a, b, equal_nan=a.dtype.kind in "fc")


def _verify(saved, source, groups):
    if saved.status != "completed":
        raise RuntimeError(f"Job status is {saved.status}.")
    for name, rows in groups.items():
        if not rows.size:
            if saved.outputs[name].num_items != 0:
                raise RuntimeError(f"{name} should be empty.")
            continue
        actual = saved.load_output(name)
        if cs.columns(actual) != cs.columns(source):
            raise RuntimeError(f"{name} metadata fields differ from the input.")
        for key in cs.columns(source):
            a = np.asarray(source[key])[rows]
            b = np.asarray(actual[key])
            if not _equal(a, b):
                raise RuntimeError(f"{name} has incorrect values or order in {key}.")


def _scope(count):
    return "" if count is None else f" · Subset · {count:,} micrograph{'s' if count != 1 else ''}"


def _publish(project, workspace, snap, groups, *, read, diameter, alignment):
    sources = snap.sources
    picks = sources["particles"]
    raw = sources["micrographs"]
    den = sources.get("denoised")
    data = picks.data
    prefixes = _checked_prefixes(picks, data)
    exposures = _exposure_plan(snap, groups)
    inputs = {"particles": ("particle", _slots(picks, prefixes)),
              "micrographs": ("exposure", exposures.inputs)}
    if den and den.endpoint != raw.endpoint:
        inputs["denoised"] = ("exposure", exposures.slots)
    if "metrics" in sources and sources["metrics"].endpoint != picks.endpoint:
        donor = sources["metrics"]
        inputs["metrics"] = ("particle", _slots(donor, donor.data.prefixes()))
    # Write the original location slot only. The remaining particle metadata,
    # including any stack references, pass through by particle UID.
    locations = data.filter_prefixes(["location"], copy=True)
    title = f"Particle Inspector · {picks.endpoint}{_scope(snap.limited_fields)}"
    if "selected" in groups:
        title += " · Selected only"
    _verify_revision(project, snap.endpoints, snap.revisions)
    job = project.create_external_job(workspace_uid=workspace, title=title)
    try:
        # Declare the connections and the UID passthrough while the External
        # job is still being built. Only write datasets once it is running.
        for name, (kind, slots) in inputs.items():
            src = sources[name]
            job.add_input(type=kind, name=name, min=1, max=1, slots=slots)
            if job.connect(target_input=name, source_job_uid=src.job.uid, source_output=src.group) is False:
                raise RuntimeError(f"Could not connect {src.endpoint}.")
        for name in groups:
            job.add_output(type="particle", name=name, slots=["location"], passthrough="particles")
            job.add_output(type="exposure", name="micrographs_" + name, slots=exposures.slots,
                           passthrough="micrographs")
        with job.run():
            try:
                job.log(f"{title} · {snap.identity} · {json.dumps(snap.endpoints)}")
                for name, rows in groups.items():
                    mic_name = "micrographs_" + name
                    fields = exposures.rows[mic_name]
                    job.save_output(name, locations.take(rows))
                    job.save_output(mic_name, exposures.payload.take(fields))
                    job.log(f"{name} · {len(rows):,} of {len(snap.ids):,} reviewed particles · "
                            f"{mic_name} · {len(fields):,} micrographs")
                # The record is illustrative. An unavailable plane or plot service
                # must not invalidate saved output groups or skip verification.
                try:
                    from inspector_log import log_examples
                    log_examples(job, snap, groups, exposures.rows, read, diameter, alignment)
                except Exception as exc:
                    try:
                        job.log(f"Visual record unavailable ({type(exc).__name__}).")
                    except Exception:
                        pass
            except KeyboardInterrupt:
                raise RuntimeError("Curation export interrupted.") from None
        saved = project.find_job(job.uid)
        _verify(saved, data, groups)
        _verify(saved, exposures.expected, exposures.rows)
    except Exception as exc:
        raise RuntimeError(f"Export created {job.uid} but could not verify completion. Check this job before retrying. {exc}") from exc
    return job.uid


def open_connected(project, particles, micrographs, diameter, denoised=None, alignment=None,
                   instance_info=None, project_dir=None, metrics=None, preview_fields=None,
                   read_only=False):
    """Open a full or limited review. Only an explicit export creates a job."""
    if preview_fields is not None and (type(preview_fields) is not int or preview_fields <= 0):
        raise ValueError("Preview field count must be a positive integer.")
    project_id = cs.ident(project, "P")
    diameter = float(cs.positive(diameter, "particle diameter in Å"))
    alignment = None if alignment in (None, "", "stored") else str(alignment).upper()
    if alignment not in (None, "2D", "3D"):
        raise ValueError("Use stored centers or choose 2D or 3D alignment.")
    auth = instance_info or Path.home() / "instance_info.json"
    server = auth.url if isinstance(auth, cs.Login) else None
    jobs = dict(particles=particles, micrographs=micrographs, denoised=denoised, metrics=metrics)
    if not particles or not micrographs:
        raise ValueError("Choose both particles and aligned micrographs.")
    jobs = {k: endpoint(v, project_id, server) if v else None for k, v in jobs.items()}
    controller = cs.connect(SimpleNamespace(project=project_id, instance_info=auth))
    snap = _snapshot(controller, project_id, jobs, diameter, alignment, preview_fields)
    override = Path(project_dir) if project_dir else None
    # Keep the read closures independent of the full CryoSPARC datasets in snap.sources.
    files, planes, identity, n = snap.files, snap.planes, snap.identity, len(snap.ids)
    revisions, endpoints = snap.revisions, snap.endpoints
    # A rerun can replace pixels under the same paths and UIDs. Preserve review
    # decisions but isolate image caches from earlier runs and metadata-only jobs.
    image_runs = {endpoints[key]: revisions[key] for key in ("micrographs", "denoised") if key in endpoints}
    mount = str(override.expanduser().resolve()) if override else None
    source_revision = _revision_digest([mount, image_runs])
    output_revisions = {key: _revision_digest(revision) for key, revision in revisions.items()}

    views = ["raw", "denoised"] if "denoised" in snap.sources else ["raw"]
    mode = alignment or "stored"
    from inspector_class2d import resolve
    picks = snap.sources["particles"]
    alignments = {"2D": _alignment_data(controller, picks, "alignments2D", classes=True)}
    if mode != "3D":
        alignments["3D"] = _alignment_data(controller, picks, "alignments3D")
    positions = _positions(controller, picks, planes, snap.fields, mode, snap.xy, alignments)
    assigned = resolve(controller, picks, alignments["2D"])
    if preview_fields is not None and not read_only:
        extra = {k: v for slot in alignments.values() for k, v in slot.items()}
        alignment_keys = set(extra)
        alignment_digest = _fingerprint_columns(sha256(), extra, alignment_keys).digest()
    # A single edge pick may disable the global stored-centers view. Retain
    # the original origin in that case so other picks remain comparable.
    origins = positions.get("stored")
    if assigned and origins is None and "2D" not in positions:
        frac = np.column_stack([picks.data["location/center_" + k + "_frac"] for k in "xy"])
        shape = np.array([raw["native_shape"][::-1] for raw, _, _ in planes])[snap.fields]
        factor = np.array([f for _, _, f in planes])[snap.fields, None]
        origins = (frac * shape + .5) / factor - .5

    def verify_revision():
        _verify_revision(controller, endpoints, revisions)

    def overlay(value, *, arrays=False):
        job = endpoint(value, project_id, server)
        try:
            return _overlay(controller, job, planes, Path(files.dir), arrays=arrays)
        except (KeyError, IndexError, TypeError, OverflowError) as exc:
            raise ValueError(f"Invalid particle overlay. Check the job and source slots ({exc}).") from exc

    def read(field_idx, kind, *, accelerator=None):
        if (not isinstance(field_idx, (int, np.integer)) or not 0 <= field_idx < len(planes)
                or kind not in views):
            raise ValueError("Unknown micrograph or image source.")
        raw, clean, factor = planes[field_idx]
        return cs.load_plane(files, clean if kind == "denoised" else raw, raw,
                             factor, override, kind == "denoised",
                             **({'accelerator': accelerator} if accelerator is not None else {}))

    def preview(groups):
        verify_revision()
        return {name: len(rows) for name, rows in _groups(groups, n).items()}

    def publish(workspace, groups):
        checked = _groups(groups, n)
        workspace = cs.ident(workspace, "W")
        controller.find_workspace(workspace)
        current = _snapshot(controller, project_id, jobs, diameter, alignment, preview_fields)
        if current.identity != identity or current.revisions != revisions:
            raise ValueError("Sources changed during review. Reopen the dataset before publishing.")
        if preview_fields is not None:
            _complete_subset(controller, current, alignment_keys, alignment_digest)
        return _publish(controller, workspace, current, checked, read=read, diameter=diameter, alignment=mode)

    name = f"{project_id}/{snap.endpoints['particles']}{_scope(snap.limited_fields)}"
    return dict(name=name, identity=identity, limited_fields=snap.limited_fields,
                source_revision=source_revision, verify_revision=verify_revision, output_revisions=output_revisions,
                diameter=diameter, images=snap.images, uids=[str(int(u)) for u in snap.ids],
                fields=snap.fields, xy=snap.xy, metrics=snap.scores, sources=views,
                alignment=mode, positions=positions, overlay=overlay,
                class2d=assigned, class_origins=origins,
                read_class=cs.ClassStack(files, override) if assigned else None,
                overlay_arrays=lambda value: overlay(value, arrays=True),
                endpoints=snap.endpoints, read=read, read_accelerated=read, preview=preview,
                publish=None if read_only else publish)
