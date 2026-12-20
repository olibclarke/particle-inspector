"""Resolve an assigned CryoSPARC 2D class in the particle alignment frame."""

import numpy as np

import cs_bridge as cs


SLOT = "alignments2D"


def _completed(job):
    record = getattr(job, "model", None)
    if record is None:
        record = getattr(job, "doc", None)
    return record.get("completed_at") if isinstance(record, dict) else getattr(record, "completed_at", None)


def _writer(project, picks):
    """Follow this output's 2D slot, including unnamed passthrough wires."""
    jobs = {picks.job.uid: picks.job}
    writers = {}

    def trace(job, group):
        key = job.uid, group
        if key in writers:
            return writers[key]
        # Bound optional metadata reads. An in-progress entry also stops cycles.
        if len(writers) >= 64 or job.status != "completed":
            return None
        writers[key] = None
        spec = job.outputs[group]
        matches = [r for r in spec.results if r.name == SLOT]
        if spec.type != "particle" or len(matches) != 1:
            return None
        # Extraction can rewrite shifts/sampling even when the actual class
        # assignment still comes from its particles input. Keep the current
        # particle's transform and follow the input for the averages only.
        extract = str(getattr(job, "type", "")).startswith("extract_micrographs")
        if not extract and not getattr(matches[0], "passthrough", False):
            writers[key] = key
            return key
        source = job.inputs[spec.passthrough]
        writer = None
        completed = _completed(job)
        for connection in source.connections:
            wires = [r for r in connection.results if (r.name or r.result) == SLOT]
            if len(wires) != 1 or wires[0].version != "F" or wires[0].result != SLOT:
                return None
            wire = wires[0]
            if (getattr(wire, "job_uid", connection.job_uid) != connection.job_uid
                    or getattr(wire, "output", connection.output) != connection.output):
                return None
            uid = connection.job_uid
            if uid not in jobs:
                jobs[uid] = project.find_job(uid)
            parent = jobs[uid]
            # A parent re-run can replace a stack while keeping its class IDs.
            upstream = _completed(parent)
            if completed and upstream and upstream > completed:
                return None
            # Refined subsets can rejoin, but all branches must trace back
            # to the exact same particle output that supplied the 2D classes.
            found = trace(parent, connection.output)
            if found is None or (writer is not None and found != writer):
                return None
            writer = found
        writers[key] = writer
        return writer

    result = trace(picks.job, picks.group)
    return (jobs[result[0]], result[1]) if result else None


def _templates(job, group):
    """Map class IDs to native stack planes, never display order or similarity_idx."""
    suffix = {"particles_selected": "_selected", "particles_excluded": "_excluded"}.get(group, "")
    names = [name for name, spec in job.outputs.items()
             if name in ("class_averages" + suffix, "templates" + suffix)
             and spec.type == "template" and spec.num_items != 0]
    if len(names) != 1:
        return None
    name = names[0]
    data = job.load_output(name)
    fields = cs.columns(data)
    n = len(data["uid"])
    indices = np.asarray(data["blob/idx"])
    if indices.shape != (n,) or indices.dtype.kind not in "iu" or np.any(indices < 0):
        return None
    # Explicit IDs can differ from stack indices. Native Class2D and Select2D
    # generally store sparse, zero-based indices into a single shared stack.
    ids = next((np.asarray(data[k]) for k in ("class_id", "class_idx", SLOT + "/class", "template_idx")
                if k in fields), None)
    if ids is None:
        if n == 0 or not np.all(np.asarray(data["blob/path"]) == data["blob/path"][0]):
            return None
        ids = indices
    if (ids.shape != (n,) or ids.dtype.kind not in "iu" or np.any(ids < 0)
            or np.unique(ids).size != n):
        return None
    planes = {int(label): cs.geometry(data, row, "blob") for row, label in enumerate(ids)}
    return f"{job.uid}:{name}", planes


def resolve(project, picks, data=None):
    """Return a per-row lookup for an optional, UID-aligned 2D slot. No pixels are read."""
    if data is None:
        data = picks.data
    n = len(picks.data["uid"])
    fields = cs.columns(data)

    def column(name):
        if SLOT + "/" + name not in fields:
            return None
        a = np.asarray(data[SLOT + "/" + name])
        if a.shape in ((n,), (n, 1)) and a.dtype.kind in "iuf":
            return a.reshape(n).copy()
        return None

    labels, pose, scale = map(column, ("class", "pose", "psize_A"))
    if (labels is None or labels.dtype.kind not in "iu" or pose is None or scale is None
            or SLOT + "/shift" not in fields):
        return None
    shift = np.asarray(data[SLOT + "/shift"])
    if shift.shape != (n, 2) or shift.dtype.kind not in "iuf":
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        shifts = shift.astype(float) * scale[:, None]
    valid = np.isfinite(pose) & (scale > 0) & np.isfinite(shifts).all(axis=1) & (labels >= 0)
    if not valid.any():
        return None
    try:
        writer = _writer(project, picks)
        found = _templates(*writer) if writer else None
    except Exception:
        # Missing or inaccessible optional ancestors must not prevent review.
        return None
    if not found:
        return None
    endpoint, planes = found
    valid &= np.isin(labels, list(planes))
    if not valid.any():
        return None
    posterior = column("class_posterior")
    # External tools sometimes emit 1 as a hard-assignment placeholder.
    if (str(getattr(writer[0], "type", "")).lower() == "external"
            and posterior is not None and np.all(posterior == 1)):
        posterior = None

    def lookup(row):
        if not 0 <= row < n or not valid[row]:
            return None
        label = int(labels[row])
        p = float(posterior[row]) if posterior is not None else None
        return dict(class_id=label, pose=float(pose[row]), shift_A=tuple(map(float, shifts[row])),
                    probability=p if p is not None and 0 <= p <= 1 else None,
                    info=planes[label], endpoint=endpoint)

    return lookup
