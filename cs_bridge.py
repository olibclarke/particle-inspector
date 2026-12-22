# SPDX-License-Identifier: AGPL-3.0-only
"""Adapted for Particle Inspector from Live Picker (cs_bridge.py, a71517e and d3d912b)."""
import contextlib
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import os
import tempfile
from threading import Lock
from types import SimpleNamespace
import warnings
import weakref
import numpy as np

RAW = "micrograph_blob"

DENOISED = "micrograph_blob_denoised"


def ident(value, prefix):
    number = str(value).upper().removeprefix(prefix)
    if not re.fullmatch(r"[1-9][0-9]*", number):
        raise ValueError(f"Expected {prefix} followed by a positive integer")
    return prefix + number


def uid(value):
    if not isinstance(value, str) or not re.fullmatch(r"0|[1-9][0-9]{0,19}", value) or int(value) >= 2**64:
        raise ValueError("Micrograph UIDs must be decimal uint64 strings")
    return value


def positive(value, field):
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"Expected positive finite {field}")
    return value


def read_json(path):
    return Path(path).expanduser().read_text(encoding="utf-8")


@dataclass(frozen=True)
class Login:
    """Select exactly one cryosparc-tools session, including for later batch calls."""
    url: str
    email: str
    failure = "CryoSPARC connection failed. Check the server and VPN, or restart with --login to renew the session."

    def open(self, client_type):
        # Never mix an ambient password, host or different saved account
        # into the selected session, even after that session expires.
        return client_type(base_url=self.url, email=self.email,
                           password=None, host=None, base_port=None)

_login_lock = Lock()


def client(instance_info):
    """Check account, health and version without opening a project or creating jobs."""
    try:
        from cryosparc.tools import CryoSPARC
    except ImportError:
        raise RuntimeError("Install the cryosparc-tools release matching your v5 server") from None
    try:
        # catch_warnings changes process-wide state on Python 3.11/3.12.
        with _login_lock, warnings.catch_warnings():
            # SDK validation warnings can contain values from the token store.
            warnings.filterwarnings("ignore", category=UserWarning, module=r"cryosparc\.auth")
            if isinstance(instance_info, Login):
                cs = instance_info.open(CryoSPARC)
            else:
                settings = json.loads(read_json(instance_info))
                if not (settings.get("host") or settings.get("base_url")):
                    raise ValueError("Missing server in settings")
                cs = CryoSPARC(**settings)
        # test_connection() prints the server URL. Call its health endpoint
        # directly so overlapping requests never swap or close sys.stdout.
        if cs.api.health() != "OK":
            raise RuntimeError()
        version = str(cs.api.config.get_version())
    except Exception:
        if isinstance(instance_info, Login):
            raise RuntimeError(instance_info.failure) from None
        raise RuntimeError("CryoSPARC connection failed. Check --instance-info and the server connection.") from None
    match = re.match(r"v?5\.(\d+)", version)
    if not match:
        raise RuntimeError("Use CryoSPARC v5 with matching tools.")
    return cs, version


def connect(options):
    cs, version = client(options.instance_info)
    print(f"CryoSPARC {version}", flush=True)
    return cs.find_project(options.project)


def columns(ds):
    return set(ds.fields() if hasattr(ds, "fields") else ds.keys())


class OutputChoice(ValueError):
    """Multiple valid groups. Browser probes can request a choice before any image reads."""
    def __init__(self, job, field, groups):
        choices = [dict(endpoint=f"{job.uid}:{key}", count=job.outputs[key].num_items)
                   for key in groups]
        self.prompt = dict(field=field, job=job.uid, choices=choices)
        super().__init__(f"Choose a {job.uid} output. Compatible outputs are " +
                         ", ".join(item["endpoint"] for item in choices))


def source(project, endpoint, kind, required, optional=(), *, field="job", review_ctf=False):
    job_id, _, name = endpoint.partition(":")
    job = project.find_job(ident(job_id, "J"))
    matches = {}
    for group, spec in job.outputs.items():
        present = {slot.name for slot in (*spec.slots, *spec.results)}
        if spec.type == kind and spec.num_items != 0 and set(required) <= present:
            matches[group] = present
    if not name and len(matches) == 1:
        name = next(iter(matches))
    if not name and len(matches) > 1:
        raise OutputChoice(job, field, matches)
    if name not in matches:
        if not matches:
            raise ValueError(f"{job.uid} has no nonempty {kind} output containing {', '.join(required)}.")
        choices = ", ".join(f"{job.uid}:{key}" for key in matches) or "none"
        raise ValueError(f"Select an output containing {', '.join(required)}. Compatible outputs are {choices}")
    slots = [s for s in (*required, *optional) if s in matches[name]]
    if review_ctf and "ctf" in matches[name]:
        # An unavailable optional CTF passthrough need not block review.
        try:
            data = job.load_output(name, slots=slots + ["ctf"])
        except Exception:
            data = job.load_output(name, slots=slots)
    else:
        data = job.load_output(name, slots=slots)
    ids = np.asarray(data["uid"])
    if ids.ndim != 1 or ids.dtype.kind not in "ui" or (ids < 0).any() or np.unique(ids).size != len(ids):
        raise ValueError(f"Invalid or duplicate UIDs in {job.uid}:{name}")
    return SimpleNamespace(job=job, group=name, endpoint=f"{job.uid}:{name}", data=data,
                           rows={str(int(u)): i for i, u in enumerate(ids)} if kind == "exposure" else {})


def geometry(ds, i, slot=RAW):
    shape = np.asarray(ds[slot+"/shape"][i])
    idx = ds[slot+"/idx"][i]
    path = os.fsdecode(ds[slot+"/path"][i])
    pixel = np.asarray(ds[slot+"/psize_A"][i])
    if pixel.ndim or pixel.dtype.kind not in "fiu":
        raise ValueError("Invalid micrograph pixel size")
    pixel = positive(float(pixel), "pixel size")
    if (shape.shape != (2,) or shape.dtype.kind not in "iu" or min(shape) <= 0
            or not path.removeprefix(">") or "\0" in path or not _valid_index(idx)):
        raise ValueError("Invalid micrograph dimensions, path or stack index")
    return dict(file=path, idx=int(idx), native_shape=shape.tolist(), native_psize_A=pixel)


def _valid_index(idx):
    return isinstance(idx, (int, np.integer)) and not isinstance(idx, bool) and idx >= 0


def plane_path(name, root=None):
    """Normalize CryoSPARC paths using metadata only, even on an unmounted client."""
    path = Path(os.fsdecode(name).removeprefix(">"))
    if not path.name or ".." in path.parts or "\0" in str(path):
        raise ValueError("Invalid micrograph path")
    if root is not None and path.is_absolute() and path.is_relative_to(root):
        return path.relative_to(root)
    return path


def same_exposure(row, ds, i, root=None):
    g = geometry(ds, i)
    if (any(row[k] != g[k] for k in ("idx", "native_shape"))
            or plane_path(row["file"], root) != plane_path(g["file"], root)
            or not math.isclose(row["native_psize_A"], g["native_psize_A"], rel_tol=1e-6)):
        raise ValueError(f"Aligned image changed or mismatched for UID {row['uid']}")


def validate_denoised_mapping(root, raw, denoised, *, automatic):
    """Check all exposures, including those outside a limited particle review."""
    def planes(src, slot):
        paths, indices = src.data[slot+"/path"], src.data[slot+"/idx"]
        for uid, i in src.rows.items():
            if not _valid_index(indices[i]):
                raise ValueError(f"Invalid {slot} stack index in {src.endpoint} at source index {i}.")
            yield uid, (plane_path(paths[i], root), int(indices[i]))

    aligned = dict(planes(raw, RAW))
    originals = set(aligned.values())
    if denoised is not raw:
        originals.update(plane for _, plane in planes(denoised, RAW))
    # An entire imported passthrough is just another name for the raw source.
    # Explicit choices, partial aliases and permuted raw planes are ambiguous.
    passthrough, alias, seen = automatic, None, {}
    for uid, plane in planes(denoised, DENOISED):
        i = denoised.rows[uid]
        if plane in seen:
            raise ValueError(f"{denoised.endpoint} uses the same denoised image for source indices "
                             f"{seen[plane]} and {i}. Check the denoised output.")
        seen[plane] = i
        passthrough = passthrough and aligned[uid] == plane
        if plane in originals:
            alias = i
    if alias is not None and not passthrough:
        raise ValueError(f"{denoised.endpoint} points to an aligned raw image at denoised source "
                         f"index {alias}. Check the denoised output.")
    return not passthrough


def check_extent(native, denoised):
    pix = denoised["native_psize_A"]
    fov = np.asarray(native["native_shape"])*native["native_psize_A"]
    if not np.allclose(np.asarray(denoised["native_shape"])*pix, fov, rtol=0, atol=pix*1.001):
        raise ValueError("Denoised and native fields of view disagree. Padded images are unsupported.")


@contextlib.contextmanager
def local_file(project, stored, override):
    """Prefer mounted project files. Fetch one file through the project API if needed."""
    path = Path(stored.removeprefix(">"))
    remote = Path(project.dir)
    if path.is_absolute():
        if path.is_relative_to(remote):
            path = path.relative_to(remote)
        elif path.is_file():
            yield path
            return
        else:
            raise ValueError("Absolute file outside the project is unavailable on this host")
    if ".." in path.parts or not path.name:
        raise ValueError("Invalid project-relative path")
    local = (override.expanduser() if override else remote)/path
    if local.is_file():
        yield local
        return
    with tempfile.TemporaryDirectory() as temp:
        target = Path(temp)/path.name
        project.download_file(path.as_posix(), target)
        yield target

_source_lock = Lock()


def _bin_raw(plane, factor):
    """Average complete native bins using the same float32 sums as NumPy."""
    h, w = plane.shape
    bh, bw = h//factor, w//factor
    bins = np.asarray(plane[:bh*factor, :bw*factor]).reshape(bh, factor, bw, factor)
    # With one output column NumPy can collapse both reduction axes.
    # Unusual layouts and large factors also use the original reduction.
    if (not 2 <= factor <= 8 or bw <= 1 or not plane.flags.c_contiguous
            or plane.dtype.kind not in "fiu" or plane.dtype.itemsize > 4):
        return bins.mean((1, 3), dtype=np.float32)

    out = np.empty((bh, bw), dtype=np.float32)
    # Work in short strips so adjacent column reads reuse the same cache
    # lines, including on half-precision memory-mapped micrographs.
    for start in range(0, bh, 32):
        block = bins[start:start+32]
        if factor == 8:
            # NumPy switches to pairwise summation at eight elements.
            pairs = [np.add(block[..., i], block[..., i+1], dtype=np.float32)
                     for i in range(0, 8, 2)]
            span = (pairs[0] + pairs[1]) + (pairs[2] + pairs[3])
        else:
            span = np.add(block[..., 0], block[..., 1], dtype=np.float32)
            for i in range(2, factor):
                np.add(span, block[..., i], out=span, dtype=np.float32)
        span.sum(axis=1, out=out[start:start+32], dtype=np.float32)
    out /= factor*factor
    return out


class _UnreadableMRC(ValueError):
    """Corrupt or incomplete MRC data. A downloaded copy may need replacing."""


class ClassStack:
    """Keep one project stack available for the review, even on an unmounted client."""

    def __init__(self, project, override):
        self.project, self.override = project, override
        self._context, self._lock = contextlib.ExitStack(), Lock()
        self._name = None
        weakref.finalize(self, self._context.close)

    def __call__(self, info):
        # A remote class stack can contain hundreds of planes. Resolve it once,
        # then mmap just the requested index. Never retain handles across reads.
        with self._lock:
            if self._name != info["file"]:
                self._context.close()
                self._name = None
                with _source_lock:
                    self._path = self._context.enter_context(
                        local_file(self.project, info["file"], self.override))
                self._name = info["file"]
            try:
                return _read_plane(self._path, info, info, 1, False)
            except (OSError, EOFError, _UnreadableMRC):
                # A future retry should be able to fetch the stack again.
                self._context.close()
                self._name = None
                raise


def load_plane(project, info, native, factor, override, denoised=False, *, accelerator=None):
    with contextlib.ExitStack() as stack:
        with _source_lock:
            path = stack.enter_context(local_file(project, info["file"], override))
        return _read_plane(path, info, native, factor, denoised, accelerator=accelerator)


def _read_plane(path, info, native, factor, denoised, *, accelerator=None):
    import mrcfile
    from inspector_pixels import check_pixels
    h, w = native["native_shape"]
    bh, bw = h//factor, w//factor
    if not min(bh, bw):
        raise ValueError("Binning factor exceeds field dimensions")
    name = Path(info["file"]).name
    try:
        handle = mrcfile.mmap(path, mode="r", permissive=True)
    except (ValueError, EOFError, OverflowError, RuntimeWarning) as exc:
        raise _UnreadableMRC(f"Cannot read MRC {name}. Check for a truncated file or invalid header.") from exc
    with handle as f:
        plane, idx = f.data, info["idx"]
        # Permissive MRC reads may return a header without any mapped data.
        if plane is None or not plane.size:
            raise _UnreadableMRC(f"Cannot read MRC data for {name}. Check for a truncated file or invalid header.")
        if plane.dtype.kind not in "fiu":
            raise ValueError(f"Unsupported MRC data type for {name}. Use a real-valued image.")
        if not _valid_index(idx):
            raise ValueError(f"Invalid MRC stack index {idx} for {name}")
        if plane.ndim == 3 and idx < len(plane):
            plane = plane[idx]
        elif plane.ndim != 2 or idx:
            raise ValueError(f"Invalid MRC stack index {idx} for {name}")
        if list(plane.shape) != info["native_shape"] or tuple(int(getattr(f.header, k)) for k in
                ("mapc","mapr","maps")) != (1,2,3):
            raise ValueError(f"MRC shape or axis order disagrees with the source for {name}")
        if denoised:
            check_extent(native, info)
        # Check the selected native plane before cropping incomplete bins or
        # resampling. Geometry and file errors must never look like masked data.
        check_pixels(plane, name)
        if denoised:
            from PIL import Image
            # Full extents map the same physical field. Exclude the same incomplete
            # right and bottom bins as the native image, including fractional pixels.
            box = (0., 0., plane.shape[1]*bw*factor/w, plane.shape[0]*bh*factor/h)
            result = np.asarray(Image.fromarray(np.asarray(plane, dtype=np.float32)).resize(
                (bw,bh), Image.Resampling.LANCZOS, box=box))
        else:
            result = accelerator.bin_raw(plane, factor) if accelerator is not None else None
            if result is None:
                result = _bin_raw(plane, factor)
    check_pixels(result, name)
    return result


def reference_columns(src, alignment):
    # Resolve Dataset columns once. In particular, avoid rebuilding the whole
    # path column for each particle on controllers with lazy string access.
    available = columns(src.data)
    names = ["location/"+name for name in ("micrograph_uid","micrograph_path","micrograph_shape",
             "micrograph_psize_A","center_x_frac","center_y_frac")]
    if "location/micrograph_idx" in available:
        names.append("location/micrograph_idx")
    if alignment:
        names.extend([f"alignments{alignment}/psize_A",f"alignments{alignment}/shift"])
    names.append("uid")
    missing = set(names)-available
    if missing:
        raise ValueError(f"{src.endpoint} is missing " + ", ".join(sorted(missing)))
    data = {key:src.data[key] for key in names}
    ids = np.asarray(data["location/micrograph_uid"])
    if (ids.shape != (len(data["uid"]),) or ids.dtype.kind not in "ui" or np.any(ids < 0)
            or any(len(column)!=len(ids) for column in data.values())):
        raise ValueError("Invalid reference micrograph UIDs")
    data["location/micrograph_uid"] = ids.astype(np.uint64, copy=False)
    return data


def reference_fraction(d, j, info, alignment, *, skip_off_grid=False):
    def value(key):
        return d["location/"+key][j]
    shape = np.asarray(info["native_shape"])
    pix = info["native_psize_A"]
    if (not np.array_equal(value("micrograph_shape"),shape)
            or not math.isclose(float(value("micrograph_psize_A")),pix,rel_tol=1e-6)
            or ("location/micrograph_idx" in d and value("micrograph_idx")!=info["idx"])
            or Path(os.fsdecode(value("micrograph_path")).removeprefix(">")).name
            != Path(info["file"].removeprefix(">")).name):
        raise ValueError("Reference particle image geometry or basename mismatch")
    frac = np.array([value("center_x_frac"), value("center_y_frac")], dtype=np.float64)
    if skip_off_grid and not np.all((frac >= 0) & (frac < 1)):
        return None
    if alignment:
        scale = positive(float(d[f"alignments{alignment}/psize_A"][j]), "alignment pixel size")
        shift = np.asarray(d[f"alignments{alignment}/shift"][j], dtype=np.float64)
        if shift.shape != (2,):
            raise ValueError(f"Expected x and y for each {alignment} alignment shift.")
        frac -= shift*scale/(pix*shape[::-1])
    if not np.all((frac >= 0) & (frac < 1)):
        if skip_off_grid:
            return None
        raise ValueError("Invalid or off-image reference centre")
    return frac.tolist()


def _defocus_pair(df1, df2):
    """Preserve signed Å values. A zero-filled CTF record has no estimate."""
    if not all(isinstance(v, (float, int, np.floating, np.integer)) and not isinstance(v, bool)
               for v in (df1, df2)):
        return {}
    if not math.isfinite(df1) or not math.isfinite(df2) or (df1 == 0 and df2 == 0):
        return {}
    return dict(df1_A=float(df1), df2_A=float(df2))


def validate_manifest(manifest, project):
    if manifest["version"] != 1 or manifest["project"] != project:
        raise ValueError("Wrong project or unsupported manifest")
    if manifest.get("bridge")=="relion":
        job = Path(manifest["job"])
        if (job.is_absolute() or ".." in job.parts or job.suffix.lower()!=".star"
                or manifest["group"]!="micrographs" or Path(project).is_absolute() or ".." in Path(project).parts):
            raise ValueError("Invalid RELION project or STAR file")
    elif ident(manifest["job"],"J") != manifest["job"] or not manifest["group"]:
        raise ValueError("Missing source endpoint")
    images, factor = manifest["images"], manifest["bin"]
    if (not images or type(factor) is not int or factor <= 0
            or len({uid(item["uid"]) for item in images}) != len(images)):
        raise ValueError("Empty images, repeated exposure or invalid bin")
    for item in images:
        dims = item["native_shape"]
        native = positive(item["native_psize_A"], "native pixel size")
        if (len(dims) != 2 or any(type(n) is not int or n < factor for n in dims)
                or item["shape"] != [n//factor for n in dims]
                or not math.isclose(item["psize_A"], native*factor, rel_tol=1e-6)
                or not isinstance(item["file"], str) or not item["file"]
                or type(item["idx"]) is not int or item["idx"] < 0):
            raise ValueError("Invalid manifest geometry or aligned path")
