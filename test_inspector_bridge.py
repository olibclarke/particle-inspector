"""Exercise Live Picker + Inspector offline, using real temporary MRC micrographs."""
from contextlib import nullcontext
from io import BytesIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import Mock, call, patch

import mrcfile
import numpy as np
from PIL import Image

import cs_bridge as cs
import inspector_log
import particle_inspector as pc
from inspector_bridge import open_connected, endpoint, field_groups, revision_token
from inspector_pixels import UnusableImage


def slot_names(slots):
    return {s if isinstance(s, str) else s["name"] for s in slots}


class Table(dict):
    def fields(self):
        return list(self)

    def prefixes(self):
        return {k.split("/")[0] for k in self if "/" in k}

    def take(self, rows):
        return Table({k: v[rows] for k, v in self.items()})

    def filter_prefixes(self, slots, copy=True):
        return Table({k: v.copy() if copy else v for k, v in self.items()
                      if k == "uid" or k.split("/")[0] in slots})


class Job:
    def __init__(self, uid, name, data):
        self.uid, self.status = uid, "completed"
        self.outputs, self.data = {}, {}
        self.add(name, data)

    def add(self, name, data):
        self.data[name] = data
        types = {"image_stats": "ml_properties", cs.DENOISED: cs.RAW}
        slots = [Obj(name=k, dtype=types.get(k, k)) for k in data.prefixes()]
        kind = "exposure" if cs.RAW in data.prefixes() else "particle"
        self.outputs[name] = Obj(type=kind, slots=[], results=slots, num_items=len(data["uid"]))

    def load_output(self, name, slots=None):
        table = self.data[name]
        return table if slots is None else table.filter_prefixes(slots)


class InspectorBridgeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.raw = Table({
            "uid": np.array([2**64-18, 2**63+13, 54], np.uint64),
            "micrograph_blob/path": np.array([b"raw.mrcs"]*3),
            "micrograph_blob/idx": np.array([1, 0, 2]),
            "micrograph_blob/shape": np.tile([400, 500], (3, 1)),
            "micrograph_blob/psize_A": np.full(3, 1.25),
            "ctf/df1_A": np.array([15400., 12500., 0.]),
            "ctf/df2_A": np.array([15600., 12900., 0.]),
        })
        self.den = self.raw.take([1, 0])
        for key, values in dict(path=[b"den.mrcs"]*2, idx=[1, 0], shape=[[200, 250]]*2, psize_A=[2.5]*2).items():
            self.den[cs.DENOISED + "/" + key] = np.array(values)
        self.picks = Table({
            "uid": np.array([2**64-5, 2**64-6, 27, 2**63+1], np.uint64),
            "location/center_x_frac": np.array([.5, .1, .5, 0.]),
            "location/center_y_frac": np.array([.5, .2, .5, .3]),
            "pick_stats/ncc_score": np.array([.7, .9, np.nan, .11]),
            "blob/path": np.array(["NEVER_READ_THIS.mrcs"]*4, object),
            "blob/idx": np.arange(4),
            "alignments3D/shift": np.tile([2., -1.], (4, 1)),
            "alignments3D/psize_A": np.full(4, 2.5),
            "alignments3D/split": np.array([0, 1, 1, 0]),
            "image_stats/contrast_to_noise_abs": np.array([.4, .3, .1, .2]),
        })
        self.picks["alignments3D/shift"][3] = 0.
        for key in ["uid", "path", "idx", "shape", "psize_A"]:
            self.picks["location/micrograph_" + key] = self.raw[key if key == "uid" else cs.RAW + "/" + key][[1, 0, 1, 0]]
        self.donor = Table({"uid": self.picks["uid"][[2, 0, 1]],
                            "surface2d/masked_ncc": np.array([.9, .5, .7]),
                            "surface2d/scored": np.array([1, 1, 0])})
        self.jobs = {
            "J1": Job("J1", "exposures", self.raw),
            "J2": Job("J2", "picks", self.picks),
            "J3": Job("J3", "cleans", self.den),
            "J4": Job("J4", "scores", self.donor),
        }
        self.external = Mock(uid="J5")
        self.external.run.return_value = nullcontext()
        self.external.connect.return_value = True
        self.external.save_output.side_effect = self.save
        self.project = Obj(dir=self.root, find_job=self.jobs.__getitem__, find_workspace=Mock(),
                           create_external_job=Mock(return_value=self.external))
        connection = patch.object(cs, "connect", return_value=self.project)
        self.connect = connection.start()
        self.addCleanup(connection.stop)
        self.groups = dict(accepted=np.array([0, 2]), rejected=np.array([1]), undecided=np.array([3]),
                           class_empty=np.array([2]))

    def save(self, name, table):
        """Model CryoSPARC passthrough by UID, using only declared input slots."""
        output = {c.kwargs["name"]: c.kwargs for c in self.external.add_output.call_args_list}[name]
        exposure = name.startswith("micrographs_")
        self.assertEqual(output["type"], "exposure" if exposure else "particle")
        self.assertEqual(output["passthrough"], "micrographs" if exposure else "particles")
        self.assertEqual(slot_names(output["slots"]), table.prefixes())
        if exposure:
            inputs = {c.kwargs["name"] for c in self.external.add_input.call_args_list}
            plane = cs.DENOISED if "denoised" in inputs else cs.RAW
            self.assertEqual(output["slots"], [dict(name=plane, dtype=cs.RAW)])
        else:
            self.assertEqual(table.prefixes(), {"location"})
        parent = output["passthrough"]
        source = {c.kwargs["target_input"]: c.kwargs for c in self.external.connect.call_args_list}[parent]
        slots = {c.kwargs["name"]: c.kwargs["slots"] for c in self.external.add_input.call_args_list}[parent]
        data = self.jobs[source["source_job_uid"]].data[source["source_output"]]
        index = {uid: i for i, uid in enumerate(data["uid"])}
        rows = np.array([index[uid] for uid in table["uid"]], np.intp)
        # Overriding a slot replaces it entirely, even if a column is omitted.
        merged = data.take(rows).filter_prefixes(slot_names(slots) - table.prefixes())
        merged.update(table)
        if "J5" not in self.jobs:
            self.jobs["J5"] = Job("J5", name, merged)
        else:
            self.jobs["J5"].add(name, merged)

    def assert_micrographs(self, group, rows, *, den_rows=None):
        """Check every raw column plus any separately linked denoised plane."""
        name = "micrographs_" + group
        saved = self.jobs["J5"].data[name]
        expected = self.jobs["J1"].data["exposures"].take(rows)
        if den_rows is not None:
            den = self.jobs["J3"].data["cleans"].take(den_rows)
            np.testing.assert_array_equal(den["uid"], expected["uid"])
            expected.update({k: v for k, v in den.items() if k.startswith(cs.DENOISED + "/")})
        self.assertEqual(set(saved), set(expected))
        for key, values in expected.items():
            self.assertEqual(saved[key].dtype, values.dtype, key)
            np.testing.assert_array_equal(saved[key], values, err_msg=f"{name}/{key}")
        linked = self.jobs["J5"].data[group]["location/micrograph_uid"]
        np.testing.assert_array_equal(np.sort(saved["uid"]), np.unique(linked))

    def open(self, **kwargs):
        return open_connected("p1", "j2", "J1:exposures", 240., **kwargs)

    def write_stacks(self):
        raw = np.arange(2*400*500, dtype=np.float32).reshape(2, 400, 500)
        den = np.arange(2*200*250, dtype=np.float32).reshape(2, 200, 250)
        for name, stack in (("raw", raw), ("den", den)):
            with mrcfile.new(self.root / (name + ".mrcs"), data=stack):
                pass
        return raw, den

    def test_url_parsing_login_and_choices(self):
        auth = cs.Login("https://host:39000", "person@example.invalid")
        self.assertEqual(endpoint("https://host:39000/browse/P1-W2-J*#job(P1-J2)", "P1", auth.url), "J2")
        self.assertEqual(endpoint("https://host/projects/P1/workspaces/W1/jobs/J2", "P1"), "J2")
        with self.assertRaisesRegex(ValueError, "different"):
            endpoint("https://elsewhere/#job(P1-J2)", "P1", auth.url)
        with self.assertRaisesRegex(ValueError, "P1"):
            endpoint("https://host/#job(P3-J2)", "P1")
        self.jobs["J2"].add("second", self.picks)
        with self.assertRaises(cs.OutputChoice) as choice:
            self.open(instance_info=auth)
        self.assertEqual(choice.exception.prompt["field"], "particles")
        self.assertIs(self.connect.call_args.args[0].instance_info, auth)
        self.project.create_external_job.assert_not_called()

    def test_real_mrc_lazy_source_and_uid_join(self):
        source = self.open(denoised="j3", metrics="j4")
        self.assertEqual(source["sources"], ["raw", "denoised"])
        self.assertEqual(source["uids"], list(map(str, self.picks["uid"])))
        self.assertEqual([m["uid"] for m in source["images"]], list(map(str, self.raw["uid"][:2])))
        np.testing.assert_array_equal(source["fields"], [1, 0, 1, 0])
        np.testing.assert_allclose(source["xy"], [[124.75,99.75],[24.75,39.75],[124.75,99.75],[-.25,59.75]])
        self.assertNotIn("location/micrograph_uid", source["metrics"])
        np.testing.assert_allclose(source["metrics"]["surface2d/masked_ncc"], [.5, np.nan, .9, np.nan])
        np.testing.assert_allclose(source["metrics"]["defocus_A"], [12700, 15500, 12700, 15500])
        self.assertEqual(source["identity"], self.open(denoised="J3:cleans", metrics="J4")["identity"])
        self.assertNotEqual(source["identity"], self.open()["identity"])
        raw, den = self.write_stacks()
        np.testing.assert_array_equal(source["read"](0,"raw"), raw[1].reshape(200,2,250,2).mean((1,3)))
        np.testing.assert_array_equal(source["read"](0,"denoised"), den[0])
        with self.assertRaises(ValueError):
            source["read"](-1,"raw")
        self.project.create_external_job.assert_not_called()

    def test_denoised_planes_cannot_be_shared_or_alias_any_aligned_plane(self):
        path, idx = cs.DENOISED + "/path", cs.DENOISED + "/idx"
        self.den[path] = np.array([">./den.mrcs", str(self.root / "den.mrcs")], object)
        # Same file, distinct stack indices, matched by UID.
        self.assertEqual(self.open(denoised="J3")["sources"], ["raw", "denoised"])
        self.den[idx][:] = 0
        with self.assertRaisesRegex(ValueError, "same denoised image.*0 and 1"):
            self.open(denoised="J3", preview_fields=1)
        # A different UID's aligned plane is still raw, even outside the review.
        self.den[path][0] = ">raw.mrcs"
        self.den[idx][0] = 2
        with self.assertRaisesRegex(ValueError, "aligned raw image"):
            self.open(denoised="J3", preview_fields=1)
        self.den[cs.RAW + "/path"][0] = b"old.mrcs"
        self.den[path][1] = str(self.root / "old.mrcs")
        self.den[path][0] = "den.mrcs"
        with self.assertRaisesRegex(ValueError, "aligned raw image"):
            self.open(denoised="J3", preview_fields=1)
        self.project.create_external_job.assert_not_called()

    def test_automatic_denoising_ignores_only_complete_passthrough(self):
        self.jobs["J1"] = Job("J1", "exposures", self.den)
        path, idx = cs.DENOISED + "/path", cs.DENOISED + "/idx"
        self.den[path] = np.array([">raw.mrcs", str(self.root / "raw.mrcs")], object)
        self.den[idx][:] = self.den[cs.RAW + "/idx"]
        self.assertEqual(self.open()["sources"], ["raw"])
        with self.assertRaisesRegex(ValueError, "aligned raw image"):
            self.open(denoised="J1")
        self.den[idx][:] = self.den[idx][::-1]
        with self.assertRaisesRegex(ValueError, "aligned raw image"):
            self.open()
        self.den[path][0] = "den.mrcs"
        with self.assertRaisesRegex(ValueError, "aligned raw image"):
            self.open(preview_fields=1)
        self.project.create_external_job.assert_not_called()

    def test_invalid_mapping_after_open_refuses_publish_before_job_creation(self):
        source = self.open(denoised="J3", preview_fields=1)
        self.den[cs.DENOISED + "/idx"][0] = 0
        with self.assertRaisesRegex(ValueError, "same denoised image"):
            source["publish"]("W1", {"selected": [0]})
        self.project.create_external_job.assert_not_called()

    def test_malformed_mrc_is_a_structural_failure(self):
        path = self.root / "raw.mrcs"
        self.write_stacks()
        source = self.open()
        with path.open("r+b") as stream:
            stream.truncate(path.stat().st_size - 8)
        with self.assertRaisesRegex(ValueError, "MRC.*raw.mrcs.*truncated") as caught:
            source["read"](0, "raw")
        self.assertNotIsInstance(caught.exception, UnusableImage)
        path.unlink()
        with mrcfile.new(path, data=np.ones((2,400,500), dtype=np.complex64)):
            pass
        with self.assertRaisesRegex(ValueError, "MRC.*raw.mrcs.*real-valued") as caught:
            source["read"](0, "raw")
        self.assertNotIsInstance(caught.exception, UnusableImage)

    def test_masked_planes_are_classified_before_resampling_and_after_binning(self):
        path = self.root / "test.mrc"
        info = dict(file=path.name, idx=0, native_shape=[65, 65], native_psize_A=1.)
        with mrcfile.new(path, data=np.full((65, 65), .1, np.float32)):
            pass
        for kind in ("constant", "near_constant", "nonfinite"):
            with mrcfile.mmap(path, mode="r+") as image:
                if kind == "near_constant":
                    image.data[0, 0] = np.nextafter(np.float32(.1), np.float32(1.))
                if kind == "nonfinite":
                    # Outside the complete bins. The original input is still invalid.
                    image.data[-1, -1] = np.nan
            for denoised in (False, True):
                with self.subTest(kind=kind, denoised=denoised), \
                        self.assertRaisesRegex(UnusableImage, "test.mrc") as caught:
                    cs.load_plane(self.project, info, info, 2, None, denoised)
                self.assertEqual(caught.exception.reason, kind)
        with mrcfile.mmap(path, mode="r+") as image:
            image.data[:] = np.indices((65, 65))[0] % 2
        with self.assertRaises(UnusableImage) as caught:
            cs.load_plane(self.project, info, info, 2, None)
        self.assertEqual(caught.exception.reason, "constant")
        # Genuine, faint variation is valid even after binning.
        with mrcfile.mmap(path, mode="r+") as image:
            image.data[:] = np.arange(65)*1e-16
        self.assertGreater(np.ptp(cs.load_plane(self.project, info, info, 2, None)), 0)

    def test_corrupt_class_download_can_be_retried(self):
        stack = np.arange(2*32*32, dtype=np.float32).reshape(2,32,32)

        def download(_, target):
            if self.project.download_file.call_count == 1:
                target.write_bytes(b"partial")
            else:
                with mrcfile.new(target, data=stack):
                    pass

        self.project.download_file = Mock(side_effect=download)
        read = cs.ClassStack(self.project, None)
        info = dict(file="classes.mrcs", idx=1, native_shape=[32, 32])
        with self.assertRaisesRegex(ValueError, "truncated"):
            read(info)
        np.testing.assert_array_equal(read(info), stack[1])
        self.assertEqual(self.project.download_file.call_count, 2)

    def test_invalid_geometry_precedes_mask_classification(self):
        path = self.root / "blank.mrc"
        info = dict(file=path.name, idx=0, native_shape=[65, 65], native_psize_A=1.)
        with mrcfile.new(path, data=np.zeros((65, 65), np.float32)):
            pass
        for changes in (dict(idx=2), dict(idx=-1), dict(native_shape=[64, 65]), dict(native_psize_A=2.)):
            with self.subTest(changes=changes), self.assertRaises(ValueError) as caught:
                cs.load_plane(self.project, dict(info, **changes), info, 2, None, denoised=True)
            self.assertNotIsInstance(caught.exception, UnusableImage)
        for key, value in [("shape", [[400.5, 500]]*2), ("idx", [.5, 0.]), ("psize_A", [np.nan, 2.5])]:
            with self.subTest(column=key), patch.dict(self.den, {cs.DENOISED + "/" + key: np.array(value)}):
                with self.assertRaises(ValueError):
                    self.open(denoised="J3")

    def test_plane_keys_normalize_project_paths_and_preserve_source_indices(self):
        self.jobs["J1"] = Job("J1", "exposures", self.raw.take([2, 0, 1]))
        self.picks["location/micrograph_path"] = np.array([
            ">raw.mrcs", str(self.root / "raw.mrcs"), "raw.mrcs", ">./raw.mrcs"], object)
        self.den[cs.RAW + "/path"] = np.array([">./raw.mrcs", str(self.root / "raw.mrcs")])
        source = self.open(denoised="J3")
        self.assertEqual([row["source_index"] for row in source["images"]], [1, 2])
        self.assertEqual([row["denoised_source_index"] for row in source["images"]], [1, 0])

    def test_revision_checks_pin_runs_without_loading_image_or_particle_tables(self):
        self.jobs["J1"].doc = dict(completed_count=1, completed_at="before")
        self.jobs["J3"].model = Obj(completed_count=1)
        self.jobs["J4"].model = Obj(completed_count=1)
        before = self.open(denoised="J3", metrics="J4")
        self.assertEqual(before["output_revisions"]["micrographs"], revision_token(self.jobs["J1"], "exposures"))
        with patch.object(self.jobs["J1"], "load_output", side_effect=AssertionError("exposure table")), \
                patch.object(self.jobs["J2"], "load_output", side_effect=AssertionError("particle table")):
            before["verify_revision"]()
        self.jobs["J4"].model.completed_count += 1
        self.assertNotEqual(before["output_revisions"]["metrics"], revision_token(self.jobs["J4"], "scores"))
        with self.assertRaisesRegex(ValueError, "J4:scores changed"):
            before["verify_revision"]()
        with self.assertRaisesRegex(ValueError, "J4:scores changed"):
            before["preview"]({"selected": np.array([0])})
        same = self.open(denoised="J3", metrics="J4")
        self.assertEqual(same["source_revision"], before["source_revision"])
        self.jobs["J1"].doc["completed_at"] = "after"
        with self.assertRaisesRegex(ValueError, "J1:exposures changed"):
            same["verify_revision"]()
        raw = self.open(denoised="J3", metrics="J4")
        self.assertEqual(raw["identity"], same["identity"])
        self.assertNotEqual(raw["source_revision"], same["source_revision"])
        self.jobs["J3"].model.completed_count += 1
        renewed = self.open(denoised="J3", metrics="J4")
        self.assertNotEqual(renewed["source_revision"], raw["source_revision"])
        self.jobs["J2"].status = "running"
        with self.assertRaisesRegex(ValueError, "J2:picks changed"):
            renewed["verify_revision"]()
        self.project.create_external_job.assert_not_called()

    def test_rerun_during_export_validation_blocks_job_creation(self):
        job = self.jobs["J1"]
        job.model = Obj(completed_count=1)
        source = self.open()
        load = job.load_output

        def rerun(name, slots=None):
            if slots is None:
                job.model.completed_count += 1
            return load(name, slots)

        with patch.object(job, "load_output", side_effect=rerun):
            with self.assertRaisesRegex(ValueError, "J1:exposures changed"):
                source["publish"]("W1", {"selected": [1]})
        self.project.create_external_job.assert_not_called()

    def test_directory_is_fetched_once_per_snapshot_and_rechecked_for_publication(self):
        lookup = Mock(return_value=self.root)

        class Project(Obj):
            @property
            def dir(self):
                return lookup()

        self.connect.return_value = Project(find_job=self.project.find_job,
                                            find_workspace=self.project.find_workspace,
                                            create_external_job=self.project.create_external_job)
        raw, den = self.write_stacks()
        source = self.open(denoised="J3")
        lookup.return_value = self.root / "other"
        for i in (0, 1):
            np.testing.assert_array_equal(source["read"](i, "denoised"), den[i])
            expected = raw[1-i].reshape(200, 2, 250, 2).mean((1, 3))
            np.testing.assert_array_equal(source["read"](i, "raw"), expected)
        source["overlay"]("J2:picks")
        lookup.assert_called_once_with()
        other = self.open(denoised="J3")
        self.assertNotEqual(source["identity"], other["identity"])
        with self.assertRaisesRegex(ValueError, "Sources changed"):
            source["publish"]("W1", self.groups)
        self.assertEqual(lookup.call_count, 3)
        self.project.create_external_job.assert_not_called()

    def test_absolute_project_path_respects_mount_and_download_fallback(self):
        self.project.dir = self.root / "remote"
        absolute = bytes(self.project.dir / "raw.mrcs")
        self.raw[cs.RAW + "/path"] = np.repeat(absolute, 3)
        self.picks["location/micrograph_path"] = np.repeat(absolute, 4)
        raw = np.arange(2*400*500, dtype=np.float32).reshape(2, 400, 500)
        expected = raw[1].reshape(200, 2, 250, 2).mean((1, 3))

        def download(path, target):
            self.assertEqual(path, "raw.mrcs")
            with mrcfile.new(target, data=raw):
                pass

        self.project.download_file = Mock(side_effect=download)
        with mrcfile.new(self.root / "raw.mrcs", data=raw):
            pass
        mounted = self.open(project_dir=self.root, preview_fields=1)
        np.testing.assert_array_equal(mounted["read"](0, "raw"), expected)
        self.project.download_file.assert_not_called()
        remote = self.open(preview_fields=1)
        np.testing.assert_array_equal(remote["read"](0, "raw"), expected)
        self.project.download_file.assert_called_once()
        self.assertFalse(self.project.download_file.call_args.args[1].exists())

    def test_read_only_preview_minimal_slots_and_matched_exposure_order(self):
        self.jobs["J1"] = Job("J1", "exposures", self.raw.take([2, 0, 1]))
        self.donor["surface2d/scored"][2] = 1
        job = self.jobs["J2"]
        with patch.object(job, "load_output", wraps=job.load_output) as load:
            source = self.open(preview_fields=1, denoised="J3", metrics="J4", read_only=True)
        self.assertEqual(load.call_args_list, [call("picks", slots=["location", "pick_stats"]),
                                               call("picks", slots=["alignments3D"])])
        self.assertIn("Subset", source["name"])
        self.assertIsNone(source["publish"])
        self.assertEqual(source["uids"], list(map(str, self.picks["uid"][[1, 3]])))
        self.assertEqual([item["uid"] for item in source["images"]], [str(self.raw["uid"][0])])
        np.testing.assert_array_equal(source["fields"], [0, 0])
        np.testing.assert_array_equal(source["metrics"]["Picks on field"], [2, 2])
        np.testing.assert_allclose(source["metrics"]["surface2d/masked_ncc"], [.7, np.nan])
        np.testing.assert_allclose(source["metrics"]["defocus_A"], [15500, 15500])
        self.project.create_external_job.assert_not_called()
        self.project.find_workspace.assert_not_called()

    def test_metadata_variation_uses_joined_preview_rows(self):
        pc.imports()
        self.donor["surface2d/scored"][2] = 1
        full = pc.App(self.open(metrics="J4"), self.root)
        keys = full.metadata()["keys"]
        self.assertNotIn("alignments3D/psize_A", keys)
        self.assertIn("alignments3D/shift_A", keys)
        self.assertIn("surface2d/masked_ncc", keys)
        self.assertIn("defocus_A", keys)
        preview = pc.App(self.open(metrics="J4", preview_fields=1), self.root)
        keys = preview.metadata()["keys"]
        self.assertIn("pick_stats/ncc_score", keys)
        self.assertNotIn("defocus_A", keys)
        self.assertNotIn("surface2d/masked_ncc", keys)
        np.testing.assert_allclose(preview.src["metrics"]["surface2d/masked_ncc"], [.7, np.nan])

    def test_preview_extra_modes_preserve_identity_and_match_by_uid(self):
        launch = dict(preview_fields=1, denoised="J3", alignment="3D")
        job = self.jobs["J2"]
        with patch.object(job, "load_output", wraps=job.load_output) as load:
            before = self.open(**launch)
        load.assert_called_once_with("picks", slots=["location", "alignments3D", "pick_stats"])
        self.picks["alignments2D/shift"] = np.array([[-1., 0.], [-2., 3.], [-1., 0.], [-3., 2.]])
        self.picks["alignments2D/psize_A"] = np.array([1., 5., 4., 2.5])
        job.add("picks", self.picks)
        original = job.load_output

        def shuffled(name, slots):
            table = original(name, slots)
            return table.take([3, 2, 0, 1]) if slots == ["alignments2D"] else table

        with patch.object(job, "load_output", side_effect=shuffled) as load:
            source = self.open(**launch)
        self.assertEqual(load.call_args_list,
                         [call("picks", slots=["location", "alignments3D", "pick_stats"]),
                          call("picks", slots=["alignments2D"])])
        self.assertEqual(source["identity"], before["identity"])
        self.assertEqual(source["alignment"], "3D")
        self.assertEqual(set(source["positions"]), {"stored", "2D", "3D"})
        self.assertFalse(any(k.startswith("alignments2D/") for k in source["metrics"]))
        np.testing.assert_array_equal(source["positions"]["3D"], source["xy"])
        np.testing.assert_allclose(source["positions"]["stored"], [[24.75, 39.75], [-.25, 59.75]])
        np.testing.assert_allclose(source["positions"]["2D"], [[28.75, 33.75], [2.75, 57.75]])
        self.project.create_external_job.assert_not_called()

    def test_optional_alignment_must_be_complete_and_on_grid(self):
        job = self.jobs["J2"]
        original = job.load_output

        def broken(name, slots):
            table = original(name, slots)
            if slots != ["alignments3D"]:
                return table
            if issue == "unavailable":
                raise RuntimeError("Unavailable passthrough")
            if issue == "empty":
                return table.take([])
            if issue == "missing uid":
                return table.take([0, 1, 2])
            if issue == "duplicate uid":
                return table.take([0, 1, 2, 1])
            if issue == "missing scale":
                del table["alignments3D/psize_A"]
            elif issue == "bad shape":
                table["alignments3D/shift"] = np.ones((4, 1))
            elif issue == "invalid shifts":
                table["alignments3D/shift"][1] = [np.nan, 0]
            elif issue == "invalid scale":
                table["alignments3D/psize_A"][3] = 0
            elif issue == "off field":
                table["alignments3D/shift"][3] = [1., 0.]
            return table

        for issue in ("unavailable", "empty", "missing uid", "duplicate uid", "missing scale",
                      "bad shape", "invalid shifts", "invalid scale", "off field"):
            with self.subTest(issue=issue), patch.object(job, "load_output", side_effect=broken):
                source = self.open(preview_fields=1)
                self.assertEqual(source["alignment"], "stored")
                self.assertEqual(set(source["positions"]), {"stored"})
                self.assertEqual(set(source["overlay"]("J2")["positions"]), {"stored"})
        self.project.create_external_job.assert_not_called()

    def test_overlay_without_alignment_slots_uses_only_location(self):
        extra = self.picks.take([0, 2]).filter_prefixes(["location"])
        del extra["location/micrograph_idx"]  # Both reference the first plane.
        job = self.jobs["J6"] = Job("J6", "locations", extra)
        with patch.object(job, "load_output", wraps=job.load_output) as load:
            result = self.open()["overlay"]("J6")
        load.assert_called_once_with("locations", slots=["location"])
        self.assertEqual(result["fields"], [1, 1])
        self.assertEqual(result["positions"], {"stored": [[124.75, 99.75]] * 2})

    def test_alternate_positions_cannot_change_binning(self):
        self.raw[cs.RAW + "/shape"][:, 1] = 501
        self.picks["location/micrograph_shape"][:, 1] = 501
        self.picks["location/center_x_frac"][1] = 500 / 501
        source = self.open(alignment="3D")
        self.assertEqual(source["images"][0]["shape"], [200, 250])
        # Stored x=500 would be in the discarded partial bin, aligned x=496 fits.
        self.assertEqual(set(source["positions"]), {"3D"})
        result = source["overlay"]("J2")
        self.assertEqual(set(result["positions"]), {"3D"})
        np.testing.assert_allclose(result["positions"]["3D"], source["xy"])

    def test_self_overlay_on_preview_retains_source_coordinates(self):
        source = self.open(preview_fields=1, alignment="3D")
        result = source["overlay"]("j2:picks")
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        self.assertEqual(result["name"], "J2:picks")
        self.assertEqual(result["fields"], [0, 0])
        self.assertEqual(result["total"], 4)
        self.assertEqual(result["positions"], {k: v.tolist() for k, v in source["positions"].items()})
        result["positions"]["3D"][0][0] = 1.
        self.assertEqual(source["xy"][0, 0], 22.75)
        self.project.create_external_job.assert_not_called()

    def test_overlay_uses_primary_grid_and_only_shared_fields(self):
        # One field was kept at native resolution because of a primary edge pick.
        self.raw[cs.RAW + "/shape"][:, 1] = 501
        self.picks["location/micrograph_shape"][:, 1] = 501
        self.picks["location/center_x_frac"][1] = 500 / 501
        source = self.open()
        extra = self.picks.take([2, 0, 1, 3])
        extra["uid"] = np.arange(10, 14, dtype=np.uint64)  # Independent picks, same fields.
        extra["location/micrograph_uid"][1] = self.raw["uid"][2]
        extra["location/center_x_frac"][:] = [200/501, np.nan, 400/501, 300/501]
        extra["alignments3D/shift"][1] = np.nan
        extra["location/micrograph_path"] = np.full(4, str(self.root / "raw.mrcs"), object)
        job = self.jobs["J6"] = Job("J6", "more_picks", extra)
        with patch.object(cs, "load_plane", side_effect=AssertionError("Image read")), \
                patch.object(job, "load_output", wraps=job.load_output) as load:
            result = source["overlay"]("6")
        self.assertEqual(load.call_args_list, [call("more_picks", slots=["location"]),
                                               call("more_picks", slots=["alignments3D"])])
        self.assertEqual(result["name"], "J6:more_picks")
        self.assertEqual(result["total"], 4)
        self.assertEqual(result["fields"], [1, 0, 0])
        np.testing.assert_allclose(result["positions"]["stored"], [[99.75, 99.75], [400, 80], [300, 120]])
        np.testing.assert_allclose(result["positions"]["3D"], [[97.75, 100.75], [396, 82], [300, 120]])
        self.project.create_external_job.assert_not_called()

    def test_overlay_rejects_unregistered_metadata_and_incompatible_jobs(self):
        source = self.open()
        for key, bad in [("uid", self.picks["uid"][0]), ("location/micrograph_idx", 1),
                         ("location/micrograph_shape", [500, 400]), ("location/micrograph_psize_A", 2.5),
                         ("location/micrograph_path", "other/raw.mrcs"), ("location/center_y_frac", np.nan)]:
            extra = self.picks.take([0, 2])
            extra["location/micrograph_path"] = extra["location/micrograph_path"].astype(object)
            extra[key][1] = bad
            self.jobs["J6"] = Job("J6", "other", extra)
            with self.subTest(key=key), self.assertRaises(ValueError):
                source["overlay"]("J6")
        extra = self.picks.take([1, 3])
        del extra["location/micrograph_idx"]
        job = self.jobs["J6"] = Job("J6", "other", extra)
        with self.assertRaisesRegex(ValueError, "stack index"):
            source["overlay"]("J6")
        extra["location/micrograph_uid"][:] = self.raw["uid"][2]
        with self.assertRaisesRegex(ValueError, "shares no micrographs"):
            source["overlay"]("J6")
        job.status = "running"
        with self.assertRaisesRegex(ValueError, "completed"):
            source["overlay"]("J6")
        job.add("another", self.picks)
        with self.assertRaises(cs.OutputChoice) as choice:
            source["overlay"]("J6")
        self.assertEqual(choice.exception.prompt["field"], "overlay")
        for bad in ("J1", "J4:scores", "../files", "https://host/#job(P12-J2)"):
            with self.subTest(job=bad), self.assertRaises(ValueError):
                source["overlay"](bad)
        self.project.create_external_job.assert_not_called()

    def test_preview_matches_denoised_subset_and_retains_duplicate_coordinates(self):
        self.jobs["J3"] = Job("J3", "cleans", self.den.take([0]))
        source = self.open(preview_fields=3, denoised="J3", alignment="3D")
        self.assertEqual(source["uids"], list(map(str, self.picks["uid"][[0, 2]])))
        np.testing.assert_allclose(source["xy"], [[122.75, 100.75]] * 2)
        self.assertTrue(callable(source["publish"]))
        self.assertEqual(source["limited_fields"], 1)
        self.jobs["J1"] = Job("J1", "exposures", self.raw.take([2]))
        with self.assertRaisesRegex(ValueError, "No picked micrographs"):
            self.open(preview_fields=1)
        self.project.create_external_job.assert_not_called()

    def test_preview_even_when_all_fields_fit_has_separate_identity(self):
        self.picks = self.picks.filter_prefixes(["location", "pick_stats"])
        self.jobs["J2"] = Job("J2", "picks", self.picks)
        preview, full = self.open(preview_fields=99), self.open()
        self.assertEqual(preview["uids"], full["uids"])
        self.assertTrue(callable(preview["publish"]))
        self.assertEqual(preview["limited_fields"], 2)
        self.assertIsNone(full["limited_fields"])
        self.assertTrue(callable(full["publish"]))
        self.assertNotEqual(preview["identity"], full["identity"])
        self.assertEqual(preview["identity"], self.open(preview_fields=99)["identity"])

    def test_invalid_preview_limit_rejected_before_connecting(self):
        for limit in (0, -2, 1.5, "5", True):
            with self.subTest(limit=limit), self.assertRaisesRegex(ValueError, "positive integer"):
                self.open(preview_fields=limit)
        self.connect.assert_not_called()

    def test_read_only_is_explicit_and_does_not_change_saved_review(self):
        for limit in (1, None):
            with self.subTest(limit=limit):
                locked = self.open(preview_fields=limit, read_only=True)
                writable = self.open(preview_fields=limit)
                self.assertIsNone(locked["publish"])
                self.assertTrue(callable(writable["publish"]))
                self.assertEqual(locked["identity"], writable["identity"])
        self.project.create_external_job.assert_not_called()

    def test_subset_outputs_use_review_uid_order_and_restore_every_slot_only_at_export(self):
        job = self.jobs["J2"]
        original = job.load_output

        def shuffled(name, slots):
            data = original(name, slots)
            return data.take([3, 0, 2, 1]) if "blob" in slots else data

        groups = dict(accepted=[0], rejected=[], undecided=[1], class_good=[0])
        with patch.object(job, "load_output", side_effect=shuffled) as load:
            src = self.open(preview_fields=1, metrics="J4", denoised="J3")
            self.assertEqual(src["uids"], list(map(str, self.picks["uid"][[1, 3]])))
            self.assertEqual(src["preview"](groups), dict(accepted=1, rejected=0, undecided=1, class_good=1))
            self.assertFalse(any("blob" in c.kwargs["slots"] for c in load.call_args_list))
            self.project.create_external_job.assert_not_called()
            self.assertEqual(src["publish"]("W1", groups), "J5")
            self.assertEqual(set(load.call_args.kwargs["slots"]), self.picks.prefixes())
        self.assertIn("Subset · 1 micrograph", self.project.create_external_job.call_args.kwargs["title"])
        self.assertIn("Subset · 1 micrograph", self.external.log.call_args_list[0].args[0])
        self.assertEqual(self.external.connect.call_count, 4)
        for group, subset in groups.items():
            saved = self.jobs["J5"].data[group]
            self.assertEqual(saved.prefixes(), self.picks.prefixes())
            rows = np.array([1, 3])[subset]
            for key, values in self.picks.items():
                np.testing.assert_array_equal(saved[key], values[rows])
            self.assert_micrographs(group, [0] if subset else [], den_rows=[1] if subset else [])

    def test_subset_selected_only_preserves_source_center_and_particle_stack(self):
        src = self.open(preview_fields=1, alignment="3D")
        groups = {"selected": np.array([0], dtype=np.uint32)}
        self.assertEqual(src["preview"](groups), {"selected": 1})
        self.assertEqual(src["publish"]("W2", groups), "J5")
        self.external.add_output.assert_any_call(
            type="particle", name="selected", slots=["location"], passthrough="particles")
        self.assertEqual(set(self.jobs["J5"].data), {"selected", "micrographs_selected"})
        self.assert_micrographs("selected", [0])
        saved = self.jobs["J5"].data["selected"]
        for key, values in self.picks.items():
            np.testing.assert_array_equal(saved[key], values[[1]])
        self.assertIn("Subset · 1 micrograph · Selected only", self.project.create_external_job.call_args.kwargs["title"])
        self.assertIn("Selected only", self.external.log.call_args_list[0].args[0])

    def test_full_selected_only_rejects_empty_unsorted_or_mixed_groups(self):
        src = self.open()
        for rows in ([], [1, 1], [False, 1], [3, 0], [4], [-1], [.1], [[1]], 2):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                src["publish"]("W2", {"selected": rows})
        with self.assertRaises(ValueError):
            src["preview"]({**self.groups, "selected": [1]})
        self.project.find_workspace.assert_not_called()
        self.project.create_external_job.assert_not_called()
        src["publish"]("W2", {"selected": [0, 3]})
        self.assertEqual(set(self.jobs["J5"].data), {"selected", "micrographs_selected"})
        np.testing.assert_array_equal(self.jobs["J5"].data["selected"]["uid"], self.picks["uid"][[0, 3]])
        self.assert_micrographs("selected", [0, 1])

    def test_selected_micrographs_deduplicate_in_aligned_order_and_join_denoised_by_uid(self):
        # The first particle belongs to the second exposure. Adjacent uint64
        # UIDs must remain distinct. A third, unoccupied exposure is excluded.
        self.raw["uid"][:2] = np.array([2**64 - 18, 2**64 - 19], np.uint64)
        self.picks["location/micrograph_uid"] = self.raw["uid"][[1, 0, 1, 0]]
        self.den["uid"] = self.raw["uid"][[1, 0]]
        self.den["ctf/df1_A"][:] = 1.  # The aligned source owns its CTF.
        self.raw["mscope_params/accel_kv"] = np.array([300., 200., 100.], dtype=np.float32)
        self.jobs["J1"].add("exposures", self.raw)
        job = self.jobs["J1"]
        original = job.load_output

        def shuffled(name, slots=None):
            data = original(name, slots)
            return data.take([2, 1, 0]) if slots is None else data

        with patch.object(job, "load_output", side_effect=shuffled) as load:
            with patch.object(cs, "load_plane") as read:
                src = self.open(denoised="J3", preview_fields=2)
                self.assertEqual(src["preview"]({"selected": [0, 1, 2]}), {"selected": 3})
                self.assertNotIn(call("exposures"), load.call_args_list)
                read.assert_not_called()
            self.assertEqual(src["publish"]("W2", {"selected": [0, 1, 2]}), "J5")
            load.assert_any_call("exposures")
        self.assert_micrographs("selected", [0, 1], den_rows=[1, 0])

    def test_selected_micrographs_exclude_unselected_fields_inside_review(self):
        src = self.open(denoised="J3", preview_fields=2)
        self.assertEqual(len(src["images"]), 2)
        src["publish"]("W1", {"selected": [0, 2]})
        self.assert_micrographs("selected", [1], den_rows=[0])

    def test_log_samples_are_bounded_and_retain_review_row_numbers(self):
        fields = np.tile(np.arange(12), 16)
        # Only alternate picks on odd fields are selected, interleaved with other rows.
        selected = np.flatnonzero((fields % 2 == 1) & ((np.arange(len(fields)) // 12) % 2 == 0))
        groups = {"selected": selected}
        exposures = {"micrographs_selected": field_groups(fields, groups)["selected"]}
        samples = list(inspector_log._samples(fields, groups, exposures))
        self.assertEqual(len(samples), 3)
        self.assertEqual(len({field for _, field, _, _ in samples}), 3)
        for name, field, rows, count in samples:
            self.assertEqual(name, "selected")
            self.assertEqual(count, 8)
            self.assertEqual(len(np.unique(rows)), 4)
            self.assertTrue(np.isin(rows, selected).all())
            self.assertTrue((fields[rows] == field).all())

        # Review classes duplicate accepted rows. Each primary group gets a panel,
        # even when two groups refer to the same micrograph.
        fields = np.array([1, 0, 1, 0])
        exposures = {"micrographs_" + k: v for k, v in field_groups(fields, self.groups).items()}
        samples = list(inspector_log._samples(fields, self.groups, exposures))
        self.assertCountEqual([name for name, *_ in samples], ["accepted", "rejected", "undecided"])
        for name, field, rows, count in samples:
            np.testing.assert_array_equal(rows, self.groups[name])
            self.assertTrue((fields[rows] == field).all())

    def test_selected_image_log_reads_only_matching_micrograph_after_confirmation(self):
        self.write_stacks()
        src = self.open(denoised="J3", preview_fields=2, alignment="3D")
        groups = {"selected": [1]}
        with patch.object(cs, "load_plane", wraps=cs.load_plane) as read, \
                patch.object(inspector_log, "_crop", wraps=inspector_log._crop) as crop:
            self.assertEqual(src["preview"](groups), {"selected": 1})
            read.assert_not_called()
            self.project.create_external_job.assert_not_called()
            self.external.log_plot.assert_not_called()
            self.external.set_tile_image.assert_not_called()
            self.assertEqual(src["publish"]("W2", groups), "J5")
        read.assert_called_once()
        info = read.call_args.args[1]
        self.assertEqual((info["file"], info["idx"]), ("den.mrcs", 0))
        crop.assert_called_once()
        np.testing.assert_allclose(crop.call_args.args[1], src["xy"][1])
        self.assert_micrographs("selected", [0], den_rows=[1])
        for upload in (self.external.log_plot, self.external.set_tile_image):
            upload.assert_called_once()
            stream = upload.call_args.args[0]
            self.assertIsInstance(stream, BytesIO)
            with Image.open(BytesIO(stream.read())) as image:
                self.assertEqual(image.format, "PNG")
                image.verify()
        plot = self.external.log_plot.call_args
        self.assertEqual(plot.kwargs["formats"], ["png"])
        self.assertTrue(plot.kwargs["text"])

    def test_image_log_falls_back_to_original_and_uploads_fail_independently(self):
        self.write_stacks()
        # Metadata is intact but the denoised file cannot be used.
        (self.root / "den.mrcs").write_bytes(b"invalid MRC")
        self.external.log_plot.side_effect = RuntimeError("event upload unavailable")
        self.external.set_tile_image.side_effect = RuntimeError("tile upload unavailable")
        src = self.open(denoised="J3")
        with patch.object(cs, "load_plane", wraps=cs.load_plane) as read:
            self.assertEqual(src["publish"]("W1", {"selected": [0, 2]}), "J5")
        self.assertEqual([(c.args[1]["file"], c.args[1]["idx"]) for c in read.call_args_list],
                         [("den.mrcs", 1), ("raw.mrcs", 0)])
        self.external.log_plot.assert_called_once()
        self.external.set_tile_image.assert_called_once()
        warnings = [c.args[0] for c in self.external.log.call_args_list if "Could not" in c.args[0]]
        self.assertTrue(any("event log" in message for message in warnings))
        self.assertTrue(any("thumbnail" in message for message in warnings))
        self.assert_micrographs("selected", [1], den_rows=[0])

    def test_missing_images_preserve_group_outputs_and_warn_in_log(self):
        self.project.download_file = Mock(side_effect=OSError("missing micrograph"))
        self.assertEqual(self.open()["publish"]("W1", self.groups), "J5")
        self.external.log_plot.assert_not_called()
        self.external.set_tile_image.assert_not_called()
        self.assertTrue(any("No sample images" in c.args[0] for c in self.external.log.call_args_list))
        self.assert_micrographs("accepted", [1])
        self.assert_micrographs("rejected", [0])
        self.assert_micrographs("undecided", [0])

    def test_explicit_denoised_source_replaces_original_denoised_slot(self):
        aligned = self.den.take([1, 0])
        aligned[cs.DENOISED + "/path"][:] = b"old.mrcs"
        self.jobs["J1"].add("exposures", aligned)
        src = self.open(denoised="J3")
        src["publish"]("W2", {"selected": [0, 1]})
        self.assert_micrographs("selected", [0, 1], den_rows=[1, 0])
        slots = {c.kwargs["name"]: c.kwargs["slots"] for c in self.external.add_input.call_args_list}
        self.assertEqual(slot_names(slots["micrographs"]), {cs.RAW, "ctf"})
        self.assertEqual(slots["denoised"], [dict(name=cs.DENOISED, dtype=cs.RAW)])

    def test_subset_refuses_inconsistent_full_exposure_read_before_creating_job(self):
        src = self.open(preview_fields=1)
        job = self.jobs["J1"]
        original = job.load_output

        def changed(name, slots=None):
            return original(name, slots) if slots is not None else full

        wrong_plane = self.raw.take([0, 1, 2])
        wrong_plane["micrograph_blob/idx"][0] = 99
        for issue, full in [("missing uid", self.raw.take([1, 2])),
                            ("duplicate uid", self.raw.take([0, 0, 1])),
                            ("missing slot", self.raw.filter_prefixes([cs.RAW])),
                            ("wrong plane", wrong_plane)]:
            with self.subTest(issue=issue), patch.object(job, "load_output", side_effect=changed):
                with self.assertRaises(ValueError):
                    src["publish"]("W2", {"selected": [0]})
        self.project.create_external_job.assert_not_called()

    def test_subset_refuses_changed_preview_alignment_or_job_run(self):
        job = self.jobs["J2"]
        job.model = Obj(completed_count=1, completed_at="before")
        src = self.open(preview_fields=1)
        for key, row, replacement in [("location/center_x_frac", 1, .4), ("pick_stats/ncc_score", 3, .7),
                                      ("alignments3D/shift", (1, 0), 4.)]:
            previous = self.picks[key][row]
            self.picks[key][row] = replacement
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "changed"):
                src["publish"]("W2", {"selected": [0]})
            self.picks[key][row] = previous
        job.model.completed_count += 1
        with self.assertRaisesRegex(ValueError, "changed"):
            src["publish"]("W2", {"selected": [0]})
        self.project.create_external_job.assert_not_called()

    def test_subset_refuses_inconsistent_full_slot_read(self):
        src = self.open(preview_fields=1)
        job = self.jobs["J2"]
        original = job.load_output

        def changed(name, slots):
            data = original(name, slots)
            if "blob" in slots:
                if issue == "missing uid":
                    return data.take([0, 1, 2])
                if issue == "missing slot":
                    return data.filter_prefixes(set(slots) - {"blob"})
                data["location/center_x_frac"][1] = .2
            return data

        for issue in ("missing uid", "missing slot", "wrong center"):
            with self.subTest(issue=issue), patch.object(job, "load_output", side_effect=changed):
                with self.assertRaises(ValueError):
                    src["publish"]("W2", {"selected": [0]})
        self.project.create_external_job.assert_not_called()

    def test_shift_and_publish_all_slots(self):
        source = self.open(alignment="3D", metrics="J4", denoised="J3")
        np.testing.assert_allclose(source["xy"][0], [122.75, 100.75])
        self.assertEqual(source["preview"](self.groups), dict(accepted=2, rejected=1, undecided=1, class_empty=1))
        self.project.create_external_job.assert_not_called()
        self.assertEqual(source["publish"]("w2", self.groups), "J5")
        self.project.create_external_job.assert_called_once_with(
            workspace_uid="W2", title="Particle Inspector · J2:picks")
        self.assertEqual(self.external.connect.call_count, 4)
        self.assertEqual(self.external.add_input.call_count, 4)
        particle_slots = self.external.add_input.call_args_list[0].kwargs["slots"]
        self.assertEqual({item["name"] for item in particle_slots}, self.picks.prefixes())
        self.assertEqual(set(self.jobs["J5"].data),
                         set(self.groups) | {"micrographs_" + k for k in self.groups})
        self.assert_micrographs("accepted", [1], den_rows=[0])
        self.assert_micrographs("rejected", [0], den_rows=[1])
        self.assert_micrographs("undecided", [0], den_rows=[1])
        self.assert_micrographs("class_empty", [1], den_rows=[0])
        saved = self.jobs["J5"].data["accepted"]
        self.assertEqual(saved.prefixes(), self.picks.prefixes())
        np.testing.assert_array_equal(saved["uid"], self.picks["uid"][[0,2]])
        np.testing.assert_array_equal(saved["location/center_x_frac"], [.5, .5])
        np.testing.assert_array_equal(saved["alignments3D/split"], [0,1])
        np.testing.assert_array_equal(saved["alignments3D/psize_A"], [2.5, 2.5])

    def test_mixed_slot_and_result_metadata_survives_publish(self):
        spec = self.jobs["J2"].outputs["picks"]
        spec.slots = [r for r in spec.results if r.name in ("image_stats", "blob")]
        spec.results = [r for r in spec.results if r not in spec.slots]
        source = self.open()
        key = "image_stats/contrast_to_noise_abs"
        np.testing.assert_array_equal(source["metrics"][key], self.picks[key])
        self.assertEqual(source["publish"]("W2", self.groups), "J5")
        slots = self.external.add_input.call_args_list[0].kwargs["slots"]
        self.assertEqual({s["name"] for s in slots}, self.picks.prefixes())

    def test_primary_requires_index_for_nonzero_micrograph_plane(self):
        del self.picks["location/micrograph_idx"]
        with self.assertRaisesRegex(ValueError, "stack index"):
            self.open()
        self.jobs["J2"] = Job("J2", "picks", self.picks.take([0, 2]))
        self.assertEqual(self.open()["fields"].tolist(), [0, 0])
        self.project.create_external_job.assert_not_called()

    def test_auto_denoised_with_particle_defocus_and_2d_shift(self):
        self.jobs["J1"] = Job("J1", "exposures", self.den)
        self.picks["ctf/df1_A"] = np.array([10000., 0., 9300., 0.])
        self.picks["ctf/df2_A"] = np.array([11000., 0., 9500., 0.])
        self.picks["alignments2D/shift"] = np.tile([-1., 2.], (4, 1))
        self.picks["alignments2D/psize_A"] = np.full(4, 5.)
        self.jobs["J2"] = Job("J2", "picks", self.picks)
        source = self.open(alignment="2D")
        self.assertEqual(source["sources"], ["raw", "denoised"])
        np.testing.assert_allclose(source["xy"][0], [126.75, 95.75])
        np.testing.assert_allclose(source["metrics"]["defocus_A"], [10500, 15500, 9400, 15500])
        np.testing.assert_array_equal(source["metrics"]["Picks on field"], [2, 2, 2, 2])
        source["publish"]("W2", self.groups)
        self.assertEqual(self.external.connect.call_count, 2)
        self.assert_micrographs("accepted", [0])
        self.assert_micrographs("rejected", [1])

    def test_avoid_dropping_pick_on_partial_bin(self):
        self.raw[cs.RAW + "/shape"][:,1] = 501
        self.picks["location/micrograph_shape"][:,1] = 501
        self.picks["location/center_x_frac"][1] = 500 / 501
        source = self.open()
        self.assertEqual(source["images"][0]["shape"], [400, 501])
        self.assertEqual(source["images"][1]["shape"], [200, 250])
        np.testing.assert_allclose(source["xy"][1], [500., 80.])

    def test_location_only_and_empty_outputs(self):
        self.picks = self.picks.filter_prefixes(["location"])
        self.jobs["J2"] = Job("J2", "picks", self.picks)
        source = self.open()
        groups = dict(accepted=[], rejected=[], undecided=np.arange(4))
        self.assertEqual(source["preview"](groups)["rejected"], 0)
        source["publish"]("W3", groups)
        self.assertEqual(self.jobs["J5"].outputs["rejected"].num_items, 0)
        self.assertEqual(self.jobs["J5"].data["undecided"].prefixes(), {"location"})
        self.assert_micrographs("accepted", [])
        self.assert_micrographs("rejected", [])
        self.assert_micrographs("undecided", [0, 1])

    def test_invalid_and_changed_sources_do_not_create_job(self):
        source = self.open()
        for changes in [dict(accepted=[0,0]), dict(accepted=[2,0]), dict(accepted=[False,2]),
                        dict(undecided=[4]),
                        dict(rejected=[]), dict(rejected=[0]), dict(class_extra=[2]),
                        dict(class_empty=[1]), dict(class_empty=[-1]), {"unsafe name": [0]}]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                source["publish"]("W1", {**self.groups, **changes})
        for key, row, replacement in [("location/center_x_frac", 1, .11),
                                      ("blob/path", 3, "other.mrcs"),
                                      ("alignments3D/shift", (0, 1), 3.)]:
            previous = self.picks[key][row]
            self.picks[key][row] = replacement
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "changed"):
                source["publish"]("W1", self.groups)
            self.picks[key][row] = previous
        self.project.create_external_job.assert_not_called()

    def test_refuse_metadata_mismatch_and_ambiguous_ids(self):
        cases = [(self.picks, "uid", self.picks["uid"][0]),
                 (self.picks, "location/micrograph_uid", 0),
                 (self.picks, "location/micrograph_path", b"old.mrcs"),
                 (self.picks, "location/micrograph_idx", 5),
                 (self.den, cs.DENOISED + "/psize_A", 10),
                 (self.donor, "uid", self.donor["uid"][0])]
        for data, key, replacement in cases:
            old = data[key][1]
            data[key][1] = replacement
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.open(denoised="J3", metrics="J4")
            data[key][1] = old
        self.project.create_external_job.assert_not_called()

    def test_detect_post_finalization_corruption(self):
        def bad_save(name, table):
            self.save(name, table)
            if name == "accepted":
                self.jobs["J5"].data[name]["alignments3D/split"][:] = 9
        self.external.save_output.side_effect = bad_save
        with self.assertRaisesRegex(RuntimeError, "J5.*alignments3D/split"):
            self.open()["publish"]("W1", self.groups)

    def test_detect_post_finalization_corrupt_exposure_slot(self):
        def bad_save(name, table):
            self.save(name, table)
            if name == "micrographs_selected":
                self.jobs["J5"].data[name][cs.DENOISED + "/idx"][:] = 99
        self.external.save_output.side_effect = bad_save
        with self.assertRaisesRegex(RuntimeError, "J5.*micrographs_selected"):
            self.open(denoised="J3", preview_fields=1)["publish"]("W1", {"selected": [0]})


if __name__ == "__main__":
    unittest.main()
