"""Metadata-only CryoSPARC 2D assignments and upstream template joins."""
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import Mock

import numpy as np

from inspector_class2d import resolve
from inspector_bridge import _alignment_data


def particles(passthrough):
    result = Obj(name="alignments2D", passthrough=passthrough)
    return Obj(type="particle", passthrough="particles", results=[result], slots=[], num_items=3)


def link(uid, output, name=None):
    wire = Obj(name=name, result="alignments2D", version="F", job_uid=uid, output=output)
    return Obj(job_uid=uid, output=output, results=[wire])


def stack(indices):
    n = len(indices)
    return {"uid": np.arange(n), "blob/idx": np.array(indices),
            "blob/path": np.array([b"J1/classes.mrc"] * n),
            "blob/psize_A": np.full(n, 2.25), "blob/shape": np.tile([120, 120], (n, 1)),
            "blob/similarity_idx": np.arange(n)}


class ClassAverageTests(unittest.TestCase):
    def setUp(self):
        self.data = {
            "uid": np.array([2**64-2, 3, 2**63+1], np.uint64),
            "alignments2D/class": np.array([3, 12, 3], np.uint32),
            "alignments2D/pose": np.array([7.1, -.3, 0.]),
            "alignments2D/psize_A": np.array([1.5, 2., 2.5]),
            "alignments2D/shift": np.array([[1, -2], [-1, 3], [0, 0]]),
            "alignments2D/class_posterior": np.array([.85, .7, 1.]),
        }
        template = Obj(type="template", num_items=2)
        self.tables = {"templates_selected": stack([12, 3]), "templates_excluded": stack([0, 1])}
        self.select = Obj(uid="J2", type="select_2D", status="completed", doc=Obj(completed_at=2),
                          outputs={"particles_selected": particles(False), "particles_excluded": particles(False),
                                   "templates_selected": template, "templates_excluded": template},
                          load_output=Mock(side_effect=self.tables.__getitem__))
        self.extract = Obj(uid="J3", type="extract_micrographs_multi", status="completed",
                           doc=Obj(completed_at=3), outputs={"particles": particles(False)},
                           inputs={"particles": Obj(connections=[link("J2", "particles_selected", "alignments2D")])})
        self.source = Obj(uid="J4", type="refine", status="completed", doc=Obj(completed_at=4),
                          outputs={"particles": particles(True)},
                          inputs={"particles": Obj(connections=[link("J3", "particles")])})
        self.jobs = {job.uid: job for job in (self.select, self.extract, self.source)}
        self.project = Obj(find_job=Mock(side_effect=self.jobs.__getitem__))
        self.picks = Obj(job=self.source, group="particles", data=self.data)

    def test_pass_through_extraction_and_select_keep_current_poses(self):
        get = resolve(self.project, self.picks)
        self.assertEqual(get(0), dict(class_id=3, pose=7.1, shift_A=(1.5, -3.), probability=.85,
                                     info=dict(file="J1/classes.mrc", idx=3, native_shape=[120, 120],
                                               native_psize_A=2.25), endpoint="J2:templates_selected"))
        self.assertEqual(get(1)["info"]["idx"], 12)
        self.assertEqual(get(1)["shift_A"], (-2., 6.))
        self.assertEqual(get(2)["probability"], 1.)
        self.assertIsNone(get(-1))
        self.assertIsNone(get(3))
        self.select.load_output.assert_called_once_with("templates_selected")
        self.assertEqual(self.project.find_job.call_count, 2)

    def test_direct_classification_explicit_ids_and_column_vectors(self):
        direct = stack([2, 4])
        direct["class_id"] = np.array([12, 3])
        self.source.type = "class_2D_new"
        self.source.outputs = {"particles": particles(False), "class_averages": Obj(type="template", num_items=2)}
        self.source.load_output = Mock(return_value=direct)
        for name in ("class", "pose", "psize_A", "class_posterior"):
            self.data["alignments2D/" + name] = self.data["alignments2D/" + name][:, None]
        self.data["alignments2D/class_posterior"][:] = 1.
        get = resolve(self.project, self.picks)
        self.assertEqual(get(0)["info"]["idx"], 4)
        self.assertEqual(get(1)["class_id"], 12)
        self.assertEqual(get(1)["probability"], 1.)
        self.project.find_job.assert_not_called()
        self.source.type = "external"
        self.assertIsNone(resolve(self.project, self.picks)(1)["probability"])

    def test_excluded_particles_use_excluded_templates(self):
        self.picks.job, self.picks.group = self.select, "particles_excluded"
        self.data["alignments2D/class"][0] = 0
        self.data["alignments2D/class"][1] = 2**32-1
        get = resolve(self.project, self.picks)
        self.assertEqual(get(0)["endpoint"], "J2:templates_excluded")
        self.assertIsNone(get(1))
        self.assertIsNone(get(2))

    def test_preview_uses_supplied_slot_and_rejects_bad_rows(self):
        self.picks.data = {"uid": self.data["uid"]}
        self.assertIsNone(resolve(self.project, self.picks))
        self.project.find_job.assert_not_called()
        self.data["alignments2D/pose"][0] = np.nan
        self.data["alignments2D/psize_A"][1] = 0
        self.data["alignments2D/class_posterior"][2] = 1.1
        get = resolve(self.project, self.picks, self.data)
        self.assertIsNone(get(0))
        self.assertIsNone(get(1))
        self.assertIsNone(get(2)["probability"])
        del self.data["alignments2D/class_posterior"]
        self.data["alignments2D/weight"] = np.array([.8, .2, .6])
        self.assertIsNone(resolve(self.project, self.picks, self.data)(2)["probability"])

    def test_preview_and_full_review_agree_by_uint64_uid(self):
        self.picks.endpoint = "J4:particles"
        shuffled = {key: values[[2, 0, 1]] for key, values in self.data.items()}
        self.source.load_output = Mock(return_value=shuffled)
        full = resolve(self.project, self.picks, _alignment_data(
            self.project, self.picks, "alignments2D", classes=True))
        self.source.load_output.assert_not_called()
        self.picks.data = {"uid": self.data["uid"][[1, 2]]}
        preview = resolve(self.project, self.picks, _alignment_data(
            self.project, self.picks, "alignments2D", classes=True))
        self.source.load_output.assert_called_once_with("particles", slots=["alignments2D"])
        self.assertEqual(preview(0), full(1))
        self.assertEqual(preview(1), full(2))
        self.assertEqual(preview(0)["class_id"], 12)
        self.assertEqual(preview(1)["class_id"], 3)

    def test_ambiguous_and_stale_lineage_is_unavailable(self):
        connections = self.source.inputs["particles"].connections
        connections.append(link("J8", "particles"))
        self.assertIsNone(resolve(self.project, self.picks))
        connections.pop()
        connections[0].results[0].version = 2
        self.assertIsNone(resolve(self.project, self.picks))
        connections[0] = link("J4", "particles")
        self.assertIsNone(resolve(self.project, self.picks))
        connections[0] = link("J3", "particles")
        self.select.doc.completed_at = 9
        self.assertIsNone(resolve(self.project, self.picks))
        self.select.load_output.assert_not_called()

    def test_live_sdk_model_precedes_legacy_job_doc(self):
        self.source.model = Obj(completed_at=10)
        self.extract.model = Obj(completed_at=12)
        self.assertIsNone(resolve(self.project, self.picks))
        self.select.load_output.assert_not_called()

    def test_rejoined_subsets_share_exact_writer_and_load_only_its_averages(self):
        split = self.jobs["J5"] = Obj(
            uid="J5", type="hetero_refine", status="completed", load_output=Mock(),
            inputs={"particles": Obj(connections=[link("J3", "particles")])},
            outputs={"particles_class_2": particles(True), "particles_class_3": particles(True)})
        self.source.inputs["particles"].connections = [
            link("J5", "particles_class_2"), link("J5", "particles_class_3")]
        get = resolve(self.project, self.picks)
        self.assertEqual(get(1)["endpoint"], "J2:templates_selected")
        self.assertEqual(get(1)["info"]["idx"], 12)
        self.assertEqual(self.project.find_job.call_count, 3)
        self.select.load_output.assert_called_once_with("templates_selected")
        split.load_output.assert_not_called()
        # One rewritten slot in the split breaks the shared provenance.
        split.outputs["particles_class_3"] = particles(False)
        self.assertIsNone(resolve(self.project, self.picks))

    def test_rejoin_rejects_different_writers_or_groups_and_broken_branches(self):
        self.jobs["J8"] = Obj(**{**vars(self.select), "uid": "J8"})
        connections = self.source.inputs["particles"].connections
        for uid, group in [("J8", "particles_selected"), ("J2", "particles_excluded"),
                           ("J4", "particles"), ("J8", "missing")]:
            with self.subTest(uid=uid, group=group):
                connections[:] = [link("J3", "particles"), link(uid, group)]
                self.assertIsNone(resolve(self.project, self.picks))
        self.select.load_output.assert_not_called()

    def test_unknown_or_ambiguous_plane_ids_are_never_inferred_from_row_order(self):
        table = self.tables["templates_selected"]
        table["blob/idx"] = np.array([3, 3])
        self.assertIsNone(resolve(self.project, self.picks))
        table["blob/idx"] = np.array([0, 1])
        self.assertIsNone(resolve(self.project, self.picks))
        table["blob/idx"] = np.array([3, 12])
        table["blob/path"][0] = b"J2/other.mrc"
        self.assertIsNone(resolve(self.project, self.picks))
        self.select.load_output.side_effect = OSError("No longer available")
        self.assertIsNone(resolve(self.project, self.picks))
