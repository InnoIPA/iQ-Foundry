# Copyright 2026 Innodisk Corp.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Offline tests: classify eval sampling over many classes, and the qc .pt task check."""

from __future__ import annotations

import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from tool.classify_inference import collect_labeled_images  # noqa: E402
import cli  # noqa: E402
from yolo_models.common import PtTaskMismatch, check_pt_task  # noqa: E402


def make_dataset(root: Path, n_classes: int, per_class: int) -> list[str]:
    names = [f"c{i:04d}" for i in range(n_classes)]
    for name in names:
        (root / name).mkdir()
        for j in range(per_class):
            (root / name / f"{j}.jpg").write_bytes(b"x")
    return names


class CollectLabeledImagesTest(unittest.TestCase):
    def collect(self, n_classes, per_class, max_images):
        with tempfile.TemporaryDirectory() as tmp:
            names = make_dataset(Path(tmp), n_classes, per_class)
            return collect_labeled_images(Path(tmp), names, max_images)

    def test_more_classes_than_budget_covers_the_whole_class_list(self):
        picked = self.collect(1000, 2, 300)
        class_ids = [cid for _, cid in picked]
        self.assertEqual(len(picked), 250)
        self.assertEqual(len(set(class_ids)), len(class_ids))  # one picture per class
        self.assertGreater(max(class_ids), 900)  # not only the first 300 folders
        self.assertEqual(class_ids[:3], [0, 4, 8])  # k = ceil(1000 / 300) = 4

    def test_fewer_classes_than_budget_keeps_round_robin(self):
        picked = self.collect(3, 4, 7)
        self.assertEqual([cid for _, cid in picked], [0, 1, 2, 0, 1, 2, 0])

    def test_classes_equal_to_budget_takes_every_class(self):
        picked = self.collect(5, 2, 5)
        self.assertEqual([cid for _, cid in picked], [0, 1, 2, 3, 4])

    def test_no_limit_takes_everything(self):
        self.assertEqual(len(self.collect(6, 2, None)), 12)


class CheckPtTaskTest(unittest.TestCase):
    def test_same_task_passes(self):
        check_pt_task(SimpleNamespace(task="pose"), "pose")
        check_pt_task(SimpleNamespace(task="detect"), "detect")

    def test_pose_pt_with_default_detect_stops(self):
        with self.assertRaises(ValueError) as ctx:
            check_pt_task(SimpleNamespace(task="pose"), "detect")
        message = str(ctx.exception)
        self.assertIn("pose model", message)
        self.assertIn("Re-run with --task pose", message)

    def test_detect_pt_with_pose_task_stops(self):
        with self.assertRaises(ValueError) as ctx:
            check_pt_task(SimpleNamespace(task="detect"), "pose")
        self.assertIn("Re-run with --task detect", str(ctx.exception))

    def test_type_that_supports_only_detect(self):
        with self.assertRaises(ValueError) as ctx:
            check_pt_task(SimpleNamespace(task="segment"), "detect", supported=("detect",))
        self.assertIn("does not support", str(ctx.exception))

    def test_mismatch_is_a_value_error_of_its_own_type(self):
        with self.assertRaises(PtTaskMismatch) as ctx:
            check_pt_task(SimpleNamespace(task="pose"), "detect")
        self.assertIsInstance(ctx.exception, ValueError)
        with self.assertRaises(PtTaskMismatch):
            check_pt_task(SimpleNamespace(task="segment"), "detect", supported=("detect",))


class QcCliErrorTest(unittest.TestCase):
    def args(self, **overrides):
        values = dict(
            type="yolov26", task="detect", runtime="litert", precision="fp32", model="m.pt",
            calib_dir=None, max_calib=200, qc_head=None, qc_quant_scheme=None, output=None,
        )
        values.update(overrides)
        return SimpleNamespace(**values)

    def test_pt_task_mismatch_is_a_one_line_error(self):
        pipe = mock.Mock()
        pipe.convert.side_effect = PtTaskMismatch(
            "This .pt is a pose model, but the task is detect. Re-run with --task pose."
        )
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            cli, "get_pipeline", return_value=pipe
        ), mock.patch.object(
            cli, "resolve_default_qc_output_path", return_value=str(Path(tmp) / "out" / "m.tflite")
        ):
            with self.assertRaises(SystemExit) as ctx:
                cli._run_qc_mode(self.args())
        message = str(ctx.exception.code)
        self.assertIn("[error] This .pt is a pose model", message)
        self.assertIn("Re-run with --task pose.", message)
        self.assertNotIn("\n", message)

    def test_other_errors_still_raise(self):
        pipe = mock.Mock()
        pipe.convert.side_effect = ValueError("real bug")
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            cli, "get_pipeline", return_value=pipe
        ), mock.patch.object(
            cli, "resolve_default_qc_output_path", return_value=str(Path(tmp) / "m.tflite")
        ):
            with self.assertRaises(ValueError):
                cli._run_qc_mode(self.args())


if __name__ == "__main__":
    unittest.main()
