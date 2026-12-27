import copy
import io
import json
import unittest
from pathlib import Path

import cv2
import numpy as np

import anime_enhance as worker


class WorkerUnitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(Path(__file__).parents[1] / "config" / "default.json", encoding="utf-8") as handle:
            cls.default_config = json.load(handle)

    def test_default_configuration_is_valid(self):
        worker.validate_config(copy.deepcopy(self.default_config))

    def test_deep_merge_preserves_unmodified_nested_values(self):
        merged = worker.deep_merge(
            {"upscale": {"scale": 4, "tile": 256}, "output": {"crf": 18}},
            {"upscale": {"tile": 128}},
        )
        self.assertEqual(merged["upscale"], {"scale": 4, "tile": 128})
        self.assertEqual(merged["output"]["crf"], 18)

    def test_source_meeting_smaller_target_skips_super_resolution(self):
        source = {"width": 1430, "height": 720}
        smaller_target = {"width": 1280, "height": 720, "preserve_aspect_ratio": True}
        self.assertTrue(worker.source_meets_target(source, smaller_target))
        self.assertTrue(worker.should_skip_upscale(source, smaller_target))
        larger_target = {"width": 1920, "height": 1080, "preserve_aspect_ratio": True}
        self.assertFalse(worker.source_meets_target(source, larger_target))
        self.assertFalse(worker.should_skip_upscale(source, larger_target))

    def test_native_resolution_still_runs_ai_restoration(self):
        source = {"width": 1920, "height": 1080}
        target = {"width": 1920, "height": 1080, "preserve_aspect_ratio": True}
        self.assertTrue(worker.source_meets_target(source, target))
        self.assertFalse(worker.should_skip_upscale(source, target))

    def test_raw_bgr_pipe_reads_complete_frame(self):
        frame = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
        decoded = worker.read_raw_bgr_frame(io.BytesIO(frame.tobytes()), 3, 2)
        self.assertTrue(np.array_equal(frame, decoded))

    def test_raw_bgr_pipe_rejects_truncated_frame(self):
        with self.assertRaises(RuntimeError):
            worker.read_raw_bgr_frame(io.BytesIO(b"short"), 3, 2)

    def test_fit_frame_preserves_aspect_without_crop(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        fitted = worker.fit_frame(frame, {"width": 1920, "height": 1080, "preserve_aspect_ratio": True, "crop": False})
        self.assertEqual(fitted.shape, (1080, 1920, 3))
        # 16:9 source exactly fills 16:9 target; no black bars or crop.
        self.assertEqual(int(np.count_nonzero(fitted)), 0)

    def test_fit_frame_letterboxes_portrait_source(self):
        frame = np.full((900, 600, 3), 127, dtype=np.uint8)
        fitted = worker.fit_frame(frame, {"width": 1920, "height": 1080, "preserve_aspect_ratio": True, "crop": False})
        self.assertEqual(fitted.shape, (1080, 1920, 3))
        self.assertTrue(np.all(fitted[:, :500] == 0))
        self.assertTrue(np.all(fitted[:, 1420:] == 0))

    def test_temporal_stabilization_leaves_first_frame_unchanged(self):
        frame = np.full((32, 48, 3), 90, dtype=np.uint8)
        result = worker.temporal_stabilize(frame, None, {"temporal_denoise_strength": 0.2, "temporal_consistency_strength": 0.2})
        self.assertTrue(np.array_equal(frame, result))

    def test_temporal_stabilization_does_not_blend_scene_cut(self):
        previous = np.zeros((32, 48, 3), dtype=np.uint8)
        current = np.full((32, 48, 3), 255, dtype=np.uint8)
        result = worker.temporal_stabilize(current, previous, {"temporal_denoise_strength": 0.3, "temporal_consistency_strength": 0.3})
        self.assertTrue(np.array_equal(current, result))

    def test_rife_power_of_two_plan_preserves_target_rate(self):
        self.assertEqual(worker.rife_interpolation_plan(24.0, 120.0), (3, 192))
        self.assertEqual(worker.rife_interpolation_plan(30.0, 120.0), (2, 120))
        self.assertEqual(worker.rife_interpolation_plan(60.0, 120.0), (1, 120))

    def test_postprocess_identity_settings(self):
        frame = np.random.default_rng(7).integers(0, 256, (24, 32, 3), dtype=np.uint8)
        result = worker.postprocess(frame.copy(), {"denoise_strength": 0, "deblur_strength": 0,
            "sharpen_strength": 0, "detail_recovery": 0, "line_art_strength": 0,
            "brightness": 0, "contrast": 1, "saturation": 1, "gamma": 1})
        self.assertTrue(np.array_equal(frame, result))


if __name__ == "__main__":
    unittest.main(verbosity=2)
