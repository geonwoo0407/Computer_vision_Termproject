import argparse
import contextlib
import io
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

import multiview
from seat_fusion import Observation


class LiveSmokeTests(unittest.TestCase):
    def test_bounded_run_preserves_fusion_and_closes_camera(self):
        packets = [SimpleNamespace(serial_number="front", received_monotonic=float(i),
                                   camera_id="camera_1", timestamp=float(i),
                                   frame=np.zeros((8, 8, 3), np.uint8)) for i in range(20)]
        source = MagicMock()
        source.__enter__.return_value = source
        source.frames.return_value = iter(packets)
        detector = MagicMock()
        detector.process_packet.return_value = {"detections": [], "processing_time_ms": 5.0}
        fusion = MagicMock()
        config = {"model": "model.engine", "confidence": 0.35, "image_size": 640,
                  "device": "0", "target_classes": ["person"], "realsense_width": 640,
                  "realsense_height": 480, "realsense_fps": 30}
        args = argparse.Namespace(file="unused.npz", config="unused.json", no_display=True,
                                  max_frames=12, profile=True)
        observations = {7: Observation(False, False, "no_change", [])}
        with (patch.object(multiview, "read_views", return_value={"front": {7: object()}}),
              patch.object(multiview, "load_config", return_value=config),
              patch.object(multiview, "RealSenseSource", return_value=source),
              patch.object(multiview, "VisionDetector", return_value=detector),
              patch.object(multiview, "SeatFusion", return_value=fusion),
              patch.object(multiview, "observe_view", return_value=observations),
              patch.object(multiview, "report") as report,
              contextlib.redirect_stdout(io.StringIO()) as output):
            multiview.live(args, None, None)
        self.assertEqual(detector.process_packet.call_count, 12)
        self.assertEqual(fusion.update.call_count, 12)
        self.assertEqual(report.call_count, 12)
        self.assertEqual(fusion.update.call_args.args[:3], ("front", 11.0, observations))
        source.__exit__.assert_called_once()
        detector.draw_detections.assert_not_called()
        self.assertIn("frames=2", output.getvalue())
        self.assertIn("YOLO mean: 5.00 ms", output.getvalue())


if __name__ == "__main__":
    unittest.main()
