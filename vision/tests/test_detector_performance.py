import contextlib
import io
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from detector import VisionDetector


class DetectorPerformanceTests(unittest.TestCase):
    def model(self):
        model = Mock()
        model.names = {0: 'person', 1: 'chair'}
        model.predict.return_value = [SimpleNamespace(boxes=None)]
        model.track.return_value = [SimpleNamespace(boxes=None)]
        model.predictor.model = SimpleNamespace(device='cpu', fp16=False)
        return model

    def test_optional_nms_keeps_tracking_and_reports_backend_only_once(self):
        model = self.model()
        yolo = Mock(return_value=model)
        with patch.dict('sys.modules', ultralytics=SimpleNamespace(YOLO=yolo), torchvision=SimpleNamespace()):
            detector = VisionDetector(tracker='botsort.yaml', compiled_nms=True)
        with contextlib.redirect_stderr(io.StringIO()) as output:
            for _ in range(2):
                result = detector.process_frame(np.zeros((32, 32, 3), np.uint8), 'camera_1', 1.)
        self.assertEqual(model.track.call_count, 2)
        model.predict.assert_not_called()
        self.assertTrue(model.track.call_args.kwargs['persist'])
        self.assertEqual(model.track.call_args.kwargs['tracker'], 'botsort.yaml')
        self.assertEqual(result['detections'], [])
        self.assertEqual(output.getvalue().count('YOLO backend='), 1)

    def test_default_cpu_detector_does_not_require_torchvision(self):
        model = self.model()
        with patch.dict('sys.modules', ultralytics=SimpleNamespace(YOLO=Mock(return_value=model)), torchvision=None):
            detector = VisionDetector()
        with contextlib.redirect_stderr(io.StringIO()):
            detector.process_frame(np.zeros((32, 32, 3), np.uint8), 'camera_1', 1.)
        model.predict.assert_called_once()
        model.track.assert_not_called()


if __name__ == '__main__':
    unittest.main()
