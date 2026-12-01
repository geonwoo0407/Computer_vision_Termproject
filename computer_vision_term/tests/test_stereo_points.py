from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from camera import CameraIntrinsics, FramePacket, InputSourceError
from stereo_geometry import load_calibration
import stereo_points as points


class PointGeometryTests(unittest.TestCase):
    def setUp(self):
        self.intr = CameraIntrinsics(640, 480, 600., 600., 320., 240., 'distortion.none', (0.,)*5)
        self.serials = ('front', 'rear')
        self.a = np.array([[-.3, -.2, 1.], [0., -.2, 1.], [.3, -.2, 1.],
                           [-.3, .2, 1.], [.08, .17, 1.], [.3, .2, 1.]])
        self.r = cv2.Rodrigues(np.array([.15, -.25, .07]))[0]
        self.t = np.array([.23, .05, .03])
        self.b = (self.a-self.t) @ self.r
        self.cal = self.fit()

    def fit(self, a=None, b=None):
        return points.fit_points(self.serials, dict.fromkeys(self.serials, self.intr),
                                 self.a if a is None else a, self.b if b is None else b,
                                 dict.fromkeys(self.serials, 30), dict.fromkeys(self.serials, .001))

    def test_planar_points_recover_metric_transform_and_reload(self):
        np.testing.assert_allclose(self.cal.cam1_from_cam2[:3, :3], self.r, atol=1e-12)
        np.testing.assert_allclose(self.cal.cam1_from_cam2[:3, 3], self.t, atol=1e-12)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'points.json'
            self.cal.save(path)
            loaded = load_calibration(path)
            with self.assertRaises(FileExistsError):
                self.cal.save(path)
        np.testing.assert_allclose(loaded.transform_to_common_frame('rear', self.b[2]), self.a[2])
        loaded.check_profile('front', self.intr, 30)
        with self.assertRaises(ValueError):
            loaded.check_profile('front', self.intr, 60)
        self.assertEqual(loaded.metadata['independent_validation'], 'required_separate_report')

    def test_four_points_recover_transform_and_three_are_rejected(self):
        indices = [0, 2, 3, 5]
        calibration = self.fit(a=self.a[indices], b=self.b[indices])
        self.assertEqual(calibration.metadata['point_count'], 4)
        np.testing.assert_allclose(calibration.cam1_from_cam2, self.cal.cam1_from_cam2, atol=1e-12)
        with self.assertRaisesRegex(ValueError, 'at least 4'):
            self.fit(a=self.a[[0, 2, 3]], b=self.b[[0, 2, 3]])

    def test_default_point_count_and_validation_labels(self):
        with (patch.object(points.sys, 'argv', ['stereo_points.py', 'capture', 'new.json', '--serials', 'a', 'b']),
              patch.object(points, 'run') as run, patch.object(points.cv2, 'destroyAllWindows')):
            points.main()
        self.assertEqual(run.call_args.args[0].points, 4)
        with (patch.object(points.sys, 'argv', ['stereo_points.py', 'validate', 'new.json', '--csv', 'new.csv']),
              patch.object(points, 'run') as run, patch.object(points.cv2, 'destroyAllWindows')):
            points.main()
        self.assertEqual(run.call_args.args[0].first_label, 5)

    def test_noisy_depth_recovery_and_wrong_correspondence_rejection(self):
        random = np.random.default_rng(42)
        fit = self.fit(b=self.b+random.normal(0, .001, self.b.shape))
        np.testing.assert_allclose(fit.cam1_from_cam2[:3, 3], self.t, atol=.01)
        self.assertLess(fit.metadata['fit_max_error_m'], .005)
        wrong = self.b.copy()
        wrong[[0, 4]] = wrong[[4, 0]]
        with self.assertRaisesRegex(ValueError, 'Fit max error'):
            self.fit(b=wrong)

    def test_degenerate_duplicate_small_and_invalid_points_are_rejected(self):
        line = np.array([[x, 0., 1.] for x in np.linspace(0, .5, 6)])
        duplicate = self.a.copy()
        duplicate[1] = duplicate[0]
        for invalid in (line, duplicate, self.a*.01, self.a[:3], self.a*np.nan, -self.a):
            with self.subTest(points=invalid), self.assertRaises(ValueError):
                self.fit(a=invalid)
        with self.assertRaises(ValueError):
            self.fit(b=np.vstack([self.b, self.b[0]+.1]))

    def test_depth_patch_uses_temporal_median_and_rejects_holes_edges(self):
        depth = np.full((15, 480, 640), 1.25, np.float32)
        depth[0] = 0
        xyz, stats = points.measure_point(depth, self.intr, (380, 210))
        np.testing.assert_allclose(xyz, [.125, -.0625, 1.25])
        self.assertEqual(stats['valid_frames'], 14)
        self.assertAlmostEqual(stats['spread_m'], 0.)
        self.assertEqual(stats['patch_size'], 5)
        depth[:10] = 0
        with self.assertRaisesRegex(ValueError, 'valid depth'):
            points.measure_point(depth, self.intr, (380, 210))
        depth[:] = 1.
        depth[:, :, 380:] = 2.
        with self.assertRaisesRegex(ValueError, 'varies too much'):
            points.measure_point(depth, self.intr, (380, 210))
        for uv in ((0, 0), (640, 10), (np.nan, 20)):
            with self.assertRaises(ValueError):
                points.measure_point(depth, self.intr, uv)

    def test_stable_center_survives_outer_spread_without_relaxing_limit(self):
        depth = np.ones((15, 480, 640), np.float32)
        # A sloping surface plus 10 mm temporal drift resembles the reported case.
        for index, shift in enumerate(np.linspace(-.005, .005, 15)):
            depth[index, 238:243, 318:323] = 1.+np.arange(-2, 3)*.01+shift
        xyz, stats = points.measure_point(depth, self.intr, (320, 240))
        self.assertGreater(stats['outer_spread_m'], .03)
        self.assertLessEqual(stats['spread_m'], .03)
        self.assertEqual(stats['patch_size'], 3)
        np.testing.assert_allclose(xyz, [0., 0., 1.], atol=1e-6)

    def test_smaller_patch_still_rejects_temporal_drift_and_missing_center(self):
        depth = np.ones((15, 480, 640), np.float32)
        for index, shift in enumerate(np.linspace(0., .08, 15)):
            depth[index] += shift
        with self.assertRaisesRegex(ValueError, '3x3: Depth varies too much'):
            points.measure_point(depth, self.intr, (320, 240))
        depth[:] = 1.
        depth[:, 238:243, 318:323] = 1.+np.arange(-2, 3)*.02
        depth[:, 240, 320] = 0.
        with self.assertRaisesRegex(ValueError, '3x3: Too few valid depth'):
            points.measure_point(depth, self.intr, (320, 240))

    def test_validation_uses_unused_points_and_does_not_refit(self):
        a = np.array([[-.15, -.06, 1.], [.17, -.07, 1.], [.05, .12, 1.02]])
        b = (a-self.t) @ self.r
        pixels = [[(200, 200)]*3]*2
        stats = [[dict(depth_m=1.)]*3]*2
        packets = [SimpleNamespace(received_monotonic=5., depth_offset_m=0.)]*2
        saved = self.cal.cam1_from_cam2.copy()
        rows = points.validation_rows(self.cal, (a, b+[.01, 0, 0]), pixels, stats, packets)
        np.testing.assert_allclose([row['error_mm'] for row in rows], [10.]*3)
        np.testing.assert_array_equal(self.cal.cam1_from_cam2, saved)
        with self.assertRaisesRegex(ValueError, 'NEW validation'):
            points.validation_rows(self.cal, (self.a[[0, 2, 3]], self.b[[0, 2, 3]]), pixels, stats, packets)

    def packet(self, serial, timestamp, depth=True):
        return FramePacket(np.zeros((480, 640, 3), np.uint8), timestamp, serial, 0,
                           depth_m=np.ones((480, 640), np.float32) if depth else None,
                           serial_number=serial, received_monotonic=timestamp, intrinsics=self.intr)

    def test_validation_accepts_line_or_narrow_points_but_still_rejects_invalid_data(self):
        pixels, stats = [[(200, 200)]*3]*2, [[dict(depth_m=1.)]*3]*2
        packets = [SimpleNamespace(received_monotonic=5., depth_offset_m=0.)]*2
        saved = self.cal.cam1_from_cam2.copy()
        for a in (np.array([[-.15, 0., 1.], [0., 0., 1.], [.15, 0., 1.]]),
                  np.array([[-.05, 0., 1.], [0., .02, 1.], [.05, 0., 1.]])):
            b = (a-self.t) @ self.r
            rows = points.validation_rows(self.cal, (a, b), pixels, stats, packets)
            np.testing.assert_allclose([row['error_mm'] for row in rows], 0., atol=1e-9)
            for invalid in (a*np.nan, -a, np.repeat(a[:1], 3, axis=0)):
                with self.assertRaises(ValueError):
                    points.validation_rows(self.cal, (invalid, b), pixels, stats, packets)
        np.testing.assert_array_equal(self.cal.cam1_from_cam2, saved)

    def test_burst_rejects_stale_skewed_frames_and_never_reuses_frames(self):
        stream = [self.packet('front', 8.), self.packet('rear', 10.),
                  self.packet('front', 10.), self.packet('rear', 10.01), self.packet('front', 10.01)]
        with patch.object(points.time, 'monotonic', return_value=10.02):
            pairs = points.collect_burst(iter(stream), self.serials, samples=2)
        self.assertEqual(len({id(p) for pair in pairs for p in pair}), 4)
        self.assertTrue(all(p.received_monotonic >= 10 for pair in pairs for p in pair))
        with patch.object(points.time, 'monotonic', return_value=10.):
            with self.assertRaisesRegex(ValueError, 'RGB-aligned depth'):
                points.collect_burst(iter([self.packet('front', 10., False), self.packet('rear', 10.)]), self.serials)
            with self.assertRaises(InputSourceError):
                points.collect_burst(iter([]), self.serials)

    def test_click_selection_enforces_left_right_order_and_measures_depth(self):
        pairs = [[self.packet(s, 10.) for s in self.serials] for _ in range(5)]
        callback = None
        def set_callback(window, handler):
            nonlocal callback
            callback = handler
        locations = [(200, 160), (440, 160), (440, 320), (200, 320)]
        def click_all(delay):
            # An out-of-order click on camera 2 must not become marker 1.
            callback(cv2.EVENT_LBUTTONDOWN, 650, 20, 0, None)
            for x, y in locations:
                callback(cv2.EVENT_LBUTTONDOWN, x, y, 0, None)
                callback(cv2.EVENT_LBUTTONDOWN, x+640, y, 0, None)
            return 13
        with (patch.object(points.cv2, 'namedWindow'), patch.object(points.cv2, 'imshow'),
              patch.object(points.cv2, 'setMouseCallback', side_effect=set_callback),
              patch.object(points.cv2, 'waitKey', side_effect=click_all)):
            pixels, xyz, stats = points.select_points(pairs, 4)
        self.assertEqual(pixels, [locations, locations])
        np.testing.assert_allclose(xyz[0], xyz[1])
        self.assertEqual(len(stats[0]), 4)

    def test_bad_depth_reports_camera_and_marker_and_allows_recapture(self):
        pairs = [[self.packet(s, 10.) for s in self.serials] for _ in range(5)]
        for pair in pairs:
            pair[1].depth_m[:, 320:] = 2.
        callback = None
        def set_callback(window, handler):
            nonlocal callback
            callback = handler
        def click_bad_point(delay):
            callback(cv2.EVENT_LBUTTONDOWN, 320, 240, 0, None)
            callback(cv2.EVENT_LBUTTONDOWN, 960, 240, 0, None)
            return ord('c')
        with (patch.object(points.cv2, 'namedWindow'), patch.object(points.cv2, 'imshow'),
              patch.object(points.cv2, 'setMouseCallback', side_effect=set_callback),
              patch.object(points.cv2, 'waitKey', side_effect=click_bad_point),
              redirect_stdout(StringIO()) as output):
            result = points.select_points(pairs, 4)
        self.assertIsNone(result)
        self.assertIn('Camera 2, marker 1', output.getvalue())
        self.assertIn('spread=1000.0 mm', output.getvalue())
        self.assertIn('frame drift=0.0 mm', output.getvalue())
        self.assertIn('C then F', output.getvalue())

    def test_capture_ui_saves_compatible_file_and_closes_stream(self):
        source = MagicMock()
        source.__enter__.return_value = source
        source.sources = [SimpleNamespace(serial=s, fps=30, depth_scale_m=.001, depth_offset_m=0.)
                          for s in self.serials]
        packets = [self.packet(s, time.monotonic()) for _ in range(2) for s in self.serials]
        source.frames.return_value = iter(packets)
        pixels = [[(200, 200)]*4]*2
        stats = [[dict(depth_m=1.)]*4]*2
        config = dict(realsense_width=640, realsense_height=480, realsense_fps=30)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'fit.json'
            args = SimpleNamespace(mode='capture', file=path, config='unused', serials=self.serials,
                                   points=4, first_label=1, max_error_mm=30)
            with (patch.object(points, 'load_config', return_value=config),
                  patch.object(points, 'list_realsense_devices', return_value=[SimpleNamespace(serial_number=s) for s in self.serials]),
                  patch.object(points, 'MultiRealSenseSource', return_value=source),
                  patch.object(points, 'collect_burst', return_value=[packets[:2]]*15),
                  patch.object(points, 'select_points', return_value=(pixels, (self.a[[0, 2, 3, 5]], self.b[[0, 2, 3, 5]]), stats)),
                  patch.object(points.cv2, 'imshow'),
                  patch.object(points.cv2, 'waitKey', side_effect=[ord('f'), ord('s')]),
                  redirect_stdout(StringIO())):
                points.run(args)
            loaded = load_calibration(path)
            self.assertEqual(len(list(Path(temp).glob('fit.capture-*.npz'))), 1)
        np.testing.assert_allclose(loaded.cam1_from_cam2, self.cal.cam1_from_cam2, atol=1e-12)
        source.__exit__.assert_called_once()

    def test_evidence_preserves_raw_depth_pixels_and_failed_fit_inputs(self):
        pairs = [[self.packet(s, 10.) for s in self.serials] for _ in range(5)]
        indices = [0, 2, 3, 5]
        xyz = (self.a[indices], self.b[indices][[1, 0, 2, 3]])
        pixels = [[(200, 160), (440, 160), (440, 320), (200, 320)]]*2
        stats = [[dict(depth_m=1.)]*4]*2
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(StringIO()) as output:
            args = SimpleNamespace(file=Path(temp)/'failed.json', mode='capture', first_label=1)
            path = points.save_evidence(args, pairs, pixels, xyz, stats,
                                        dict.fromkeys(self.serials, 30), dict.fromkeys(self.serials, .001))
            with self.assertRaisesRegex(ValueError, 'Fit max error'):
                self.fit(a=xyz[0], b=xyz[1])
            self.assertFalse(args.file.exists())
            with np.load(path, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved['xyz2'], xyz[1])
                np.testing.assert_array_equal(saved['depth1'], np.stack([p[0].depth_m for p in pairs]))
                self.assertEqual(json.loads(str(saved['metadata']))['pixels'][0][0], [200, 160])
            self.assertEqual(cv2.imread(str(path.with_suffix('.png'))).shape, (480, 1280, 3))
        self.assertIn('Diagnostic capture saved:', output.getvalue())
        self.assertIn('Markers 1-2:', output.getvalue())


if __name__ == '__main__':
    unittest.main()
