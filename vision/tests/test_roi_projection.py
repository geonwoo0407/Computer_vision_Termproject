import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from camera import CameraIntrinsics
import multiview
from roi_projection import project_chair, project_table, project_xyz
from stereo_geometry import StereoCalibration, camera_matrix


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.intr = CameraIntrinsics(640, 480, 500., 500., 320., 240., 'distortion.none', (0.,)*5)
        self.r12 = cv2.Rodrigues(np.array([.02, -.08, .01]))[0]
        self.t12 = np.array([-.12, .01, .02])
        transform = np.eye(4)
        transform[:3, :3] = self.r12.T
        transform[:3, 3] = -self.r12.T @ self.t12
        self.cal = StereoCalibration(('front', 'rear'), dict.fromkeys(('front', 'rear'), self.intr),
                                     transform, {'fps': {'front': 30, 'rear': 30}})
        self.table = [[240, 190], [410, 190], [410, 310], [240, 310]]
        yy, xx = np.indices((480, 640))
        # Known tilted plane: z = 1.5 + 0.15*x + 0.08*y.
        self.depth = (1.5/(1-.15*(xx-320)/500-.08*(yy-240)/500)).astype(np.float32)
        self.references = [np.zeros((480, 640, 3), np.uint8)]*2

    def test_table_projection_matches_independent_known_transform_and_preserves_order(self):
        uv, info = project_table(self.cal, 'front', 'rear', self.table, self.depth)
        rays = np.c_[(np.array(self.table)-[320, 240])/500, np.ones(4)]
        z = 1.5/(1-.15*rays[:, 0]-.08*rays[:, 1])
        expected_xyz = (rays*z[:, None]) @ self.r12.T + self.t12
        expected_uv = expected_xyz[:, :2]/expected_xyz[:, 2, None]*500+[320, 240]
        np.testing.assert_allclose(uv, expected_uv, atol=1e-3)
        np.testing.assert_allclose(info['target_xyz_m'], expected_xyz, atol=1e-5)

    def test_missing_edges_and_minority_background_do_not_control_table_plane(self):
        depth = self.depth.copy()
        depth[190:195, 240:411] = 0
        depth[306:311, 240:411] = 0
        depth[190:311:5, 240:411] += .5
        good, _ = project_table(self.cal, 'front', 'rear', self.table, self.depth)
        robust, quality = project_table(self.cal, 'front', 'rear', self.table, depth)
        np.testing.assert_allclose(robust, good, atol=.01)
        self.assertLess(quality['plane_inlier_fraction'], .9)
        self.assertLess(quality['plane_rmse_m'], .001)

    def test_missing_depth_and_crossed_corners_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'missing'):
            project_table(self.cal, 'front', 'rear', self.table, np.zeros_like(self.depth))
        with self.assertRaisesRegex(ValueError, 'perimeter'):
            project_table(self.cal, 'front', 'rear', [self.table[i] for i in [0, 2, 1, 3]], self.depth)

    def test_outside_target_is_rejected_instead_of_clipping_table(self):
        self.cal.cam1_from_cam2[:3, 3] = [5., 0., 0.]
        with self.assertRaisesRegex(ValueError, 'outside'):
            project_table(self.cal, 'front', 'rear', self.table, self.depth)

    def test_reverse_camera_order_and_points_behind_target(self):
        original = np.array([[.1, .2, 1.5], [-.2, .1, 1.8]])
        measured = original @ self.r12.T + self.t12
        pixels, xyz = project_xyz(self.cal, 'rear', 'front', measured)
        np.testing.assert_allclose(xyz, original, atol=1e-12)
        np.testing.assert_allclose(pixels, original[:, :2]/original[:, 2, None]*500+[320, 240])
        with self.assertRaisesRegex(ValueError, 'behind'):
            project_xyz(self.cal, 'front', 'rear', [[0., 0., -2.]])

    def test_nonzero_target_brown_distortion_is_applied(self):
        distorted = CameraIntrinsics(640, 480, 500., 500., 320., 240.,
                                     'distortion.brown_conrady', (.1, -.01, .001, 0., 0.))
        self.cal.intrinsics['rear'] = distorted
        xyz = np.array([[.2, .1, 1.5], [-.1, .3, 1.8]])
        uv, _ = project_xyz(self.cal, 'front', 'rear', xyz)
        expected = cv2.projectPoints(xyz @ self.r12.T+self.t12, np.zeros(3), np.zeros(3),
                                     camera_matrix(distorted), np.array(distorted.coefficients))[0]
        np.testing.assert_allclose(uv, expected.reshape(-1, 2))

    def test_chair_is_automatic_bounded_estimate_and_missing_depth_is_rejected(self):
        rect, info = project_chair(self.cal, 'front', 'rear', [245, 185, 150, 180], self.depth)
        x, y, w, h = rect
        self.assertTrue(info['approximate'])
        self.assertGreater(w, 4)
        self.assertGreater(h, 4)
        self.assertTrue(0 <= x < x+w <= 640 and 0 <= y < y+h <= 480)
        with self.assertRaisesRegex(ValueError, 'missing'):
            project_chair(self.cal, 'front', 'rear', [245, 185, 150, 180], np.zeros_like(self.depth))

    def test_setup_selects_only_camera1_and_saved_views_work_with_existing_reader(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'auto.npz'
            args = argparse.Namespace(serials=['front', 'rear'], seats=[22], file=path,
                                      stereo=Path(temp)/'stereo.json')
            with (patch.object(multiview, 'capture_projection_reference',
                               return_value=(self.references, [self.depth, self.depth], {'front': 0., 'rear': .107})),
                  patch.object(multiview, 'select_table', return_value=self.table) as table_selector,
                  patch.object(multiview.cv2, 'selectROI', return_value=(245, 185, 150, 180)) as chair_selector,
                  patch.object(multiview, 'review_projected_seat', return_value='accept'),
                  patch.object(multiview.cv2, 'namedWindow'),
                  patch.object(multiview.cv2, 'destroyWindow')):
                multiview.calibrate_projected(args, {}, self.cal)
            table_selector.assert_called_once()
            chair_selector.assert_called_once()
            views = multiview.read_views(path)
            self.assertEqual(set(views), {'front', 'rear'})
            self.assertEqual(set(views['rear']), {22})
            expected, _ = project_table(self.cal, 'front', 'rear', self.table, self.depth)
            np.testing.assert_allclose(views['rear'][22].corners, expected, atol=1e-4)
            from seat_roi import registered_view_rois
            layouts = registered_view_rois(path)
            target = layouts["rear"].seats[0]
            np.testing.assert_allclose(target["desk"], expected, atol=1e-4)
            self.assertEqual(target["seat_id"], "22")
            x, y, w, h = views["rear"][22].chair_region
            np.testing.assert_allclose(target["polygon"], [[x,y],[x+w,y],[x+w,y+h],[x,y+h]])
            with np.load(path, allow_pickle=False) as archive:
                metadata = json.loads(str(archive['projection_metadata']))
                self.assertEqual(metadata['depth_offsets_m']['rear'], .107)
                self.assertTrue(metadata['chair_region_is_estimate'])
                self.assertIn('setup_depth_0', archive.files)

    def test_cancel_during_review_does_not_write_partial_file(self):
        with tempfile.TemporaryDirectory() as temp:
            args = argparse.Namespace(serials=['front', 'rear'], seats=[22], file=Path(temp)/'auto.npz',
                                      stereo=Path(temp)/'stereo.json')
            with (patch.object(multiview, 'capture_projection_reference',
                               return_value=(self.references, [self.depth, self.depth], {})),
                  patch.object(multiview, 'select_table', return_value=self.table),
                  patch.object(multiview.cv2, 'selectROI', return_value=(245, 185, 150, 180)),
                  patch.object(multiview, 'review_projected_seat', side_effect=KeyboardInterrupt),
                  patch.object(multiview.cv2, 'namedWindow')):
                with self.assertRaises(KeyboardInterrupt):
                    multiview.calibrate_projected(args, {}, self.cal)
            self.assertFalse(args.file.exists())

    def test_failed_preview_shows_reason_and_cannot_be_accepted(self):
        error = 'Depth does not form one tabletop plane. Remove objects or select a smaller table ROI.'
        with (patch.object(multiview.cv2, 'imshow'),
              patch.object(multiview.cv2, 'putText') as text,
              patch.object(multiview.cv2, 'waitKey', side_effect=[13, ord('r')])):
            action = multiview.review_projected_seat('test', self.references, 22, [None, None], error)
        self.assertEqual(action, 'retry')
        labels = ' '.join(call.args[1] for call in text.call_args_list)
        self.assertIn('Depth does not form one tabletop plane.', labels)
        self.assertIn('projection FAILED', labels)
        self.assertNotIn('AUTO projected', labels)


if __name__ == '__main__':
    unittest.main()
