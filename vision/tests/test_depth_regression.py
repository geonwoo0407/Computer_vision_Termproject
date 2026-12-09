import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from camera import depth_options, depth_to_meters
from depth_regression import compare
from roi_projection import project_xyz
from stereo_geometry import load_calibration


class DepthRegressionTests(unittest.TestCase):
    # Reuse the installed rig's actual R, t and intrinsics; all ranges below are synthetic.
    rig = load_calibration(Path(__file__).resolve().parents[1] /
                           'calibration_results/club_room_2026-12-02/stereo.json')

    def write_csv(self, path, depths, *, board, first_pose=0, outlier=False):
        rows = []
        r, t = self.rig.cam1_from_cam2[:3, :3], self.rig.cam1_from_cam2[:3, 3]
        for pose, distance in enumerate(depths, first_pose):
            for k in range(10):
                z = distance + k*.002
                ray = np.array([-.04+.01*k, -.1, 1.])
                ref = r @ (ray*(1.04*z+.06)) + t
                if outlier and k == 0:
                    ref[0] += .6
                # Emulate already-corrected archives, including a non-identity cam1.
                gain, b = (1., .107) if board else (.97, .08)
                p2 = ray * (gain*z+b)
                p1 = ref * ((1.01*ref[2]+.02) / ref[2])
                cam1_pixel, _ = project_xyz(self.rig, self.rig.serials[0], self.rig.serials[0], ref[None])
                row = {}
                for j, p, a, offset in ((1, p1, 1.01, .02), (2, p2, gain, b)):
                    if board:
                        local = p
                        common = p if j == 1 else r @ p+t
                        row.update({f'cam{j}_common_{axis}_m': n for axis,n in zip('xyz',common)})
                        row.update({f'depth_m_{j}': local[2], f'host_s_{j}': pose+.01*j,
                                    f'depth_offset_m_{j}': offset, f'depth_gain_{j}': a})
                    else:
                        row.update({f'cam{j}_{axis}_m': n for axis,n in zip('xyz',p)})
                        row.update({f'cam{j}_host_s': pose+.01*j, f'cam{j}_depth_offset_m': offset,
                                    f'cam{j}_depth_gain': a})
                u,v = cam1_pixel[0]
                row.update({'u_1': u,'v_1': v} if board else {'cam1_u': u,'cam1_v': v})
                rows.append(row)
        bad = dict(rows[0])
        bad['depth_m_2' if board else 'cam2_z_m'] = 0
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, rows[0])
            writer.writeheader()
            writer.writerows([*rows,bad])

    def test_fixed_extrinsics_mixed_csv_modes_and_independent_validation(self):
        with TemporaryDirectory() as tmp:
            train, test = Path(tmp)/'train.csv', Path(tmp)/'test.csv'
            self.write_csv(train, [1.,1.4,1.9,2.3], board=True, outlier=True)
            self.write_csv(test, [1.2,1.8], board=False, first_pose=8)
            original = self.rig.cam1_from_cam2.copy()
            result = compare(self.rig,[train],[test],baseline_offset_m=.10)
            self.assertEqual(result['training_inliers'],36)
            self.assertEqual(result['training_valid'],40)
            self.assertEqual(result['test_valid'],20)
            coef = result['realsense_depth_linear'][self.rig.serials[1]]
            np.testing.assert_allclose([coef['a'], coef['b']], [1.04,.06], atol=1e-10)
            v = result['validation']
            self.assertLess(v['linear']['max_mm'],1e-8)
            self.assertLess(v['linear']['point_reprojection_cam1']['rmse_px'],1e-8)
            self.assertGreater(v['constant']['rmse_mm'],1.)
            self.assertEqual(sum(row['n'] for row in v['none']['by_sensor_z']),20)
            np.testing.assert_array_equal(original, self.rig.cam1_from_cam2)
            automatic = compare(self.rig,[train],[])
            self.assertEqual(automatic['test_poses'],1)
            self.assertEqual(set(automatic['validation']), {'none', 'linear'})
            self.assertEqual(automatic['test_valid'],10)
            self.write_csv(test, [1.2], board=False)
            with self.assertRaisesRegex(ValueError,'share a capture'):
                compare(self.rig,[train],[test])

    def test_single_distance_rejected(self):
        with TemporaryDirectory() as tmp:
            train, test = Path(tmp)/'a.csv', Path(tmp)/'b.csv'
            self.write_csv(train,[1.,1.,1.],board=True)
            self.write_csv(test,[1.5],board=True,first_pose=5)
            with self.assertRaisesRegex(ValueError,'distances'):
                compare(self.rig,[train],[test])

    def test_runtime_one_model_only_and_invalid_pixels(self):
        cfg = {'realsense_depth_linear': {'rear': {'a': 1.1, 'b': -.05}},
               'realsense_depth_offsets_m': {'rear': .107}}
        for mode, expected in [('none',1.),('linear',1.05)]:
            opts = depth_options(dict(cfg,realsense_depth_mode=mode))
            offsets, gains = opts.get('depth_offsets_m',{}), opts.get('depth_gains',{})
            raw = np.array([0.,np.nan,np.inf,-1.,5.,1000.])
            front = depth_to_meters(raw,.001,offsets.get('front',0.),gains.get('front',1.))
            rear = depth_to_meters(raw,.001,offsets.get('rear',0.),gains.get('rear',1.))
            self.assertAlmostEqual(front[-1],1.)
            self.assertAlmostEqual(rear[-1],expected,places=6)
            np.testing.assert_allclose(rear[:4],front[:4])
            if mode == 'linear':
                self.assertEqual(rear[4],0)
        with self.assertRaisesRegex(ValueError,'requires fitted'):
            depth_options({'realsense_depth_mode':'linear'})
        with self.assertRaisesRegex(ValueError,'linear or none'):
            depth_options(dict(cfg,realsense_depth_mode='constant'))

    def test_pc_and_jetson_default_to_measured_camera_2_model(self):
        vision = Path(__file__).resolve().parents[1]
        report = json.loads((vision / 'calibration_results/club_room_2026-12-02/depth_regression_report.json').read_text())
        for profile in ('config.json', 'config.jetson.json'):
            with self.subTest(profile=profile):
                cfg = json.loads((vision / profile).read_text())
                self.assertEqual(cfg['realsense_depth_mode'], 'linear')
                self.assertNotIn('realsense_depth_offsets_m', cfg)
                self.assertEqual(cfg['realsense_depth_linear'], report['primary']['realsense_depth_linear'])
                opts = depth_options(cfg)
                self.assertEqual(set(opts['depth_gains']), {self.rig.serials[1]})
                self.assertEqual(set(opts['depth_offsets_m']), {self.rig.serials[1]})
