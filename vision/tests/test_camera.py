import unittest
from unittest.mock import Mock, patch

import numpy as np

from camera import (FramePacket, InputSourceError, MultiRealSenseSource, RealSenseSource,
                    depth_to_meters, list_realsense_devices)


class CameraDataTests(unittest.TestCase):
    def test_depth_offset_preserves_missing_samples_and_input(self):
        raw = np.array([[0, 1000, 2000]], dtype=np.uint16)
        np.testing.assert_allclose(depth_to_meters(raw, .001, .107), [[0, 1.107, 2.107]])
        np.testing.assert_array_equal(raw, [[0, 1000, 2000]])
        np.testing.assert_array_equal(depth_to_meters(raw, .001), raw.astype(np.float32)*.001)
        invalid = np.array([0., np.nan, np.inf, -1., .05])
        result = depth_to_meters(invalid, 1., -.1)
        self.assertTrue(np.isnan(result[1]))
        self.assertTrue(np.isinf(result[2]))
        np.testing.assert_array_equal(result[[0, 3, 4]], [0., -1., 0.])
        with self.assertRaises(ValueError):
            RealSenseSource(depth_offsets_m={'two': float('nan')})

    def test_depth_offset_uses_actual_device_serial_even_with_auto_selection(self):
        for serial, include_depth, expected in [('two', True, .107), ('one', True, 0.),
                                                ('two', False, 0.)]:
            sdk = Mock()
            profile = sdk.pipeline.return_value.start.return_value
            device = profile.get_device.return_value
            device.get_info.side_effect = lambda key: serial if key == sdk.camera_info.serial_number else '3.2'
            device.first_depth_sensor.return_value.get_depth_scale.return_value = .001
            source = RealSenseSource(include_depth=include_depth, depth_offsets_m={'two': .107})
            with patch.dict('sys.modules', pyrealsense2=sdk):
                with source:
                    self.assertEqual(source.serial, serial)
                    self.assertEqual(source.depth_offset_m, expected)

    def test_discovery_recovers_from_a_usb_control_timeout(self) -> None:
        sdk = Mock()
        query = sdk.context.return_value.query_devices
        query.side_effect = [RuntimeError("Connection timed out"), []]
        with patch.dict("sys.modules", pyrealsense2=sdk), patch("camera.time.sleep"):
            self.assertEqual(list_realsense_devices(), [])
        self.assertEqual(query.call_count, 2)

    def test_persistent_usb_timeout_reports_sdk_error_after_retry(self) -> None:
        sdk = Mock()
        query = sdk.context.return_value.query_devices
        query.side_effect = RuntimeError("UVCIOC_CTRL_QUERY: Connection timed out")
        with patch.dict("sys.modules", pyrealsense2=sdk), patch("camera.time.sleep"):
            with self.assertRaisesRegex(InputSourceError, "after retry: UVCIOC_CTRL_QUERY"):
                list_realsense_devices()
        self.assertEqual(query.call_count, 2)

    def test_frame_packet_optional_rgbd_metadata(self) -> None:
        packet = FramePacket(
            frame=np.zeros((2, 2, 3), dtype=np.uint8),
            timestamp=1.0,
            camera_id="camera_1",
            frame_index=7,
            serial_number="1234",
            color_timestamp_ms=1000.0,
            depth_timestamp_ms=999.5,
        )
        self.assertEqual(packet.serial_number, "1234")
        self.assertEqual(packet.frame_index, 7)
        self.assertEqual(packet.color_timestamp_ms, 1000.0)
        self.assertEqual(packet.depth_timestamp_ms, 999.5)

    def test_multi_source_requires_two_unique_serials(self) -> None:
        with self.assertRaises(ValueError):
            MultiRealSenseSource(["one"])
        with self.assertRaises(ValueError):
            MultiRealSenseSource(["same", "same"])

    def test_multi_source_requires_matching_camera_ids(self) -> None:
        with self.assertRaises(ValueError):
            MultiRealSenseSource(["one", "two"], ["camera_1"])

    def test_close_is_idempotent_after_sdk_already_stopped_pipeline(self):
        source = RealSenseSource('one')
        pipeline = Mock()
        pipeline.stop.side_effect = RuntimeError('stop() cannot be called before start()')
        source._pipeline, source._align = pipeline, object()
        source.close()
        source.close()
        pipeline.stop.assert_called_once()
        self.assertIsNone(source._pipeline)
        self.assertIsNone(source._align)

    def test_unexpected_stop_error_remains_visible_and_state_is_released(self):
        source = RealSenseSource('one')
        pipeline = Mock()
        pipeline.stop.side_effect = RuntimeError('unexpected USB error')
        source._pipeline = pipeline
        with self.assertRaisesRegex(RuntimeError, 'unexpected USB'):
            source.close()
        source.close()
        pipeline.stop.assert_called_once()

    def test_multi_close_cleans_other_camera_and_threads_even_on_stop_error(self):
        source = MultiRealSenseSource(['one', 'two'])
        cameras, threads = [Mock(), Mock()], [Mock(), Mock()]
        cameras[0].close.side_effect = RuntimeError('unexpected USB error')
        source.sources, source._threads = cameras, threads
        with self.assertRaisesRegex(InputSourceError, 'Could not stop 1'):
            source.close()
        for camera in cameras:
            camera.close.assert_called_once()
        for thread in threads:
            thread.join.assert_called_once_with(timeout=2.0)
        self.assertTrue(source._stop_event.is_set())
        self.assertEqual(source._threads, [])

    def test_cleanup_does_not_mask_original_capture_error(self):
        for source in (RealSenseSource('one'), MultiRealSenseSource(['one', 'two'])):
            with patch.object(source, 'close', side_effect=RuntimeError('cleanup error')):
                with self.assertWarnsRegex(UserWarning, 'cleanup failed while handling ValueError'):
                    source.__exit__(ValueError, ValueError('original error'), None)
                with self.assertRaisesRegex(RuntimeError, 'cleanup error'):
                    source.__exit__(None, None, None)

    def test_failed_start_does_not_stop_unstarted_pipeline(self):
        sdk = Mock()
        pipeline = sdk.pipeline.return_value
        pipeline.start.side_effect = RuntimeError('device busy')
        source = RealSenseSource('one')
        with patch.dict('sys.modules', pyrealsense2=sdk):
            with self.assertRaisesRegex(InputSourceError, 'device busy'):
                source.open()
        source.close()
        pipeline.stop.assert_not_called()

    def test_metadata_failure_after_start_stops_pipeline(self):
        sdk = Mock()
        pipeline = sdk.pipeline.return_value
        pipeline.start.return_value.get_device.side_effect = RuntimeError('device removed')
        source = RealSenseSource('one')
        with patch.dict('sys.modules', pyrealsense2=sdk):
            with self.assertRaisesRegex(RuntimeError, 'device removed'):
                source.open()
        pipeline.stop.assert_called_once()
        self.assertIsNone(source._pipeline)

    def test_partial_multi_open_keeps_start_error_if_cleanup_also_fails(self):
        source = MultiRealSenseSource(['one', 'two'])
        cameras = [Mock(), Mock()]
        cameras[0].close.side_effect = RuntimeError('cleanup error')
        cameras[1].open.side_effect = InputSourceError('second camera busy')
        source.sources = cameras
        with self.assertWarnsRegex(UserWarning, 'cleanup after multi-camera open failure'):
            with self.assertRaisesRegex(InputSourceError, 'second camera busy'):
                source.open()
        cameras[0].close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
