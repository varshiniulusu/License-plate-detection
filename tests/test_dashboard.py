from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch
import cv2
import numpy as np
from streamlit.testing.v1 import AppTest
from src.media import preview_frame, process_video


class DashboardTests(TestCase):
    def test_invalid_clip(self):
        with self.assertRaises(ValueError):
            preview_frame(b"invalid", ".avi")
        with self.assertRaises(ValueError):
            process_video(b"invalid", ".avi", None, .25, .45, lambda n,total: None)

    def test_camera_start_stop(self):
        frame = np.zeros((80,120,3),np.uint8)
        camera = Mock()
        camera.isOpened.return_value = True
        camera.read.return_value = True, frame
        model = Mock()
        model.process.return_value = frame, [], [], 50.
        with patch("pages.live_detection.engine",return_value=model), patch.object(cv2,"VideoCapture",return_value=camera):
            app = AppTest.from_file(str(Path("app.py")),default_timeout=60).run()
            app.radio[0].set_value("Live detection").run()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            model.process.assert_called()
            app.button[1].click().run()
            camera.release.assert_called_once()
            self.assertFalse(app.exception)

