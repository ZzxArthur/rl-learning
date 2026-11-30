"""Independent RGB streams displayed side-by-side on the GUI thread."""

import os
import threading
import time

os.environ.setdefault("OPENCV_VIDEOIO_V4L_SELECT_TIMEOUT", "2")

import cv2
import numpy as np


DEFAULT_GLOBAL_SOURCE = (
    "/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._Dabai_DC1_CC1WC52010P-video-index0"
)
DEFAULT_WRIST_SOURCE = (
    "/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._Dabai_DC1_CC15C52034Z-video-index0"
)


class CameraViews:
    """Open both video nodes and display one annotated window."""

    window_name = "Piper Cameras - q to close"

    def __init__(self, global_source=DEFAULT_GLOBAL_SOURCE, wrist_source=DEFAULT_WRIST_SOURCE):
        self._sources = (str(global_source), str(wrist_source))
        self._labels = ("Global", "Wrist")
        self._frames = [None, None]
        self._status = ["Connecting", "Connecting"]
        self._stop = threading.Event()
        self._window_open = False
        self._workers = [threading.Thread(target=self._receive, args=(index, source), daemon=True)
                         for index, source in enumerate(self._sources)]
        for worker in self._workers:
            worker.start()

    def _receive(self, index, source):
        index_or_path = int(source) if source.isdecimal() else source
        while not self._stop.is_set():
            capture = cv2.VideoCapture(index_or_path, cv2.CAP_V4L2)
            try:
                if capture.isOpened():
                    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    capture.set(cv2.CAP_PROP_FPS, 15)
                    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    while not self._stop.is_set():
                        ok, frame = capture.read()
                        if not ok or frame is None:
                            break
                        self._frames[index] = (time.monotonic(), frame)
                self._status[index] = "Waiting for frames" if capture.isOpened() else "Device unavailable"
            finally:
                capture.release()
            self._stop.wait(1.0)

    def ready(self):
        now = time.monotonic()
        return tuple(sample is not None and now - sample[0] <= 1.0 for sample in self._frames)

    def show(self):
        """Display one frame from each camera, returning False on close or q."""
        if self._stop.is_set():
            return False
        if self._window_open:
            try:
                visible = cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE)
            except cv2.error:
                visible = 0
            if visible < 1:
                self.close()
                return False

        previews = []
        for index, label in enumerate(self._labels):
            sample = self._frames[index]
            if sample is None or time.monotonic() - sample[0] > 1.0:
                frame = np.full((480, 640, 3), 25, dtype=np.uint8)
                cv2.putText(frame, self._status[index], (40, 244), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (175, 175, 175), 2)
            else:
                frame = cv2.resize(sample[1], (640, 480))
            cv2.rectangle(frame, (0, 0), (125, 40), (20, 20, 20), cv2.FILLED)
            cv2.putText(frame, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
            previews.append(frame)

        if not self._window_open:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window_name, sum(frame.shape[1] for frame in previews), 480)
            self._window_open = True
        cv2.imshow(self.window_name, cv2.hconcat(previews))
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            self.close()
            return False
        return True

    def close(self):
        self._stop.set()
        for worker in self._workers:
            worker.join(timeout=3)
        if self._window_open:
            self._window_open = False
            try:
                cv2.destroyWindow(self.window_name)
            except cv2.error:
                # The viewer may have already been closed through the title bar.
                pass


# 本文件主要代码由 AI 助手完成。
