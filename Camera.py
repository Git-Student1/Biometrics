import threading
import uuid
from typing import Callable

import cv2
import os

import numpy as np


class Camera:
    def __init__(self):
        self.__camera_cap = None

        self.__camera_options: dict[
            str,
            Callable[[np.ndarray], None]
        ] = {}

        self.__latest_camera_frame: np.ndarray | None = None
        self.__camera_lock = threading.Lock()

        self.__camera_active = False
        self.__camera_title: str | None = None
        self.__camera_key_hints: str | None = None

    def camera_user_interaction(
            self,
            text: str,
            options: dict[str, Callable[[np.ndarray], None]],
            key_hints: str | None = None,
    ) -> None:
        """
        Register the camera interaction.
        """

        with self.__camera_lock:

            cap = self.__camera_cap
            # Find a camera only when no valid camera exists.
            if cap is None or not cap.isOpened():
                cap = self.find_cap()

        if cap is None or not cap.isOpened():
            raise RuntimeError(
                "Could not find camera. Check camera access."
            )

        self.__camera_cap = cap
        self.__camera_options = options
        self.__camera_title = text
        self.__camera_key_hints = key_hints
        self.__camera_active = True

        if key_hints:
            print(key_hints)

    def __read_camera_frame(self) -> np.ndarray | None:
        """
        Returns one camera frame.
        """
        if (
                not self.__camera_active
                or self.__camera_cap is None
                or not self.__camera_cap.isOpened()
        ):
            return None

        success, frame = self.__camera_cap.read()

        if not success:
            return None

        height, width = frame.shape[:2]

        # Equivalent to frame[120:370, 200:450], but safely bounded.
        top = min(120, height)
        left = min(200, width)
        bottom = min(top + 250, height)
        right = min(left + 250, width)

        frame = frame[top:bottom, left:right]

        if frame.size == 0:
            return None

        # prevent access issues from reading of same frame from multiple threads
        with self.__camera_lock:
            self.__latest_camera_frame = frame.copy()

        return frame

    def camera_stream(self):
        """
        Camera streaming for frontend.
        """
        while self.__camera_active:
            frame = self.__read_camera_frame()

            if frame is None:
                continue

            success, encoded_frame = cv2.imencode(
                ".jpg",
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, 85],
            )

            if not success:
                continue

            yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + encoded_frame.tobytes()
                    + b"\r\n"
            )

    def execute_camera_key(self, key: str) -> None:
        """
        Execute the callback associated with the key.
        """
        if not self.__camera_active:
            raise RuntimeError("Camera interaction is not active")

        if key == "q":
            self.stop_camera_interaction()
            return

        # get process
        process = self.__camera_options.get(key)
        if process is None:
            raise KeyError(key)

        # get last frame
        with self.__camera_lock:
            if self.__latest_camera_frame is None:
                raise RuntimeError("No camera frame is available yet")
            frame = self.__latest_camera_frame.copy()

        # execute process
        process(frame)

    def stop_camera_interaction(self) -> None:
        self.__camera_active = False
        self.__camera_options = {}

    def get_camera_status(self) -> dict:
        return {
            "active": self.__camera_active,
            "title": self.__camera_title,
            "keyHints": self.__camera_key_hints,
            "keys": list(self.__camera_options.keys()),
        }


    def find_cap(self):
        for i in range(10):
            cap = cv2.VideoCapture(i, cv2.CAP_V4L2)

            print(
                f"Trying camera {i}: opened={cap.isOpened()}",
                flush=True,
            )

            if not cap.isOpened():
                cap.release()
                continue

            cap.set(
                cv2.CAP_PROP_FOURCC,
                cv2.VideoWriter_fourcc(*"MJPG"),
            )
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)

            # Verify that the camera can actually produce a frame.
            success, frame = cap.read()

            print(
                f"Camera {i}: opened={cap.isOpened()}, "
                f"read={success}, frame={frame is not None}",
                flush=True,
            )

            if not success or frame is None:
                cap.release()
                continue

            print(f"Found camera at index {i}", flush=True)
            return cap

        print("Failed to find camera.", flush=True)
        return None

    def __save_image_uuid(self, folder_path:str, frame):
        # Create the unique file path
        # UUID v1 is generated by using a combination the host computers MAC address and the current date and time. -> uuid1 is a good idea
        imgname = os.path.join(folder_path, '{}.jpg'.format(uuid.uuid1()))
        # Write out anchor image
        cv2.imwrite(imgname, frame)

