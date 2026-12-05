"""Keep native Windows Graphics Capture faults out of the dashboard process."""

from __future__ import annotations

import ctypes
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time

import numpy as np

from capture.source import Frame


# Zero height denotes an error message, whose byte count is in the width field.
_HEADER = struct.Struct("<IIdd")
_MAX_FRAME_BYTES = 64 * 1024 * 1024


class WindowCaptureProcess:
    """Read the latest BGR frame from a dedicated WGC subprocess."""

    def __init__(self, title: str, hwnd: int):
        self._hwnd = int(hwnd)
        self._condition = threading.Condition()
        self._latest: Frame | None = None
        self._last_index = -1
        self._finished = False
        self._closing = False
        self._error = None
        self._process = subprocess.Popen(
            [sys.executable, "-X", "faulthandler", "-m", "capture.window_process", str(hwnd), title],
            cwd=Path(__file__).resolve().parents[1], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self._reader = threading.Thread(target=self._read_frames, name="wgc-pipe", daemon=True)
        self._reader.start()
        with self._condition:
            self._condition.wait_for(lambda: self._latest is not None or self._finished, timeout=8.0)
            ready = self._latest is not None and not self._finished
            error = self._error
        if not ready:
            self.close()
            if error:
                raise RuntimeError(error)
            raise TimeoutError("Windows Graphics Capture did not deliver a frame. Restore the game window and reconnect.")

    def _read_frames(self):
        error = None
        stream = self._process.stdout
        try:
            index = 0
            while header := stream.read(_HEADER.size):
                height, width, stamp, wall_ms = _HEADER.unpack(header)
                if height == 0:
                    error = stream.read(width).decode("utf-8", errors="replace")
                    break
                size = height * width * 3
                if not 0 < size <= _MAX_FRAME_BYTES:
                    raise ValueError("invalid WGC frame dimensions")
                pixels = stream.read(size)
                if len(pixels) != size:
                    break
                frame = Frame(index, wall_ms, np.frombuffer(pixels, dtype=np.uint8).reshape(height, width, 3), stamp)
                index += 1
                with self._condition:
                    self._latest = frame
                    self._condition.notify_all()
            if error is None and not self._closing:
                try:
                    code = self._process.wait(timeout=0.25)
                except subprocess.TimeoutExpired:
                    code = None
                if code:
                    error = f"Windows Graphics Capture worker exited (0x{code & 0xffffffff:08X}). Reconnect to resume video."
        except (OSError, ValueError, struct.error) as exc:
            error = f"Capture worker stream failed: {exc}"
        finally:
            stream.close()
            with self._condition:
                self._finished = True
                self._error = error
                self._condition.notify_all()

    def read_new(self, timeout_s=1.0) -> Frame | None:
        with self._condition:
            self._condition.wait_for(lambda: self._finished or self._closing or (
                self._latest is not None and self._latest.index != self._last_index), timeout=timeout_s)
            if self._error and not self._closing:
                raise RuntimeError(self._error)
            if self._finished or self._closing or self._latest is None or self._latest.index == self._last_index:
                return None
            self._last_index = self._latest.index
            return self._latest

    @property
    def closed(self):
        return self._finished or self._closing

    @property
    def is_minimized(self):
        return bool(ctypes.windll.user32.IsIconic(self._hwnd))

    @property
    def window_exists(self):
        return bool(ctypes.windll.user32.IsWindow(self._hwnd))

    def close(self):
        with self._condition:
            if self._closing:
                return
            self._closing = True
            self._condition.notify_all()
        self._process.stdin.close()
        try:
            self._process.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait(timeout=1.0)
        self._reader.join(timeout=1.0)


def _capture_in_worker(hwnd: int, title: str):
    from capture.window import WindowSource

    stop = threading.Event()

    def wait_for_parent():
        sys.stdin.buffer.read(1)
        stop.set()

    threading.Thread(target=wait_for_parent, daemon=True).start()
    output = sys.stdout.buffer
    try:
        with WindowSource(title, window_hwnd=hwnd) as source:
            while not stop.is_set() and not source.closed and source.window_exists:
                frame = source.read_new(timeout_s=0.1)
                if frame is None:
                    continue
                height, width = frame.image.shape[:2]
                output.write(_HEADER.pack(height, width, frame.captured_at or time.perf_counter(), frame.wall_time_ms))
                output.write(memoryview(frame.image).cast("B"))
                output.flush()
    except BrokenPipeError:
        return
    except Exception as exc:
        if stop.is_set():
            return
        message = str(exc).encode("utf-8", errors="replace")[:4096]
        output.write(_HEADER.pack(0, len(message), 0, 0))
        output.write(message)
        output.flush()


if __name__ == "__main__":
    _capture_in_worker(int(sys.argv[1]), sys.argv[2])
