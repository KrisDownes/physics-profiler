"""Lightweight local MJPEG HTTP webcam bridge for streaming a Windows USB camera into WSL2.

Run on Windows PowerShell:
    python \\\\wsl.localhost\\Ubuntu\\home\\krisd\\physics-profiler\\scripts\\win_webcam_bridge.py

Then consume from WSL2:
    .venv/bin/python live_webcam.py --url http://172.27.0.1:8080/video --aruco-plane-mm 80
"""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import socket
import struct
import threading
import time
from typing import Any

import cv2


class _CameraState:
    """Single-producer frame buffer that keeps latency bounded to the newest frame."""

    def __init__(
        self,
        camera_index: int,
        width: int,
        height: int,
        fps: int,
        jpeg_quality: int,
    ) -> None:
        self._camera_index = camera_index
        self._width = width
        self._height = height
        self._fps = fps
        self._jpeg_quality = jpeg_quality

        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._latest_jpeg: bytes | None = None
        self._frame_seq: int = 0
        self._actual_w: int = 0
        self._actual_h: int = 0
        self._measured_fps: float = 0.0
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        cap = cv2.VideoCapture(self._camera_index, backend)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self._camera_index)
        if not cap.isOpened():
            raise RuntimeError(
                f"Could not open webcam index {self._camera_index}. "
                "Try --camera 1 or close other apps using the camera."
            )

        # Request hardware MJPG over USB 2.0 so 720p@60fps works instead of YUY2@10fps.
        cap.set(cv2.CAP_PROP_FOURCC, float(cv2.VideoWriter_fourcc(*"MJPG")))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self._width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self._height))
        cap.set(cv2.CAP_PROP_FPS, float(self._fps))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1.0)

        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            raise RuntimeError(f"Webcam {self._camera_index} opened but returned no frame.")

        self._actual_h, self._actual_w = int(frame.shape[0]), int(frame.shape[1])
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), self._jpeg_quality]
        ok_enc, buf = cv2.imencode(".jpg", frame, encode_params)
        if ok_enc:
            self._latest_jpeg = buf.tobytes()
            self._frame_seq = 1

        def _loop() -> None:
            t_window = time.perf_counter()
            n_window = 0
            try:
                while not self._stop.is_set():
                    ok_f, fr = cap.read()
                    if not ok_f or fr is None:
                        time.sleep(0.005)
                        continue
                    ok_j, enc = cv2.imencode(".jpg", fr, encode_params)
                    if not ok_j:
                        continue
                    data = enc.tobytes()
                    n_window += 1
                    now = time.perf_counter()
                    dt = now - t_window
                    if dt >= 1.0:
                        self._measured_fps = n_window / dt
                        t_window = now
                        n_window = 0
                    with self._cond:
                        self._latest_jpeg = data
                        self._frame_seq += 1
                        self._cond.notify_all()
            finally:
                cap.release()

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def wait_next(self, last_seq: int, timeout_s: float = 2.0) -> tuple[int, bytes | None]:
        with self._cond:
            self._cond.wait_for(
                lambda: self._frame_seq != last_seq or self._stop.is_set(),
                timeout=timeout_s,
            )
            return self._frame_seq, self._latest_jpeg

    def snapshot(self) -> bytes | None:
        with self._cond:
            return self._latest_jpeg

    def set_jpeg(self, data: bytes, width: int = 0, height: int = 0) -> None:
        if width > 0 and height > 0:
            self._actual_w = width
            self._actual_h = height
        with self._cond:
            self._latest_jpeg = data
            self._frame_seq += 1
            self._cond.notify_all()

    def start_tcp_receiver(self, listen_port: int) -> None:
        def _recv_exact(conn: socket.socket, n: int) -> bytes | None:
            buf = bytearray()
            while len(buf) < n:
                chunk = conn.recv(n - len(buf))
                if not chunk:
                    return None
                buf.extend(chunk)
            return bytes(buf)

        def _serve() -> None:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("0.0.0.0", listen_port))
            srv.listen(2)
            srv.settimeout(1.0)
            try:
                while not self._stop.is_set():
                    try:
                        conn, _ = srv.accept()
                    except socket.timeout:
                        continue
                    with conn:
                        t_win = time.perf_counter()
                        n_win = 0
                        while not self._stop.is_set():
                            hdr = _recv_exact(conn, 8)
                            if hdr is None:
                                break
                            w, h, nbytes = struct.unpack("!HHI", hdr)
                            payload = _recv_exact(conn, nbytes)
                            if payload is None:
                                break
                            n_win += 1
                            now = time.perf_counter()
                            if now - t_win >= 1.0:
                                self._measured_fps = n_win / (now - t_win)
                                t_win = now
                                n_win = 0
                            self.set_jpeg(payload, width=w, height=h)
            finally:
                srv.close()

        self._thread = threading.Thread(target=_serve, daemon=True)
        self._thread.start()

    def health(self) -> dict[str, Any]:
        return {
            "width": self._actual_w,
            "height": self._actual_h,
            "measured_fps": round(self._measured_fps, 2),
            "frames": self._frame_seq,
        }


def _make_handler(state: _CameraState) -> type[BaseHTTPRequestHandler]:
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                payload = json.dumps(state.health()).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            if self.path == "/snapshot.jpg":
                frame = state.snapshot()
                if frame is None:
                    self.send_error(HTTPStatus.SERVICE_UNAVAILABLE, "No frame yet")
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(frame)))
                self.end_headers()
                self.wfile.write(frame)
                return

            if self.path in ("/", "/video"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                seq = 0
                try:
                    while True:
                        seq, jpeg = state.wait_next(seq)
                        if jpeg is None:
                            break
                        header = (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                        )
                        self.wfile.write(header)
                        self.wfile.write(jpeg)
                        self.wfile.write(b"\r\n")
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    return
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Use /video, /snapshot.jpg, or /health")

    return _Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Local MJPEG webcam bridge (Windows -> WSL2).")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default: 0)")
    parser.add_argument("--width", type=int, default=1280, help="Requested frame width")
    parser.add_argument("--height", type=int, default=720, help="Requested frame height")
    parser.add_argument("--fps", type=int, default=60, help="Requested camera FPS")
    parser.add_argument("--port", type=int, default=8080, help="HTTP port to bind (default: 8080)")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    parser.add_argument("--jpeg-quality", type=int, default=80, help="JPEG quality 1-100 (default: 80)")
    parser.add_argument(
        "--push-to",
        type=str,
        default=None,
        help="Outbound TCP push target host:port (e.g. 172.27.4.76:8081) to bypass Windows Firewall",
    )
    parser.add_argument(
        "--relay-port",
        type=int,
        default=None,
        help="Run in WSL2 relay mode: receive TCP frames on this port and serve HTTP MJPEG on --port",
    )
    args = parser.parse_args()

    state = _CameraState(
        camera_index=args.camera,
        width=args.width,
        height=args.height,
        fps=args.fps,
        jpeg_quality=args.jpeg_quality,
    )

    if args.push_to is not None:
        host_p, port_s = args.push_to.rsplit(":", 1)
        port_p = int(port_s)
        state.start()
        info = state.health()
        print(
            f"Webcam {args.camera} pushing {info['width']}x{info['height']} -> {host_p}:{port_p} (Ctrl+C to stop)"
        )
        try:
            seq = 0
            while True:
                try:
                    with socket.create_connection((host_p, port_p), timeout=3.0) as sock:
                        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        print(f"Connected to WSL2 relay at {host_p}:{port_p}")
                        while True:
                            seq, jpeg = state.wait_next(seq)
                            if jpeg is None:
                                continue
                            hinfo = state.health()
                            hdr = struct.pack("!HHI", hinfo["width"], hinfo["height"], len(jpeg))
                            sock.sendall(hdr + jpeg)
                except OSError:
                    time.sleep(0.5)
        except KeyboardInterrupt:
            print("\nStopping webcam push...")
        finally:
            state.stop()
        return

    if args.relay_port is not None:
        state.start_tcp_receiver(args.relay_port)
        print(f"WSL2 relay listening for Windows push on TCP :{args.relay_port}")
        print(f"  Local MJPEG URL: http://127.0.0.1:{args.port}/video")
    else:
        state.start()
        info = state.health()
        print(f"Webcam {args.camera} streaming at {info['width']}x{info['height']} (requested {args.fps} FPS)")
        print(f"  Stream URL (local):  http://127.0.0.1:{args.port}/video")
        print(f"  Stream URL (WSL2):   http://172.27.0.1:{args.port}/video")
        print(f"  Health check:        http://172.27.0.1:{args.port}/health")
    print("Press Ctrl+C to stop.")

    server = ThreadingHTTPServer((args.host, args.port), _make_handler(state))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping webcam bridge...")
    finally:
        server.server_close()
        state.stop()


if __name__ == "__main__":
    main()
