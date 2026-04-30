"""
PoseCorrect web dashboard — real-time metrics over WebSocket + MJPEG preview.

Run from project root:
    uvicorn dashboard_app:app --host 127.0.0.1 --port 8765 --reload
"""

from __future__ import annotations

import asyncio
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Any

import cv2
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from pose_runtime import PoseRuntime

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "pose_landmarker.task")
REFERENCE_PATH = os.path.join(SCRIPT_DIR, "pose_references.json")
STATIC_DIR = os.path.join(SCRIPT_DIR, "static")


class CameraService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frame_jpeg: bytes | None = None
        self._metrics: dict[str, Any] = {}
        self._running = False
        self._thread: threading.Thread | None = None
        self._runtime: PoseRuntime | None = None
        self._cap: cv2.VideoCapture | None = None

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            if not os.path.isfile(MODEL_PATH):
                raise FileNotFoundError(f"Missing model: {MODEL_PATH}")
            self._runtime = PoseRuntime(MODEL_PATH, REFERENCE_PATH, use_euro=True)
            self._cap = None
            for idx in range(4):
                test = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
                if test.isOpened():
                    self._cap = test
                    break
                test.release()
            if self._cap is None:
                self._runtime.close()
                self._runtime = None
                raise RuntimeError("No webcam found (tried indices 0–3).")
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            self._running = True
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def _loop(self) -> None:
        assert self._runtime is not None and self._cap is not None
        rt = self._runtime
        cap = self._cap
        while self._running and cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            try:
                annotated, metrics = rt.process_frame(frame, mirror=True)
            except Exception as e:
                metrics = {"error": str(e), "fps": 0.0}
                annotated = frame
            ok_j, jpeg = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            payload = jpeg.tobytes() if ok_j else b""
            with self._lock:
                self._frame_jpeg = payload
                self._metrics = metrics

        if cap is not None:
            cap.release()
        if rt is not None:
            rt.close()

    def stop(self) -> None:
        with self._lock:
            self._running = False
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        with self._lock:
            self._runtime = None
            self._cap = None
            self._frame_jpeg = None

    def snapshot(self) -> tuple[bytes | None, dict[str, Any]]:
        with self._lock:
            j = self._frame_jpeg
            return (bytes(j) if j else None), dict(self._metrics)


camera = CameraService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    try:
        camera.start()
    except Exception as e:
        print(f"[WARN] Camera service failed to start: {e}")
        print("        Dashboard UI will load; start webcam later after fixing the issue.")
    yield
    # Shutdown
    camera.stop()


app = FastAPI(title="PoseCorrect Dashboard", lifespan=lifespan)

if os.path.isdir(STATIC_DIR):
    app.mount("/assets", StaticFiles(directory=STATIC_DIR), name="assets")


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    path = os.path.join(STATIC_DIR, "index.html")
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            return HTMLResponse(f.read())
    return HTMLResponse("<p>Missing static/index.html</p>", status_code=500)


@app.post("/api/mode/{mode}")
async def api_set_mode(mode: str) -> dict[str, bool]:
    with camera._lock:
        if camera._runtime is not None:
            camera._runtime.set_mode(mode)
    return {"ok": True}


@app.post("/api/record_reference")
async def api_record_reference() -> dict[str, Any]:
    """Save current pose as cosine-similarity reference (same as key R in desktop app)."""
    with camera._lock:
        if camera._runtime is None:
            return {"ok": False, "message": "Camera service is not running."}
        ok, message = camera._runtime.record_reference()
    return {"ok": ok, "message": message}


@app.post("/api/toggle_low_light")
async def api_toggle_low_light() -> dict[str, bool]:
    on = False
    with camera._lock:
        if camera._runtime is not None:
            camera._runtime.use_low_light = not camera._runtime.use_low_light
            on = camera._runtime.use_low_light
    return {"ok": True, "low_light": on}


@app.post("/api/toggle_euro")
async def api_toggle_euro() -> dict[str, bool]:
    """Toggle One Euro landmark smoothing on/off."""
    on = False
    with camera._lock:
        if camera._runtime is not None:
            on = camera._runtime.toggle_euro()
    return {"ok": True, "euro_on": on}


@app.get("/video")
async def video_stream() -> StreamingResponse:
    boundary = b"frame"

    async def gen():
        while True:
            jpeg, _ = camera.snapshot()
            if jpeg:
                yield (
                    b"--" + boundary + b"\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                )
            await asyncio.sleep(0.03)

    return StreamingResponse(
        gen(),
        media_type=f"multipart/x-mixed-replace; boundary={boundary.decode()}",
    )


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    try:
        while True:
            _, metrics = camera.snapshot()
            await ws.send_json(metrics)
            await asyncio.sleep(0.05)
    except WebSocketDisconnect:
        return


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("dashboard_app:app", host="127.0.0.1", port=8765, reload=False)
