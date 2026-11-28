#!/usr/bin/env python3
"""FPV AI Copilot: analog FPV video -> local vision model -> spoken cues."""
import base64
import json
import subprocess
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

import cv2

VIDEO_DEVICE = 0          # /dev/video0
FRAME_SIZE = (720, 480)
ANALYZE_EVERY = 5         # seconds between model calls
MODEL = "llava"
MAX_TOKENS = 40
SPEECH_MAX_CHARS = 120
OLLAMA_URL = "http://localhost:11434/api/generate"
PORT = 8765

PROMPT = (
    "This is a frame from an analog FPV drone video feed. Ignore noise, "
    "static, and the on-screen display. Reply with one sentence that starts "
    "with CLEAR, OBSTACLE, PERSON, or WALL, describing what is ahead."
)

state = {"jpeg": None, "cue": "Waiting for first analysis...", "updated": 0}
lock = threading.Lock()

PAGE = """<!doctype html><meta charset="utf-8"><title>FPV AI Copilot</title>
<style>body{background:#150a0b;color:#f1e9e2;font:18px system-ui;margin:2rem}
img{max-width:100%;border:1px solid #3a2426}#cue{margin-top:1rem;font-size:1.4rem}</style>
<img src="/stream" alt="Live FPV feed"><div id="cue">...</div>
<script>setInterval(async()=>{const r=await fetch('/status');
document.getElementById('cue').textContent=(await r.json()).cue},1000)</script>"""


def capture_loop():
    cap = cv2.VideoCapture(VIDEO_DEVICE)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_SIZE[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_SIZE[1])
    while True:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.1)
            continue
        ok, buf = cv2.imencode(".jpg", frame)
        if ok:
            with lock:
                state["jpeg"] = buf.tobytes()


def ask_model(jpeg):
    body = json.dumps({
        "model": MODEL,
        "prompt": PROMPT,
        "images": [base64.b64encode(jpeg).decode()],
        "stream": False,
        "options": {"num_predict": MAX_TOKENS},
    }).encode()
    req = urllib.request.Request(OLLAMA_URL, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.load(resp)["response"].strip()


def analyze_loop():
    speaker = None
    while True:
        time.sleep(ANALYZE_EVERY)
        with lock:
            jpeg = state["jpeg"]
        if jpeg is None:
            continue
        try:
            cue = ask_model(jpeg)
        except Exception as exc:  # Ollama not running, model still loading, etc.
            cue = f"Model error: {exc}"
        with lock:
            state["cue"], state["updated"] = cue, time.time()
        if not cue.startswith("Model error") and (speaker is None or speaker.poll() is not None):
            speaker = subprocess.Popen(["espeak", cue[:SPEECH_MAX_CHARS]])


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    with lock:
                        jpeg = state["jpeg"]
                    if jpeg:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
                    time.sleep(1 / 30)
            except (BrokenPipeError, ConnectionResetError):
                return
        elif self.path == "/status":
            with lock:
                payload = json.dumps({"cue": state["cue"], "updated": state["updated"]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload)
        else:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(PAGE.encode())


class ThreadedServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True  # one thread per client so the MJPEG stream can't block the server


if __name__ == "__main__":
    threading.Thread(target=capture_loop, daemon=True).start()
    threading.Thread(target=analyze_loop, daemon=True).start()
    print(f"FPV AI Copilot running at http://localhost:{PORT}")
    ThreadedServer(("0.0.0.0", PORT), Handler).serve_forever()
