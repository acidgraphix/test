"""FastAPI server for the audio-to-remix web app."""
from __future__ import annotations

import os
import threading
import uuid

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .pipeline import remix

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JOBS_DIR = os.path.join(BASE_DIR, "jobs")
STATIC_DIR = os.path.join(BASE_DIR, "static")
ALLOWED_EXT = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aiff", ".aif"}
MAX_UPLOAD = 50 * 1024 * 1024  # 50 MB

app = FastAPI(title="Audio Remix Studio")
jobs: dict[str, dict] = {}  # job_id -> {"status", "stage", "result"|"error"}


def _run_job(job_id: str, audio_path: str, prompt: str, out_dir: str) -> None:
    def progress(stage: str) -> None:
        jobs[job_id]["stage"] = stage

    try:
        result = remix.run(audio_path, prompt, out_dir, progress=progress)
        jobs[job_id].update(status="done", result=result)
    except Exception as e:  # surface pipeline failures to the UI
        jobs[job_id].update(status="error", error=f"{type(e).__name__}: {e}")


@app.post("/api/remix")
async def create_remix(file: UploadFile = File(...), prompt: str = Form("")):
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(400, f"対応していないファイル形式です: {ext}")
    data = await file.read()
    if len(data) > MAX_UPLOAD:
        raise HTTPException(400, "ファイルが大きすぎます（上限50MB）")

    job_id = uuid.uuid4().hex[:12]
    out_dir = os.path.join(JOBS_DIR, job_id)
    os.makedirs(out_dir, exist_ok=True)
    audio_path = os.path.join(out_dir, "input" + ext)
    with open(audio_path, "wb") as f:
        f.write(data)

    jobs[job_id] = {"status": "running", "stage": "開始しています..."}
    threading.Thread(target=_run_job, args=(job_id, audio_path, prompt, out_dir),
                     daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(404, "ジョブが見つかりません")
    return job


@app.get("/api/jobs/{job_id}/files/{name}")
def job_file(job_id: str, name: str):
    if name not in {"transcription.mid", "backing.mid", "backing.wav",
                    "remix.wav"}:
        raise HTTPException(404, "ファイルが見つかりません")
    path = os.path.join(JOBS_DIR, job_id, name)
    if not os.path.isfile(path):
        raise HTTPException(404, "ファイルが見つかりません")
    media = "audio/wav" if name.endswith(".wav") else "audio/midi"
    return FileResponse(path, media_type=media, filename=name)


app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
