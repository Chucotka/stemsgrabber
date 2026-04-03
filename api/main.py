import os
import uuid
import shutil
import logging
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from core.job_manager import JobManager
from core.processor import AudioProcessor
from core.demucs_separator import DemucsSeparator

app = FastAPI(title="Stem Extractor API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

WORK_DIR = Path("./work")
OUTPUT_DIR = Path("./out")
WORK_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Keep a reference to the separator to avoid reloading it
# In a true prod environment, we might want a worker queue (e.g. Celery).
_separator = None

def get_separator():
    global _separator
    if _separator is None:
        _separator = DemucsSeparator()
    return _separator

def process_job_background(job_id: str, input_path: Path):
    job_dir = WORK_DIR / job_id
    out_dir = OUTPUT_DIR / job_id
    jm = JobManager(job_dir)

    try:
        processor = AudioProcessor(separator=get_separator())
        processor.process_file(input_path, job_dir, out_dir, jm)
    except Exception as e:
        logging.error(f"Job {job_id} failed: {e}")
        jm.set_status("failed")

import os

@app.post("/api/upload")
async def upload_file(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    job_id = str(uuid.uuid4())
    job_dir = WORK_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    # Sanitize filename to prevent path traversal
    safe_filename = os.path.basename(file.filename)
    if not safe_filename:
        safe_filename = "upload.tmp"

    input_path = job_dir / safe_filename
    with open(input_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    jm = JobManager(job_dir)
    jm.set_status("uploaded")

    # Start processing in background
    background_tasks.add_task(process_job_background, job_id, input_path)

    return {"job_id": job_id, "status": "uploaded"}

@app.get("/api/status/{job_id}")
async def get_status(job_id: str):
    if ".." in job_id or "/" in job_id or "\\" in job_id:
        raise HTTPException(status_code=400, detail="Invalid job ID")

    job_dir = WORK_DIR / job_id
    if not job_dir.exists():
        raise HTTPException(status_code=404, detail="Job not found")

    jm = JobManager(job_dir)
    return {
        "job_id": job_id,
        "status": jm.state["status"],
        "progress": jm.get_progress(),
        "total_chunks": jm.state.get("total_chunks", 0),
        "completed_chunks": jm.state.get("completed_chunks", 0)
    }

from fastapi.concurrency import run_in_threadpool

@app.get("/api/download/{job_id}/{stem}")
async def download_stem(job_id: str, stem: str):
    if ".." in job_id or "/" in job_id or "\\" in job_id:
        raise HTTPException(status_code=400, detail="Invalid job ID")

    # stem could be 'vocals', 'drums', 'bass', 'other', or 'all' (zip)
    out_dir = OUTPUT_DIR / job_id

    if stem == "all":
        # Create a zip file
        zip_path = out_dir / "stems.zip"
        if not zip_path.exists():
            # Run blocking operation in threadpool
            await run_in_threadpool(shutil.make_archive, str(out_dir / "stems"), 'zip', str(out_dir))
        return FileResponse(zip_path, filename=f"{job_id}_stems.zip")

    file_path = out_dir / f"{stem}.wav"
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")

    return FileResponse(file_path, filename=f"{stem}.wav")

# Serve the UI static file
app.mount("/static", StaticFiles(directory="ui"), name="static")

@app.get("/", response_class=HTMLResponse)
async def read_index():
    with open("ui/index.html", "r") as f:
        return f.read()
