import json
import logging
from pathlib import Path
import typing as t

logger = logging.getLogger(__name__)

class JobManager:
    """
    Manages job state via a JSON manifest to allow resuming of interrupted processes.
    """
    def __init__(self, job_dir: Path):
        self.job_dir = job_dir
        self.manifest_file = self.job_dir / "manifest.json"
        self.job_dir.mkdir(parents=True, exist_ok=True)
        self.state = self._load()

    def _load(self) -> dict:
        if self.manifest_file.exists():
            with open(self.manifest_file, "r") as f:
                return json.load(f)
        else:
            # Default state
            return {
                "status": "initialized",
                "chunks": {}, # Format: {"0": "completed", "1": "pending", ...}
                "total_chunks": 0,
                "completed_chunks": 0
            }

    def save(self):
        with open(self.manifest_file, "w") as f:
            json.dump(self.state, f, indent=4)

    def set_status(self, status: str):
        self.state["status"] = status
        self.save()

    def set_total_chunks(self, total: int):
        self.state["total_chunks"] = total
        if not self.state["chunks"]:
            for i in range(total):
                self.state["chunks"][str(i)] = "pending"
        self.save()

    def mark_chunk_complete(self, chunk_index: int):
        self.state["chunks"][str(chunk_index)] = "completed"
        # Recalculate completed count
        completed = sum(1 for status in self.state["chunks"].values() if status == "completed")
        self.state["completed_chunks"] = completed
        self.save()

    def is_chunk_complete(self, chunk_index: int) -> bool:
        return self.state["chunks"].get(str(chunk_index)) == "completed"

    def get_progress(self) -> float:
        total = self.state.get("total_chunks", 0)
        if total == 0:
            return 0.0
        completed = self.state.get("completed_chunks", 0)
        return (completed / total) * 100.0
