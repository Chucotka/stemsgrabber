import time
import psutil
import platform
import logging
import soundfile as sf
import numpy as np
from pathlib import Path
from core.job_manager import JobManager
from core.processor import AudioProcessor
from core.demucs_separator import DemucsSeparator

logger = logging.getLogger(__name__)

def generate_test_audio(duration: int, sr: int, output_path: Path):
    t = np.linspace(0, duration, sr * duration)
    # Generate some multi-frequency noise to simulate music
    audio = np.sin(2 * np.pi * 440 * t) + 0.5 * np.sin(2 * np.pi * 880 * t)
    # Make it stereo
    audio = np.column_stack((audio, audio))
    sf.write(str(output_path), audio, sr)

def run_benchmark():
    logger.info("Starting M1 Max / Hardware Benchmark...")

    work_dir = Path("./benchmark_work")
    out_dir = Path("./benchmark_out")
    test_file = work_dir / "test_60s.wav"

    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    generate_test_audio(60, 44100, test_file)

    devices_to_test = ["cpu"]
    import torch
    if torch.cuda.is_available():
        devices_to_test.append("cuda")
    if torch.backends.mps.is_available() and platform.system() == "Darwin":
        devices_to_test.append("mps")

    results = {}

    for device in devices_to_test:
        logger.info(f"\n--- Benchmarking device: {device.upper()} ---")
        job_dir = work_dir / f"job_{device}"
        job_dir.mkdir(parents=True, exist_ok=True)
        jm = JobManager(job_dir)

        separator = DemucsSeparator(model_name="htdemucs_ft", device=device)
        processor = AudioProcessor(separator=separator, chunk_duration_sec=30, overlap_sec=2)

        start_time = time.time()

        try:
            processor.process_file(test_file, job_dir, out_dir / device, jm)
        except Exception as e:
            logger.error(f"Benchmark failed on {device}: {e}")
            continue

        elapsed = time.time() - start_time

        # Memory tracking isn't exact without hooking deep into pytorch or measuring mid-flight,
        # but we can get general process memory.
        process = psutil.Process()
        mem_info = process.memory_info()
        peak_mem_mb = mem_info.rss / (1024 * 1024)

        logger.info(f"[{device.upper()}] Time: {elapsed:.2f}s | Peak RAM: {peak_mem_mb:.2f} MB")
        results[device] = elapsed

    logger.info("\n--- Benchmark Summary ---")
    for dev, t in results.items():
        logger.info(f"{dev.upper()}: {t:.2f} seconds")

    if "mps" in results and "cpu" in results:
        speedup = results["cpu"] / results["mps"]
        logger.info(f"MPS is {speedup:.2f}x faster than CPU!")

    logger.info("Benchmark complete. Cleaning up...")
    import shutil
    shutil.rmtree(work_dir)
    shutil.rmtree(out_dir)
