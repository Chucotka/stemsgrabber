import math
import logging
from pathlib import Path
import soundfile as sf
from core.job_manager import JobManager

logger = logging.getLogger(__name__)

def create_chunks(
    audio_file: Path,
    chunk_dir: Path,
    job_manager: JobManager,
    chunk_duration_sec: int = 300, # 5 minutes default
    overlap_sec: int = 2
) -> int:
    """
    Reads the full audio file efficiently using soundfile blocks and saves overlapping chunks.

    Returns the total number of chunks.
    """
    logger.info(f"Chunking {audio_file}...")
    chunk_dir.mkdir(parents=True, exist_ok=True)

    # We use soundfile.info to get sample rate and length
    info = sf.info(str(audio_file))
    sr = info.samplerate

    chunk_frames = chunk_duration_sec * sr
    overlap_frames = overlap_sec * sr
    stride_frames = chunk_frames - overlap_frames

    total_frames = info.frames
    if total_frames == 0:
        logger.warning("Audio file has 0 frames.")
        return 0

    total_chunks = math.ceil((total_frames - overlap_frames) / stride_frames)
    if total_chunks <= 0:
        total_chunks = 1 # File is smaller than one chunk

    job_manager.set_total_chunks(total_chunks)

    # Efficiently read blocks
    with sf.SoundFile(str(audio_file)) as f:
        for i in range(total_chunks):
            chunk_file = chunk_dir / f"chunk_{i}.wav"

            if chunk_file.exists() and job_manager.is_chunk_complete(i):
                # We already chunked and processed this (or chunk is valid)
                # But actually, chunking is fast, we can just skip if chunk file exists.
                # To be perfectly safe, if it exists, let's assume it's fine.
                logger.info(f"Chunk {i} already exists, skipping.")
                continue

            # Calculate start frame for this chunk
            start_frame = i * stride_frames
            f.seek(start_frame)

            # Read chunk_frames
            data = f.read(frames=chunk_frames, dtype='float32', always_2d=True)

            # Save chunk
            sf.write(str(chunk_file), data, sr)
            logger.info(f"Saved chunk {i}/{total_chunks-1} to {chunk_file}")

    return total_chunks
