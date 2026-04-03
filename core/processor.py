import logging
from pathlib import Path
import typing as t

from core.separator import BaseSeparator
import threading
import queue

from core.job_manager import JobManager
from core.chunker import create_chunks
from core.media_extractor import extract_audio
from core.stitcher import stitch_stems

logger = logging.getLogger(__name__)

class AudioProcessor:
    def __init__(
        self,
        separator: BaseSeparator,
        chunk_duration_sec: int = 600, # 10 min chunks default (optimal for M1 Max Pro unified memory)
        overlap_sec: int = 2
    ):
        self.separator = separator
        self.chunk_duration_sec = chunk_duration_sec
        self.overlap_sec = overlap_sec

    def process_file(
        self,
        input_file: Path,
        work_dir: Path,
        output_dir: Path,
        job_manager: JobManager
    ):
        """
        Main pipeline:
        1. Extract audio
        2. Chunk
        3. Process chunks
        4. Stitch
        5. Clean up (optional)
        """
        work_dir.mkdir(parents=True, exist_ok=True)
        job_manager.set_status("extracting")
        extracted_audio = work_dir / "extracted.wav"
        if not extracted_audio.exists():
            extract_audio(input_file, extracted_audio, sample_rate=44100)

        job_manager.set_status("chunking")
        chunks_dir = work_dir / "chunks"
        total_chunks = create_chunks(
            audio_file=extracted_audio,
            chunk_dir=chunks_dir,
            job_manager=job_manager,
            chunk_duration_sec=self.chunk_duration_sec,
            overlap_sec=self.overlap_sec
        )

        job_manager.set_status("processing")
        processed_chunks_dirs = [work_dir / f"processed_{i}" for i in range(total_chunks)]

        # Implement async chunk processing using a queue.
        # Since reading from disk (I/O) is slow, we'll use a thread to preload the next chunk into memory
        # while the GPU processes the current one.

        def preloader_thread(q: queue.Queue, chunks: int):
            for j in range(chunks):
                if job_manager.is_chunk_complete(j):
                    continue
                chunk_file = chunks_dir / f"chunk_{j}.wav"
                # Load audio data using CPU into memory
                try:
                    data = self.separator.preload(chunk_file)
                    q.put((j, data))
                except Exception as e:
                    logger.error(f"Error preloading chunk {j}: {e}")
                    q.put((j, None))
            q.put(None) # EOF marker

        data_queue = queue.Queue(maxsize=1) # Only preload 1 chunk ahead to save memory
        t = threading.Thread(target=preloader_thread, args=(data_queue, total_chunks))
        t.start()

        while True:
            item = data_queue.get()
            if item is None:
                break

            i, preloaded_data = item
            if preloaded_data is None:
                continue # Failed to load

            out_chunk_dir = processed_chunks_dirs[i]
            logger.info(f"Processing chunk {i}/{total_chunks-1} on GPU/MPS...")
            self.separator.separate_tensor(preloaded_data, out_chunk_dir)
            job_manager.mark_chunk_complete(i)

        t.join()

        job_manager.set_status("stitching")
        # Demucs default stems
        stem_names = ["vocals", "drums", "bass", "other"]
        stitch_stems(
            chunk_dirs=processed_chunks_dirs,
            output_dir=output_dir,
            stem_names=stem_names,
            overlap_sec=self.overlap_sec,
            sample_rate=44100
        )

        job_manager.set_status("completed")
        logger.info("Processing complete!")

    def export_format(self, output_dir: Path, stem_names: t.List[str], target_format: str, target_samplerate: int):
        from pydub import AudioSegment

        target_format = target_format.lower()
        if target_format == "wav" and target_samplerate == 44100:
            return

        for stem in stem_names:
            wav_path = output_dir / f"{stem}.wav"
            if not wav_path.exists():
                continue

            audio = AudioSegment.from_wav(str(wav_path))

            if target_samplerate != 44100:
                audio = audio.set_frame_rate(target_samplerate)

            out_path = output_dir / f"{stem}.{target_format}"
            audio.export(str(out_path), format=target_format)

            # Optionally remove original wav if format is different
            if target_format != "wav":
                wav_path.unlink()
