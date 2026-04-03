import typing as t
from pathlib import Path
import numpy as np
import soundfile as sf
import logging

logger = logging.getLogger(__name__)

def linear_crossfade(data1: np.ndarray, data2: np.ndarray, overlap_frames: int) -> np.ndarray:
    """
    Applies a linear crossfade between two overlapping audio segments.
    data1 and data2 should be 2D arrays (frames, channels).
    """
    if overlap_frames == 0:
        return np.concatenate((data1, data2))

    # Create fade curves
    fade_out = np.linspace(1.0, 0.0, overlap_frames).reshape(-1, 1)
    fade_in = np.linspace(0.0, 1.0, overlap_frames).reshape(-1, 1)

    # Apply fade to the overlapping regions
    fade_out_region = data1[-overlap_frames:] * fade_out
    fade_in_region = data2[:overlap_frames] * fade_in

    crossfaded = fade_out_region + fade_in_region

    # Combine parts
    return np.concatenate((
        data1[:-overlap_frames],
        crossfaded,
        data2[overlap_frames:]
    ))

def stitch_stems(
    chunk_dirs: t.List[Path],
    output_dir: Path,
    stem_names: t.List[str],
    overlap_sec: int,
    sample_rate: int
):
    """
    Stitches multiple chunks of separated stems together using crossfading.
    Outputs the final stems to output_dir.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    overlap_frames = overlap_sec * sample_rate

    for stem in stem_names:
        logger.info(f"Stitching stem: {stem}...")

        # We will stream the writing to avoid keeping everything in memory.
        # But wait, crossfade requires holding the end of the previous chunk.
        # We can hold the `previous_chunk` in memory, fade it with the `current_chunk`,
        # write the non-overlapping part, and keep the new end as `previous_chunk`.

        # We handle alternative formats via PyDub, but SF writes WAV natively
        # Actually sf supports FLAC and OGG natively too.
        # But we'll just write to WAV and then convert at the end in Processor.
        out_path = output_dir / f"{stem}.wav"

        with sf.SoundFile(str(out_path), mode='w', samplerate=sample_rate, channels=2, subtype='PCM_16') as outfile:
            previous_data = None

            for i, chunk_dir in enumerate(chunk_dirs):
                chunk_file = chunk_dir / f"{stem}.wav"
                if not chunk_file.exists():
                    logger.warning(f"Expected stem chunk missing: {chunk_file}")
                    continue

                current_data, sr = sf.read(str(chunk_file), always_2d=True)

                if previous_data is None:
                    previous_data = current_data
                else:
                    # Fade out previous, fade in current
                    fade_out = np.linspace(1.0, 0.0, overlap_frames).reshape(-1, 1)
                    fade_in = np.linspace(0.0, 1.0, overlap_frames).reshape(-1, 1)

                    overlap_prev = previous_data[-overlap_frames:]
                    overlap_curr = current_data[:overlap_frames]

                    # Ensure shapes match (in case chunk was smaller than overlap)
                    min_frames = min(len(overlap_prev), len(overlap_curr), overlap_frames)
                    if min_frames > 0:
                        crossfaded = (overlap_prev[:min_frames] * fade_out[:min_frames]) + \
                                     (overlap_curr[:min_frames] * fade_in[:min_frames])

                        # Write the non-overlapping part of previous_data + the crossfaded part
                        outfile.write(previous_data[:-overlap_frames])
                        outfile.write(crossfaded)

                        # The new previous_data is the rest of current_data
                        previous_data = current_data[min_frames:]
                    else:
                        # Should rarely happen unless chunks are tiny
                        outfile.write(previous_data)
                        previous_data = current_data

            # Write the last piece
            if previous_data is not None:
                outfile.write(previous_data)

        logger.info(f"Finished stitching {stem} to {out_path}.")
