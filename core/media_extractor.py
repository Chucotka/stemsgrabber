import subprocess
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

def extract_audio(input_file: Path, output_file: Path, sample_rate: int = 44100) -> None:
    """
    Extract audio from any media file using FFmpeg and save it as a WAV file.
    """
    cmd = [
        "ffmpeg",
        "-y", # Overwrite output file if it exists
        "-i", str(input_file),
        "-vn", # No video
        "-acodec", "pcm_s16le", # Output 16-bit PCM WAV
        "-ar", str(sample_rate), # Output sample rate
        "-ac", "2", # Always output stereo, handling mono up-mixing automatically
        str(output_file)
    ]

    logger.info(f"Extracting audio to {output_file}...")
    try:
        # Run ffmpeg, capture output for debugging but don't show it unless there's an error
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        logger.info(f"Successfully extracted audio to {output_file}.")
    except subprocess.CalledProcessError as e:
        logger.error(f"FFmpeg failed: {e.stderr}")
        raise RuntimeError(f"Error extracting audio: {e.stderr}") from e
