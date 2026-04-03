from pathlib import Path
from core.job_manager import JobManager
from core.chunker import create_chunks
from core.media_extractor import extract_audio
import soundfile as sf
import numpy as np

# Generate a dummy 10-second audio file
sr = 44100
t = np.linspace(0, 10, sr * 10)
audio = np.sin(2 * np.pi * 440 * t)
audio = np.column_stack((audio, audio)) # stereo
sf.write("dummy.wav", audio, sr)

jm = JobManager(Path("job_test"))
extract_audio(Path("dummy.wav"), Path("job_test/extracted.wav"), sample_rate=sr)
create_chunks(Path("job_test/extracted.wav"), Path("job_test/chunks"), jm, chunk_duration_sec=4, overlap_sec=1)

print(jm.state)
