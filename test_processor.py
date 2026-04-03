from pathlib import Path
from core.job_manager import JobManager
from core.processor import AudioProcessor
from core.separator import BaseSeparator
import numpy as np
import soundfile as sf
import shutil

class MockSeparator(BaseSeparator):
    def separate(self, audio_file: Path, output_dir: Path):
        output_dir.mkdir(parents=True, exist_ok=True)
        data, sr = sf.read(str(audio_file), always_2d=True)
        for stem in ["vocals", "drums", "bass", "other"]:
            sf.write(str(output_dir / f"{stem}.wav"), data * 0.5, sr)
        return {s: output_dir / f"{s}.wav" for s in ["vocals", "drums", "bass", "other"]}

jm = JobManager(Path("job_proc_test"))
shutil.copy("dummy.wav", "job_proc_test_dummy.wav")

processor = AudioProcessor(MockSeparator(), chunk_duration_sec=4, overlap_sec=1)
processor.process_file(
    input_file=Path("job_proc_test_dummy.wav"),
    work_dir=Path("job_proc_test_work"),
    output_dir=Path("job_proc_test_out"),
    job_manager=jm
)

print(jm.state)
