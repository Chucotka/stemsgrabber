import torch
import typing as t
from pathlib import Path
import soundfile as sf
import torchaudio

from demucs.apply import apply_model
from demucs.pretrained import get_model
from demucs.audio import AudioFile

from core.separator import BaseSeparator

class DemucsSeparator(BaseSeparator):
    def __init__(self, model_name: str = "htdemucs", device: t.Optional[str] = None):
        super().__init__(model_name)

        # Auto-detect device
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        print(f"Loading Demucs model '{self.model_name}' on device '{self.device}'...")
        self.model = get_model(self.model_name)
        self.model.to(self.device)
        self.model.eval()

    def separate(self, audio_file: Path, output_dir: Path) -> t.Dict[str, Path]:
        """
        Process the audio file chunk and extract stems using Demucs.
        Note: This expects a standard audio file (e.g. WAV).
        The main engine will handle chunking and stitching.
        """
        output_dir.mkdir(parents=True, exist_ok=True)

        # Load audio using torchaudio
        wav, sr = torchaudio.load(str(audio_file))

        # Demucs models have a required sample rate, usually 44100
        # If the sample rate doesn't match, we need to resample
        if sr != self.model.samplerate:
            wav = torchaudio.functional.resample(wav, sr, self.model.samplerate)
            sr = self.model.samplerate

        # Ensure it has the right number of channels (Demucs expects stereo or mono depending on model, usually stereo)
        # If mono, duplicate the channel
        if wav.shape[0] == 1:
            wav = wav.repeat(2, 1)

        # Apply model expects batch dimension, so shape should be [batch, channels, time]
        # In our case batch = 1
        wav = wav.unsqueeze(0).to(self.device)

        # Run inference
        # Note: apply_model handles its own internal chunking/shifts for memory,
        # but our wrapper provides large-scale multi-GB chunking.
        # So we just pass this specific chunk.
        with torch.no_grad():
            # separated shape: [batch, sources, channels, time]
            separated = apply_model(self.model, wav, shifts=1, split=True, overlap=0.25, progress=False)[0]

        # Save extracted stems
        stems = {}
        for idx, source_name in enumerate(self.model.sources):
            stem_tensor = separated[idx].cpu()

            # Save using soundfile
            out_path = output_dir / f"{source_name}.wav"

            # soundfile expects (frames, channels)
            sf.write(str(out_path), stem_tensor.numpy().T, sr)

            stems[source_name] = out_path

        return stems
