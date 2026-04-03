import torch
import typing as t
from pathlib import Path
import soundfile as sf
import torchaudio

from demucs.apply import apply_model
from demucs.pretrained import get_model
from demucs.audio import AudioFile

from core.separator import BaseSeparator

import platform

class DemucsSeparator(BaseSeparator):
    def __init__(self, model_name: str = "htdemucs_ft", device: t.Optional[str] = None):
        super().__init__(model_name)

        # Auto-detect device
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available() and platform.system() == "Darwin":
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        print(f"Loading Demucs model '{self.model_name}' on device '{self.device}'...")
        print("Note: If the model is not found locally, it will be downloaded now. This may take a few minutes...")
        self.model = get_model(self.model_name)
        self.model.to(self.device)
        self.model.eval()

    def preload(self, audio_file: Path) -> t.Tuple[torch.Tensor, int]:
        # Load audio using torchaudio on CPU first (background thread)
        # We explicitly set backend to 'soundfile' or 'sox' to avoid the missing torchcodec issue
        try:
            import torchaudio.backend.soundfile_backend
            torchaudio.set_audio_backend("soundfile")
        except Exception:
            pass

        # If torchaudio load fails due to torchcodec, we can just use soundfile directly
        # and convert to tensor
        import soundfile as sf
        data, sr = sf.read(str(audio_file), always_2d=True)
        # Convert from (frames, channels) numpy array to (channels, frames) torch tensor
        wav = torch.from_numpy(data.T).float()
        return wav, sr

    def separate_tensor(self, preloaded_data: t.Tuple[torch.Tensor, int], output_dir: Path) -> t.Dict[str, Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        wav, sr = preloaded_data

        # Move directly to device for hardware-accelerated resampling if needed
        wav = wav.to(self.device)

        # Demucs models have a required sample rate, usually 44100
        # If the sample rate doesn't match, we need to resample on the GPU/MPS
        if sr != self.model.samplerate:
            wav = torchaudio.functional.resample(wav, sr, self.model.samplerate)
            sr = self.model.samplerate

        # Ensure it has the right number of channels
        if wav.shape[0] == 1:
            wav = wav.repeat(2, 1)

        wav = wav.unsqueeze(0)

        # Optimized for Apple Silicon: shift=1, overlap=0.25
        with torch.no_grad():
            separated = apply_model(self.model, wav, shifts=1, split=True, overlap=0.25, progress=False)[0]

        del wav

        stems = {}
        for idx, source_name in enumerate(self.model.sources):
            stem_tensor = separated[idx].cpu()
            out_path = output_dir / f"{source_name}.wav"
            sf.write(str(out_path), stem_tensor.numpy().T, sr)
            stems[source_name] = out_path
            del stem_tensor

        del separated

        if self.device.type == "mps":
            torch.mps.empty_cache()
        elif self.device.type == "cuda":
            torch.cuda.empty_cache()

        return stems

    def separate(self, audio_file: Path, output_dir: Path) -> t.Dict[str, Path]:
        """
        Process the audio file chunk and extract stems using Demucs.
        Note: This expects a standard audio file (e.g. WAV).
        """
        data = self.preload(audio_file)
        return self.separate_tensor(data, output_dir)
