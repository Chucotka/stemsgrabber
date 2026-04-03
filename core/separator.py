import abc
import typing as t
from pathlib import Path

class BaseSeparator(abc.ABC):
    """
    Abstract base class for audio separation models.
    """

    def __init__(self, model_name: str = "htdemucs"):
        self.model_name = model_name

    @abc.abstractmethod
    def separate(self, audio_file: Path, output_dir: Path) -> t.Dict[str, Path]:
        """
        Process the audio file and extract stems.

        Args:
            audio_file (Path): Path to the input audio file.
            output_dir (Path): Path where the separated stems should be saved.

        Returns:
            Dict[str, Path]: A dictionary mapping stem names (e.g. 'vocals', 'drums')
            to the paths of the extracted audio files.
        """
        pass

    def preload(self, audio_file: Path) -> t.Any:
        """
        Optional: Preload audio file into memory/tensor.
        Returns the preloaded data, which can then be passed to separate() if supported.
        """
        pass

    def separate_tensor(self, preloaded_data: t.Any, output_dir: Path) -> t.Dict[str, Path]:
        """
        Optional: Process already-loaded tensor.
        """
        pass
