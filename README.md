# AI Stem Extractor

A high-performance, production-ready application to extract audio stems (vocals, drums, bass, other) from ANY media file, specifically optimized for extremely large files and Apple Silicon (M1/M2/M3).

## Features
- **No File Size Limitations**: Streams and chunks media automatically.
- **Hardware Acceleration**: Auto-detects and uses Apple Metal (MPS), NVIDIA CUDA, or falls back to CPU.
- **Pluggable Models**: Defaults to the high-quality `htdemucs_ft` model.
- **Flexible Interfaces**: Includes a robust CLI and a REST API with a simple web interface.

## Installation (macOS / Apple Silicon)

1. **Install FFmpeg**:
   ```bash
   brew install ffmpeg
   ```

2. **Install Python Dependencies**:
   It is recommended to use a virtual environment.
   ```bash
   pip install -r requirements.txt
   ```
   *Note: MPS (Metal Performance Shaders) is included natively in the standard macOS PyTorch build. Do not use the CUDA wheels on macOS.*

## Installation (Linux / NVIDIA)

1. **Install FFmpeg**:
   ```bash
   sudo apt-get update && sudo apt-get install -y ffmpeg
   ```

2. **Install Python Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Command Line Interface

```bash
# Basic usage
python stem-extractor.py input_media.mp4 -o ./output

# Customizing outputs and chunking
python stem-extractor.py input_media.mp4 --format flac --samplerate 48000 --chunk-duration 600

# Run hardware benchmark
python stem-extractor.py --benchmark
```

### Server / UI Mode

To launch the FastAPI backend and web interface:
```bash
python stem-extractor.py --server --port 8000
```
Then navigate to `http://localhost:8000` in your browser.
