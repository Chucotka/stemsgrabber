import argparse
import sys
import time
import logging
from pathlib import Path
from core.job_manager import JobManager
from core.processor import AudioProcessor
from core.demucs_separator import DemucsSeparator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def process_cli(args):
    input_file = Path(args.input)
    output_dir = Path(args.output)

    # We will use a dedicated work directory for this job based on the input filename
    work_dir = Path(args.work_dir) / input_file.stem
    work_dir.mkdir(parents=True, exist_ok=True)

    job_manager = JobManager(work_dir)

    logger.info(f"Starting extraction for {input_file}")

    # Initialize Demucs
    separator = DemucsSeparator(model_name="htdemucs", device=args.device)

    processor = AudioProcessor(
        separator=separator,
        chunk_duration_sec=args.chunk_duration,
        overlap_sec=args.overlap
    )

    # For progress monitoring in CLI, we can't easily run it async without thread trickery.
    # We'll just rely on the logging output from the processor.
    try:
        processor.process_file(
            input_file=input_file,
            work_dir=work_dir,
            output_dir=output_dir,
            job_manager=job_manager
        )
        processor.export_format(
            output_dir=output_dir,
            stem_names=["vocals", "drums", "bass", "other"],
            target_format=args.format,
            target_samplerate=args.samplerate
        )
        logger.info(f"Done! Stems saved to {output_dir}")
    except Exception as e:
        logger.error(f"Processing failed: {e}")
        job_manager.set_status("failed")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="AI Stem Extractor")

    # CLI mode arguments
    parser.add_argument("input", type=str, nargs="?", help="Input media file path")
    parser.add_argument("--output", "-o", type=str, default="./out", help="Output directory path")
    parser.add_argument("--work-dir", type=str, default="./work", help="Temporary working directory for chunks")
    parser.add_argument("--device", type=str, default=None, help="Device to use (cuda, mps, cpu). Default: auto-detect")
    parser.add_argument("--chunk-duration", type=int, default=300, help="Chunk duration in seconds (default: 300)")
    parser.add_argument("--overlap", type=int, default=2, help="Overlap between chunks in seconds (default: 2)")

    parser.add_argument("--format", type=str, default="wav", help="Output format (default: wav).")
    parser.add_argument("--samplerate", type=int, default=44100, help="Output sample rate (default: 44100).")

    # Server mode argument
    parser.add_argument("--server", action="store_true", help="Launch FastAPI server instead of CLI processing")
    parser.add_argument("--port", type=int, default=8000, help="Server port (default: 8000)")

    # Benchmark mode argument
    parser.add_argument("--benchmark", action="store_true", help="Run a hardware performance benchmark (60s audio)")

    args = parser.parse_args()

    if args.benchmark:
        from cli.benchmark import run_benchmark
        run_benchmark()
    elif args.server:
        import uvicorn
        logger.info(f"Starting server on port {args.port} with optimized workers and uvloop...")
        # Since uvicorn.run with workers > 1 requires an import string instead of the app object:
        uvicorn.run("api.main:app", host="0.0.0.0", port=args.port, workers=2, loop="uvloop")
    else:
        if not args.input:
            parser.error("The 'input' argument is required unless running in --server mode.")

        process_cli(args)

if __name__ == "__main__":
    main()
