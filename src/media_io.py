"""Prepare uploaded audio and video files for music retrieval."""

import shutil
import subprocess
from pathlib import Path


AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
VIDEO_SUFFIXES = {".mp4"}
SUPPORTED_SUFFIXES = AUDIO_SUFFIXES | VIDEO_SUFFIXES


class MediaInputError(ValueError):
    """Raised when an uploaded media file cannot be used as a query."""


def find_ffmpeg():
    """Return the FFmpeg executable path, or None when it is unavailable."""
    try:
        import imageio_ffmpeg
    except ImportError:
        return shutil.which("ffmpeg")

    try:
        return imageio_ffmpeg.get_ffmpeg_exe()
    except RuntimeError:
        return shutil.which("ffmpeg")


def ffmpeg_setup_message():
    return (
        "FFmpeg is not available. Install the project dependencies with "
        "`python -m pip install -r requirements.txt`. If FFmpeg is still missing, "
        "install FFmpeg on your computer and make sure `ffmpeg -version` works. "
        "WAV queries can still be used without FFmpeg."
    )


def prepare_query_audio(input_path, output_directory):
    """Return an audio path and whether the original query was a WAV file.

    WAV files pass through unchanged so they keep the validated input path and
    existing sample-rate conversion behavior. Other supported formats are
    decoded by FFmpeg into a temporary PCM WAV file.
    """
    if not input_path:
        raise MediaInputError("Please upload an audio file or an MP4 video.")

    source_path = Path(input_path)
    if not source_path.is_file():
        raise MediaInputError("The uploaded media file could not be found.")

    suffix = source_path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        allowed = "WAV, MP3, FLAC, OGG, M4A, or MP4 with an audio track"
        raise MediaInputError(f"Unsupported file type. Please upload {allowed}.")

    if suffix == ".wav":
        return source_path, True

    ffmpeg_executable = find_ffmpeg()
    if ffmpeg_executable is None:
        raise MediaInputError(ffmpeg_setup_message())

    output_path = Path(output_directory) / "query.wav"
    command = [
        ffmpeg_executable,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source_path),
        "-map",
        "0:a:0",
        "-vn",
        "-sn",
        "-dn",
        "-c:a",
        "pcm_s16le",
        "-f",
        "wav",
        str(output_path),
    ]

    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
    except OSError as error:
        raise MediaInputError(ffmpeg_setup_message()) from error

    output_is_empty = not output_path.is_file() or output_path.stat().st_size == 0
    if result.returncode != 0 or output_is_empty:
        error_text = result.stderr.lower()
        if "matches no streams" in error_text or "does not contain any stream" in error_text:
            raise MediaInputError("No audio track was found in this file.")
        raise MediaInputError(
            "Could not decode this file. Check that it is a supported audio file "
            "or an MP4 video with an audio track."
        )

    return output_path, False
