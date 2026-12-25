"""KUROK2D M7.0D Audio Analysis Pipeline package."""

ANALYZER_NAME = "kurok2d-audio-analyzer"
ANALYZER_VERSION = "1.0.0"
AUDIO_ANALYSIS_SCHEMA_VERSION = 1

# Documented resource bounds (Refinement 8)
MAX_INPUT_WAV_BYTES = 256 * 1024 * 1024       # 256 MiB per WAV file
MAX_OUTPUT_BYTES_PER_RUN = 512 * 1024 * 1024  # 512 MiB per analysis run
FFMPEG_TIMEOUT_SECS = 60
MAX_TARGETS_PER_PACKAGE = 128
MAX_BATCH_ITEMS = 256
