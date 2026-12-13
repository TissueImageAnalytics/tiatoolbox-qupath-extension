"""Consistent stderr messages for the sidecar and its training workers."""

import logging
import sys


# Routine TIAToolbox advisories that QuPath users cannot act on. They stay
# available at DEBUG level.
_ROUTINE_MESSAGES = (
    "Rust extension not available",
    "GPU is not compatible with torch.compile",
    "No GPU detected or cuda not installed, torch.compile",
    "Metadata: Objective power inferred",
    # Logged for every PNG, JPEG or plain TIFF opened. A pixel size missing from
    # both the file and QuPath is reported as an error that says what to do.
    "Raw data is None.",
    "Unknown scale (no objective_power or mpp)",
)


class _HideRoutineMessages(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno > logging.WARNING or not str(record.msg).startswith(_ROUTINE_MESSAGES):
            return True
        return logging.getLogger().isEnabledFor(logging.DEBUG)


def configure_logging(level: str | int) -> None:
    """One format on stderr, which QuPath maps to its own log levels."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    handler.addFilter(_HideRoutineMessages())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
    # py4j logs every connection open/close at INFO ("Closing down clientserver
    # connection ..."), which the Java side triggers every couple of seconds and
    # floods the log with normal lifecycle noise. Quiet py4j's INFO logs.
    logging.getLogger("py4j").setLevel(logging.WARNING)


def configure_worker(worker_id: int, *, level: int) -> None:
    """PyTorch invokes this even when spawn skips the package's __main__."""
    configure_logging(level)
