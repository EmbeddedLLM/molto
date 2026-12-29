"""How importing Molto affects the loguru logger that it shares with the application."""

import subprocess
import sys

_APPLICATION = """
import sys

from loguru import logger

logger.remove()
logger.add(sys.stdout, level="DEBUG", format="{message}")

import molto
from molto.utils.telemetry import record_safely

logger.info("application record")
record_safely(lambda value: value.missing, None)
"""


def test_import_keeps_application_sinks_and_hides_molto_records() -> None:
    """Ensures an application that configured loguru first keeps its sink, without Molto's records.

    Importing `molto` used to remove every sink in the process without an error.
    The failing `record_safely()` call logs Molto's only record.
    A subprocess is needed because `tests/conftest.py` has already imported `molto`.
    """
    result = subprocess.run(
        [sys.executable, "-c", _APPLICATION], capture_output=True, text=True, check=True
    )
    assert result.stdout == "application record\n"
