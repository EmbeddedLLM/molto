from loguru import logger

from molto.core import Molto, MoltoStream

# loguru has one logger for the whole process,
# so Molto's records would otherwise reach the application's sinks.
# This hides only Molto's records. An application shows them with `logger.enable("molto")`.
logger.disable("molto")

__all__ = [
    "Molto",
    "MoltoStream",
]
