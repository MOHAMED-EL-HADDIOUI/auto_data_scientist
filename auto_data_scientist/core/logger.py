"""Centralized logging configuration for the Auto Data Scientist platform."""

import logging
import sys


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure and return the root logger for the application.

    Sets up a standardized format with timestamps, module names,
    and log levels for consistent debugging across all modules.
    """
    root_logger = logging.getLogger("auto_data_scientist")
    if root_logger.handlers:
        return root_logger

    root_logger.setLevel(level)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    return root_logger
