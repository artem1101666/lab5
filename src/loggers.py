import logging
import sys
from typing import Text, Union


def get_logger(name: Text = __name__,
               log_level: Union[Text, int] = logging.DEBUG) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(log_level)
    if logger.hasHandlers():
        logger.handlers.clear()
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(
        "%(asctime)s — %(name)s — %(levelname)s — %(message)s"))
    logger.addHandler(handler)
    logger.propagate = False
    return logger
