
import sys
from pathlib import Path

try:
  from utils.logger import logger
except ModuleNotFoundError:
  sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
  from utils.logger import logger


def tool_error(
    tool_name:str,
    error_type : str,
    message:str,
    retryable:bool=False
)->dict:
  logger.warning("%s failed (%s): %s", tool_name, error_type, message)
  return {
    "success":False,
    "tool": tool_name,
    "error_type": error_type,
    "message": message,
    "retryable": retryable
  }