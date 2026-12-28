import  subprocess
from uuid import uuid4
import sys
from pathlib import Path
from langchain_core.tools import tool

try:
  from utils.logger import logger
  from utils.errors import tool_error
except ModuleNotFoundError:
  sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
  from utils.logger import logger
  from utils.errors import tool_error
from tools.documents import ATTACHMENTS_DIR

@tool
def execute_python(code:str)->dict:
  """Execute Python code in an isolated Docker Container."""
  logger.info("execute_python called")

  container_name = f"gaia-python-{uuid4().hex}"

  command = [
    "docker","run",
    "--rm",
    "--mount",
    f"type=bind,source={ATTACHMENTS_DIR},target=/attachments,readonly",
    "--name",container_name,
    "--network","none",
    "--memory","256m",
    "--memory-swap","256m",
    "--cpus","0.5",
    "--pids-limit","32",
    "--read-only",
    "--cap-drop","ALL",
    "--security-opt","no-new-privileges",
    "--user","65534:65534",
    "--log-driver","none",
    "gaia-python:1.0",
    "python","-B","-c",code
  ]
  try:
    result = subprocess.run(
      command,
      capture_output =True,
      text =True,
      timeout =15,
      encoding ="utf-8",
      errors="replace"
    )
    return {
      "stdout" : result.stdout[:10000],
      "stderr" : result.stderr[:10000],
      "exit_code":result.returncode
    }
  except subprocess.TimeoutExpired as e:
    return tool_error("execute_python", type(e).__name__, "Execution timed out", retryable=True)
  except OSError as e:
     
    return tool_error("execute_python", type(e).__name__, "Docker execution unavailable.", retryable=False)

  finally:
    try:
      subprocess.run(
        ["docker","rm","-f",container_name],
        capture_output=True,
        timeout=10
      )
    except (OSError,subprocess.TimeoutExpired):
      pass


 


COMPUTATION_TOOLS = [
    execute_python
]