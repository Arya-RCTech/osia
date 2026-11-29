"""
shell_ops.py — Cancellable shell execution tool for OSIA.
Part of §2A File Operations from 6_Tools_Implementation_Plan.md.
"""

from typing import Dict, Any
from pydantic import BaseModel, Field

try:
    from tools.tool_cancel import run_cancellable_subprocess
except ImportError:
    from tool_cancel import run_cancellable_subprocess  # type: ignore[import-not-found]


# ── Pydantic Schema ─────────────────────────────────────────────────────────

class RunShellSchema(BaseModel):
    command: str = Field(description="Shell command to execute.")


# ── Tool Implementation ─────────────────────────────────────────────────────

def run_shell(command: str) -> Dict[str, Any]:
    """Executes a shell command with a 60-second timeout and immediate cancellation support."""
    try:
        rc, raw_out, raw_err, timed_out, cancelled = run_cancellable_subprocess(
            command,
            shell=True,
            timeout=60.0,
        )
        MAX_OUTPUT = 16000
        stdout = raw_out if len(raw_out) <= MAX_OUTPUT else raw_out[:MAX_OUTPUT]
        stderr = raw_err if len(raw_err) <= MAX_OUTPUT else raw_err[:MAX_OUTPUT]
        if cancelled:
            return {
                "error": "Command cancelled by user.",
                "stdout": stdout,
                "stderr": stderr,
                "code": -1,
                "cancelled": True,
            }
        if timed_out:
            return {
                "error": "Command execution timed out after 60 seconds.",
                "stdout": stdout,
                "stderr": stderr,
                "code": -1,
            }
        return {
            "stdout": stdout,
            "stderr": stderr,
            "code": rc,
        }
    except Exception as e:
        return {"error": str(e), "stdout": "", "stderr": "", "code": -1}
