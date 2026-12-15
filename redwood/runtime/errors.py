class ExecutionError(RuntimeError):
    """Base error for rejected, cancelled or failed execution."""


class BusyError(ExecutionError):
    """Another session is executing. The rejected session can retry."""


class CancelledError(ExecutionError):
    """Execution was cancelled; the model session must be closed."""
