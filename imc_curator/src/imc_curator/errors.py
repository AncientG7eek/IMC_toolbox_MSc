"""Expected user-facing errors raised by curator workflows."""


class CuratorUserError(Exception):
    """An actionable workflow error that should not show a traceback."""

    def __init__(self, message: str, exit_code: int = 2) -> None:
        super().__init__(message)
        self.exit_code = exit_code
