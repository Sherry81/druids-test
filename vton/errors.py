"""Typed errors with stable exit codes so the CLI/API can return clear messages."""


class VTONError(Exception):
    """Base class. `code` is used as the CLI exit code and in API error payloads."""

    code = 1
    kind = "error"

    def __init__(self, message: str, *, path: str | None = None):
        self.path = path
        super().__init__(f"{message}" + (f" [{path}]" if path else ""))

    def to_dict(self) -> dict:
        return {"error": self.kind, "message": str(self), "path": self.path, "code": self.code}


class UnsupportedFileError(VTONError):
    code = 2
    kind = "unsupported_file"


class UnreadableFileError(VTONError):
    code = 3
    kind = "unreadable_file"


class InvalidInputError(VTONError):
    code = 4
    kind = "invalid_input"


class MannequinNotFoundError(VTONError):
    code = 5
    kind = "mannequin_not_found"


class BackendUnavailableError(VTONError):
    code = 6
    kind = "backend_unavailable"
