"""Shared exceptions for nornir-imageregistration."""

from __future__ import annotations

__all__ = ["AssembleTileError", "MissingTilesetInputError", "as_missing_tileset_error"]


class AssembleTileError(RuntimeError):
    """Raised when tiles could not be read or warped while assembling an image.

    The image would have holes where those tiles belong, so no image is returned.
    """

    failed_tiles: list[str]
    reasons: list[str]

    def __init__(self, failures: list[tuple[str, str]]) -> None:
        self.failed_tiles = [path for path, _ in failures]
        self.reasons = [reason for _, reason in failures]
        details = "\n".join(f"  {path}: {reason}" for path, reason in failures)
        super().__init__(f"Assemble failed: {len(failures)} tile(s) could not be read or warped\n{details}")


class MissingTilesetInputError(FileNotFoundError):
    """Raised when required pyramid tile paths are absent (input files or output directories)."""

    output_path: str
    missing_paths: list[str]

    def __init__(
        self,
        output_path: str,
        missing_paths: list[str],
        *,
        for_output: bool = False,
    ) -> None:
        self.output_path = output_path
        self.missing_paths = missing_paths
        if for_output:
            message = f"Cannot write tile output {output_path}; missing: {missing_paths}"
        else:
            message = f"No input tiles for {output_path}; missing: {missing_paths}"
        super().__init__(message)


def as_missing_tileset_error(
    output_path: str,
    missing_paths: list[str],
    cause: BaseException,
    *,
    for_output: bool = False,
) -> MissingTilesetInputError:
    """Build MissingTilesetInputError chained from a save/copy ENOENT."""
    error = MissingTilesetInputError(output_path, missing_paths, for_output=for_output)
    error.__cause__ = cause
    return error
