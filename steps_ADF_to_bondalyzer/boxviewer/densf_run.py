"""Generate a Densf run script from the example template and current box grid."""

from __future__ import annotations

import math
import stat
from collections.abc import Sequence
from pathlib import Path

__all__ = ["DENSF_TEMPLATE_PATH", "write_densf_run"]

DENSF_TEMPLATE_PATH = Path(__file__).resolve().parents[1] / "Examp_Densf.run"


def _format_vector_line(vector: Sequence[float], extent: float, newline: str) -> str:
    """Format one direction vector and its grid extent."""
    values = (*vector, extent)
    return " " + " ".join(f"{value:.15g}" for value in values) + newline


def write_densf_run(
    template_path: Path,
    output_directory: Path,
    origin: Sequence[float],
    spacing: float,
    grid_points: Sequence[int],
    vectors: Sequence[Sequence[float]],
) -> Path:
    """Write a numbered densf script beside the molecule run file.

    The template's 7th–11th lines are replaced with the grid origin, grid
    counts, and each box direction vector with its corresponding grid extent.
    The isotropic ``spacing`` is not written on its own line: densf takes the
    origin on line 7 and derives the spacing from each vector's extent divided
    by its point count. All other template lines are preserved.

    Args:
        template_path: Example densf script used as the template.
        output_directory: Directory containing the molecule ``.run`` file.
        origin: Grid origin ``(x, y, z)`` in Angstrom (the box corner).
        spacing: Positive grid spacing in Angstrom.
        grid_points: Grid counts ``(nx, ny, nz)``.
        vectors: The three box direction vectors ``(v1, v2, v3)``.

    Returns:
        The path written. Existing files are never overwritten; subsequent
        names use ``densf_1.run``, ``densf_2.run``, and so on.

    Raises:
        OSError: If the template cannot be read or output cannot be written.
        ValueError: If grid dimensions are invalid or the template has fewer
            than eleven lines.
    """
    if len(origin) != 3 or any(not math.isfinite(component) for component in origin):
        raise ValueError("grid origin must contain three finite numbers")
    if not math.isfinite(spacing) or spacing <= 0.0:
        raise ValueError("grid spacing must be finite and positive")
    if len(grid_points) != 3 or any(
        isinstance(count, bool) or not isinstance(count, int) or count <= 0
        for count in grid_points
    ):
        raise ValueError("grid points must be three positive integers")
    if len(vectors) != 3 or any(
        len(vector) != 3 or any(not math.isfinite(component) for component in vector)
        for vector in vectors
    ):
        raise ValueError("box directions must contain three finite 3D vectors")

    with template_path.open("r", encoding="utf-8", newline="") as template_file:
        lines = template_file.readlines()
    if len(lines) < 11:
        raise ValueError("Densf template must contain at least eleven lines")

    newline = "\r\n" if any("\r\n" in line for line in lines) else "\n"
    nx, ny, nz = grid_points
    ox, oy, oz = (float(component) for component in origin)
    lines[6:11] = [
        f" {ox:.15g} {oy:.15g} {oz:.15g}{newline}",
        f"{nx} {ny} {nz}{newline}",
        _format_vector_line(vectors[0], nx * spacing, newline),
        _format_vector_line(vectors[1], ny * spacing, newline),
        _format_vector_line(vectors[2], nz * spacing, newline),
    ]

    output_directory.mkdir(parents=True, exist_ok=True)
    suffix = 0
    while True:
        filename = "densf.run" if suffix == 0 else f"densf_{suffix}.run"
        output_path = output_directory / filename
        try:
            output_file = output_path.open("x", encoding="utf-8", newline="")
        except FileExistsError:
            suffix += 1
            continue
        try:
            with output_file:
                output_file.writelines(lines)
            output_path.chmod(stat.S_IMODE(template_path.stat().st_mode))
        except OSError:
            output_path.unlink(missing_ok=True)
            raise
        return output_path
