"""Read T41 geometry inside BoxViewer by way of AMS's Python interpreter.

``read_t41.py`` needs AMS's ``scm.plams`` ``KFReader``, which the project's own
interpreter does not have, and ``$AMSBIN/amspython`` is far too old an
interpreter to import the :mod:`boxmaker` package.  The two sides therefore
meet in the middle: this module runs ``amspython read_t41.py --json`` as a
subprocess and parses the JSON it prints.

A TAPE41 is large (``Arwen.t41`` is 364 MB) and a cold read costs a few
seconds, so each successful read is cached beside the file as a small JSON
sidecar.  The sidecar records the source size and modification time and is
reused only while both still match, so re-opening the same file is immediate
and a regenerated TAPE41 is re-read automatically.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypeAlias

__all__ = [
    "CACHE_SUFFIX",
    "READ_TIMEOUT_S",
    "T41Atoms",
    "T41BridgeError",
    "T41Grid",
    "cache_path",
    "load_t41",
    "parse_t41_json",
    "read_cache",
    "read_t41_json",
    "resolve_amspython",
    "write_cache",
]

#: Directory holding ``read_t41.py``; the child process runs from here.
STEPS_DIR: Final[Path] = Path(__file__).resolve().parents[1]

#: The reader the subprocess runs.
READ_T41_SCRIPT: Final[Path] = STEPS_DIR / "read_t41.py"

#: Suffix of the sidecar cache written beside a TAPE41.
CACHE_SUFFIX: Final[str] = ".geometry.json"

#: Directory scanned for a macOS AMS bundle when no environment variable is
#: set.  A module attribute so tests can point it somewhere empty.
APPLICATIONS_DIR: Path = Path("/Applications")

#: Seconds a single reader subprocess may run.  A 364 MB TAPE41 reads in a
#: few seconds; the allowance covers a much larger file on a loaded machine.
READ_TIMEOUT_S: Final[float] = 900.0

#: Shape of the injected subprocess hook: command line to stdout text.
CommandRunner: TypeAlias = Callable[[Sequence[str]], str]

#: Layout version recorded in the sidecar, so a stale format is ignored.
#: Version 2 adds the ``grid`` records to the cached geometry.
_CACHE_SCHEMA: Final[str] = "boxviewer-t41-v2"


class T41BridgeError(RuntimeError):
    """Raised when a T41 geometry cannot be obtained from AMS's reader."""


@dataclass(frozen=True)
class T41Grid:
    """The mesh a TAPE41 stores in its ``Grid`` section.

    Mirrors ``read_t41.T41Grid``; declared here so this module stays
    importable by the project interpreter, which has no ``scm.plams``.

    Attributes:
        origin: Grid ``Start_point`` (the first grid point) as an xyz tuple.
        point_counts: Number of grid points along x, y, and z.
        step_vectors: Per-point x, y, and z step vectors.
        side_lengths: Box lengths along the three grid axes,
            ``norm(step_vector) * (point_count - 1)``.
    """

    origin: tuple[float, float, float]
    point_counts: tuple[int, int, int]
    step_vectors: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]
    side_lengths: tuple[float, float, float]


@dataclass(frozen=True)
class T41Atoms:
    """The nuclear geometry of one T41/RKF file.

    Attributes:
        labels: Atom labels in the file's own order, e.g. ``("C", "H", "B")``.
        xyznuc: Flat ``x, y, z`` values, three per atom, in the file's stored
            units (a TAPE41 normally stores Bohr).
        unit_of_length: Value of ``Geometry/unit of length``, or ``None`` when
            the file omits it.
        grid: The mesh from the file's ``Grid`` section, or ``None`` when the
            file has none.
        source: File the geometry was read from.
        from_cache: Whether the values came from the sidecar cache.
    """

    labels: tuple[str, ...]
    xyznuc: tuple[float, ...]
    unit_of_length: float | None
    source: Path
    from_cache: bool = False
    grid: T41Grid | None = None

    def __len__(self) -> int:
        """Return the number of atoms."""
        return len(self.labels)

    def xyz(self, index: int) -> tuple[float, float, float]:
        """Return the stored coordinate triple of the 1-based ``index``.

        Raises:
            IndexError: If ``index`` is outside the atom range.
        """
        if not 1 <= index <= len(self.labels):
            raise IndexError(f"t41 atom index {index} is out of range")
        offset = 3 * (index - 1)
        triple = self.xyznuc[offset : offset + 3]
        return (triple[0], triple[1], triple[2])


def resolve_amspython() -> Path:
    """Locate the AMS Python interpreter that can import ``scm.plams``.

    Resolution order: ``$AMSPYTHON`` (an explicit override),
    ``$AMSBIN/amspython``, then the macOS application bundle install layout.

    Returns:
        The executable path.

    Raises:
        T41BridgeError: If no candidate exists on this machine.
    """
    candidates: list[Path] = []
    explicit = os.environ.get("AMSPYTHON", "").strip()
    if explicit:
        candidates.append(Path(explicit).expanduser())
    amsbin = os.environ.get("AMSBIN", "").strip()
    if amsbin:
        candidates.append(Path(amsbin).expanduser() / "amspython")
    if sys.platform == "darwin":
        candidates.extend(
            sorted(
                APPLICATIONS_DIR.glob(
                    "AMS*.app/Contents/Resources/amshome/bin/amspython"
                ),
                reverse=True,
            )
        )

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    searched = ", ".join(str(path) for path in candidates) or "no candidates"
    raise T41BridgeError(
        "could not find the AMS Python interpreter needed to read a .t41 file "
        f"(looked in: {searched}). Set AMSPYTHON to the path of amspython, or "
        "AMSBIN to the AMS bin directory."
    )


def _default_runner(command: Sequence[str]) -> str:
    """Run ``command`` from the steps directory and return its stdout.

    Raises:
        T41BridgeError: On launch failure, timeout, or a non-zero exit.
    """
    try:
        completed = subprocess.run(
            list(command),
            cwd=str(STEPS_DIR),
            capture_output=True,
            text=True,
            timeout=READ_TIMEOUT_S,
            check=False,
        )
    except OSError as exc:
        raise T41BridgeError(f"could not start {command[0]}: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise T41BridgeError(
            f"reading the .t41 took longer than {READ_TIMEOUT_S:g} s"
        ) from exc

    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        raise T41BridgeError(detail or f"reader exited with {completed.returncode}")
    return completed.stdout


def _parse_grid(value: object) -> T41Grid | None:
    """Convert the JSON ``grid`` key into :class:`T41Grid`.

    Args:
        value: The ``grid`` value from reader JSON: ``None``, a mapping with
            ``origin``, ``point_counts``, ``step_vectors`` and ``side_lengths``,
            or anything a malformed reader produces.

    Returns:
        The parsed grid, or ``None`` when absent.

    Raises:
        T41BridgeError: If the value is present but malformed.
    """
    if value is None:
        return None
    if not isinstance(value, dict):
        raise T41BridgeError("reader output has a malformed grid record")

    def float_tuple(raw: object, name: str, expected: int) -> tuple[float, ...]:
        if (
            isinstance(raw, (str, bytes))
            or not isinstance(raw, Sequence)
            or len(raw) != expected
        ):
            raise T41BridgeError(f"reader output grid has a malformed {name}")
        out: list[float] = []
        for item in raw:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise T41BridgeError(f"reader output grid has a non-numeric {name}")
            out.append(float(item))
        return tuple(out)

    counts_raw = value.get("point_counts")
    if (
        isinstance(counts_raw, (str, bytes))
        or not isinstance(counts_raw, Sequence)
        or len(counts_raw) != 3
    ):
        raise T41BridgeError("reader output grid has malformed point counts")
    counts: list[int] = []
    for item in counts_raw:
        if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
            raise T41BridgeError("reader output grid has non-positive point counts")
        counts.append(item)

    vectors_raw = value.get("step_vectors")
    if (
        isinstance(vectors_raw, (str, bytes))
        or not isinstance(vectors_raw, Sequence)
        or len(vectors_raw) != 3
    ):
        raise T41BridgeError("reader output grid has malformed step vectors")
    vectors = [float_tuple(vector, "step vector", 3) for vector in vectors_raw]

    origin = float_tuple(value.get("origin"), "origin", 3)
    side_lengths = float_tuple(value.get("side_lengths"), "side_lengths", 3)
    return T41Grid(
        origin=(origin[0], origin[1], origin[2]),
        point_counts=(counts[0], counts[1], counts[2]),
        step_vectors=(
            (vectors[0][0], vectors[0][1], vectors[0][2]),
            (vectors[1][0], vectors[1][1], vectors[1][2]),
            (vectors[2][0], vectors[2][1], vectors[2][2]),
        ),
        side_lengths=(side_lengths[0], side_lengths[1], side_lengths[2]),
    )


def parse_t41_json(payload: object, source: Path) -> T41Atoms:
    """Convert a reader JSON payload into :class:`T41Atoms`.

    Args:
        payload: Object decoded from ``read_t41.py --json`` stdout.
        source: File the geometry is attributed to.

    Returns:
        The parsed geometry.

    Raises:
        T41BridgeError: If the payload is not the expected record set.
    """
    if not isinstance(payload, dict):
        raise T41BridgeError("reader output is not a JSON object")

    labels_value = payload.get("labels")
    xyz_value = payload.get("xyznuc")
    unit_value = payload.get("unit_of_length")

    if not isinstance(labels_value, list) or not labels_value:
        raise T41BridgeError("reader output has no labels")
    labels = tuple(str(label).strip() for label in labels_value)
    if any(not label for label in labels):
        raise T41BridgeError("reader output has an empty label")

    if isinstance(xyz_value, (str, bytes)) or not isinstance(xyz_value, Sequence):
        raise T41BridgeError("reader output has no coordinates")
    coordinates: list[float] = []
    for value in xyz_value:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise T41BridgeError("reader output has a non-numeric coordinate")
        coordinates.append(float(value))
    if len(coordinates) != 3 * len(labels):
        raise T41BridgeError(
            f"reader output has {len(coordinates)} coordinate values for "
            f"{len(labels)} labels"
        )

    unit: float | None
    if unit_value is None:
        unit = None
    elif isinstance(unit_value, bool) or not isinstance(unit_value, (int, float)):
        raise T41BridgeError("reader output has a non-numeric unit of length")
    else:
        unit = float(unit_value)

    return T41Atoms(
        labels,
        tuple(coordinates),
        unit,
        source,
        grid=_parse_grid(payload.get("grid")),
    )


def read_t41_json(
    path: Path,
    runner: CommandRunner | None = None,
    interpreter: Path | None = None,
) -> T41Atoms:
    """Read one T41 file by running ``read_t41.py --json`` under amspython.

    Args:
        path: The ``.t41`` (or other RKF) file.
        runner: Optional subprocess hook, injectable for tests.
        interpreter: Optional interpreter override; default is
            :func:`resolve_amspython`.

    Returns:
        The geometry as stored in the file.

    Raises:
        T41BridgeError: If the interpreter, reader, subprocess, or payload
            fails.
    """
    executable = interpreter if interpreter is not None else resolve_amspython()
    run = runner if runner is not None else _default_runner
    command = [str(executable), str(READ_T41_SCRIPT), "--json", str(path)]
    stdout = run(command)

    try:
        payload = json.loads(stdout)
    except (json.JSONDecodeError, TypeError) as exc:
        raise T41BridgeError(f"reader output is not valid JSON: {exc}") from exc
    return parse_t41_json(payload, path)


def cache_path(path: Path) -> Path:
    """Return the sidecar cache path for the T41 file ``path``."""
    return path.with_name(path.name + CACHE_SUFFIX)


def _signature(path: Path) -> tuple[int, int]:
    """Return the ``(size, mtime)`` pair a cache entry is validated against."""
    info = path.stat()
    return (int(info.st_size), int(info.st_mtime))


def read_cache(path: Path) -> T41Atoms | None:
    """Return a still-valid cached geometry for ``path``, else ``None``.

    A cache entry is valid only when the sidecar's recorded size and
    modification time match the file on disk, so a regenerated TAPE41 is never
    served from a stale entry.  Any other problem (missing, unreadable,
    malformed, wrong schema) also yields ``None``: the cache is an
    optimisation and must never block a read.
    """
    sidecar = cache_path(path)
    try:
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict) or payload.get("schema") != _CACHE_SCHEMA:
        return None
    if payload.get("signature") != list(_signature(path)):
        return None

    geometry = parse_t41_json(payload.get("geometry"), path)
    return T41Atoms(
        labels=geometry.labels,
        xyznuc=geometry.xyznuc,
        unit_of_length=geometry.unit_of_length,
        source=path,
        from_cache=True,
        grid=geometry.grid,
    )


def write_cache(path: Path, geometry: T41Atoms) -> None:
    """Write ``geometry`` to the sidecar cache beside ``path``.

    Failures are ignored: a cache that cannot be written only costs a re-read.
    """
    payload = {
        "schema": _CACHE_SCHEMA,
        "signature": list(_signature(path)),
        "geometry": {
            "source": str(path),
            "nnuc": len(geometry.labels),
            "labels": list(geometry.labels),
            "xyznuc": list(geometry.xyznuc),
            "unit_of_length": geometry.unit_of_length,
            "grid": (
                None
                if geometry.grid is None
                else {
                    "origin": list(geometry.grid.origin),
                    "point_counts": list(geometry.grid.point_counts),
                    "step_vectors": [
                        list(vector) for vector in geometry.grid.step_vectors
                    ],
                    "side_lengths": list(geometry.grid.side_lengths),
                }
            ),
        },
    }
    sidecar = cache_path(path)
    temporary = sidecar.with_name(sidecar.name + ".tmp")
    try:
        temporary.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        temporary.replace(sidecar)
    except OSError:
        temporary.unlink(missing_ok=True)


def load_t41(
    path: Path,
    runner: CommandRunner | None = None,
    interpreter: Path | None = None,
    use_cache: bool = True,
) -> T41Atoms:
    """Load a T41 geometry, from the sidecar cache when it is still valid.

    Args:
        path: The ``.t41`` (or other RKF) file.
        runner: Optional subprocess hook, injectable for tests.
        interpreter: Optional interpreter override.
        use_cache: Set ``False`` to force a fresh reader subprocess.

    Returns:
        The geometry, with :attr:`T41Atoms.from_cache` reporting the source.

    Raises:
        T41BridgeError: If the file is missing or the reader path fails.
    """
    if not path.is_file():
        raise T41BridgeError(f"file does not exist or is not a regular file: {path}")
    if use_cache:
        cached = read_cache(path)
        if cached is not None:
            return cached

    geometry = read_t41_json(path, runner=runner, interpreter=interpreter)
    write_cache(path, geometry)
    return geometry
