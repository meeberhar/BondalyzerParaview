"""Default output location for files derived from a ``.plt``.

One shim so the converters in this directory share a single rule: an artifact
generated from a ``.plt`` is written **beside that dataset**, never into the
current working directory. The rule itself lives in
:func:`gba_topology2.src.data_paths.default_output_path`; this module only makes
it importable from scripts that are run directly
(``sys.path[0]`` is this directory) as well as from the installed package.

Why the rule exists: the research datasets live outside the checkout, in
``../Data/PLT``. A converter that wrote to the working directory scattered one
set of generated files per launch directory -- the clutter the ``Data``
directory was created to remove. Writing beside the input also keeps a
conversion next to the file it describes, which is what ``trame_viewer.py``'s
mtime staleness checks assume.

:func:`companion_plt_for` is the reverse lookup, used to regenerate a cached
conversion. It searches the generated file's own directory and then
``$BONDALYZER_PLT_DIR``; it never searches the working directory and never
guesses a dataset name.
"""

from __future__ import annotations

try:
    from gba_topology2.src.data_paths import (
        companion_plt_for,
        default_output_path,
    )
except ImportError as exc:  # pragma: no cover - the package is installed
    raise ImportError(
        "the BondalyzerParaView converters need gba_topology2.src.data_paths "
        "to place their output beside the input .plt. Run them with the "
        "project's environment, e.g. "
        "`uv run python BondalyzerParaView/plt_1d_to_vtm.py <file>.plt`."
    ) from exc

__all__ = ["companion_plt_for", "default_output_path"]
