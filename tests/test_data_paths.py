"""Unit tests for :mod:`gba_topology2.src.data_paths`.

The module decides where every input file is found, so its resolution order and
its failure messages are the behaviour under test -- not the existence of the
real data, which is exactly what the module says is not guaranteed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from gba_topology2.src import data_paths

# ---------------------------------------------------------------------------
# Repository layout
# ---------------------------------------------------------------------------


def test_repo_root_is_the_checkout_containing_the_module() -> None:
    """The root is derived from __file__, not the working directory."""
    root = data_paths.repo_root()

    assert root.name == "BondalyzerParaview"
    assert (root / "gba_topology2" / "src" / "data_paths.py").is_file()


def test_defaults_are_the_sibling_data_directory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no environment set, data lives in ``<repo>/../Data``."""
    monkeypatch.delenv(data_paths.PLT_DIR_ENV, raising=False)
    monkeypatch.delenv(data_paths.RUN_DIR_ENV, raising=False)

    assert data_paths.plt_dir() == data_paths.repo_root().parent / "Data" / "PLT"
    assert data_paths.run_dir() == data_paths.repo_root().parent / "Data" / "run-files"


# ---------------------------------------------------------------------------
# Environment overrides
# ---------------------------------------------------------------------------


def test_environment_variables_override_the_defaults(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A configured directory wins, for both kinds of input."""
    monkeypatch.setenv(data_paths.PLT_DIR_ENV, str(tmp_path / "plt"))
    monkeypatch.setenv(data_paths.RUN_DIR_ENV, str(tmp_path / "run"))

    assert data_paths.plt_dir() == (tmp_path / "plt").resolve()
    assert data_paths.run_dir() == (tmp_path / "run").resolve()


@pytest.mark.parametrize("value", ["", "   "])
def test_blank_environment_falls_back_to_the_default(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    """An exported-but-empty variable is not a location."""
    monkeypatch.setenv(data_paths.PLT_DIR_ENV, value)

    assert data_paths.plt_dir() == data_paths.repo_root().parent / "Data" / "PLT"


def test_tilde_in_the_environment_is_expanded(monkeypatch: pytest.MonkeyPatch) -> None:
    """A ``~`` in the variable resolves against the home directory."""
    monkeypatch.setenv(data_paths.PLT_DIR_ENV, "~/somewhere")

    assert data_paths.plt_dir() == Path("~/somewhere").expanduser().resolve()


def test_directories_are_returned_even_when_absent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Resolution is pure; existence is the caller's question."""
    monkeypatch.setenv(data_paths.PLT_DIR_ENV, str(tmp_path / "not-created-yet"))

    assert not data_paths.plt_dir().exists()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def test_fixture_path_joins_under_the_fixture_root() -> None:
    """Components are resolved relative to ``tests/fixtures``."""
    path = data_paths.fixture_path("plt", "ethene4_atom1_sphere.plt")

    assert path == data_paths.fixture_dir() / "plt" / "ethene4_atom1_sphere.plt"
    assert path.is_absolute()


def test_the_committed_sphere_fixture_is_present() -> None:
    """The fixture the suite depends on is tracked, so it must exist."""
    path = data_paths.require_fixture("plt", "ethene4_atom1_sphere.plt")

    assert path.is_file()
    assert path.read_bytes().startswith(b"#!TDV")


def test_require_fixture_names_the_regeneration_command(tmp_path: Path) -> None:
    """A missing fixture is a repo bug, and the message says how to fix it."""
    with pytest.raises(FileNotFoundError) as excinfo:
        data_paths.require_fixture("plt", "definitely_absent.plt")

    assert "make_plt_fixture.py" in str(excinfo.value)


# ---------------------------------------------------------------------------
# Research datasets
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_plt_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Point ``BONDALYZER_PLT_DIR`` at an empty temporary directory."""
    monkeypatch.setenv(data_paths.PLT_DIR_ENV, str(tmp_path))
    return tmp_path.resolve()


def test_require_plt_returns_the_path_when_present(fake_plt_dir: Path) -> None:
    """A dataset that exists resolves inside the configured directory."""
    (fake_plt_dir / "ethene4.plt").write_bytes(b"#!TDV112")

    resolved = data_paths.require_plt("ethene4.plt")

    assert resolved == fake_plt_dir / "ethene4.plt"


def test_require_plt_message_names_the_env_var_and_directory(
    fake_plt_dir: Path,
) -> None:
    """The old failure was a bare path; the new one says what to set."""
    with pytest.raises(FileNotFoundError) as excinfo:
        data_paths.require_plt("absent.plt")

    message = str(excinfo.value)
    assert data_paths.PLT_DIR_ENV in message
    assert str(fake_plt_dir) in message


# ---------------------------------------------------------------------------
# Derived-artifact output location
# ---------------------------------------------------------------------------


def test_derived_output_lands_beside_the_input_not_in_the_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rule under test: a conversion follows its dataset, not the shell.

    Launching from an unrelated directory is the normal case -- the datasets
    live outside the checkout -- and it used to drop the .vtm in the launch
    directory, scattering one set of generated files per working directory.
    """
    data_dir = tmp_path / "Data" / "PLT"
    data_dir.mkdir(parents=True)
    plt = data_dir / "Pd.plt"
    plt.write_bytes(b"#!TDV112")
    launch_dir = tmp_path / "somewhere" / "else"
    launch_dir.mkdir(parents=True)
    monkeypatch.chdir(launch_dir)

    out = data_paths.default_output_path(str(plt), "_1d_zones", ".vtm")

    assert Path(out) == data_dir / "Pd_1d_zones.vtm"
    assert list(launch_dir.iterdir()) == []


def test_output_path_replaces_the_extension_with_suffix_plus_ext(
    tmp_path: Path,
) -> None:
    """The input's own extension is dropped, exactly once."""
    plt = tmp_path / "ethene4.plt"

    out = data_paths.default_output_path(str(plt), "_zone0", ".vts")

    assert Path(out) == tmp_path / "ethene4_zone0.vts"


def test_a_leading_dot_on_the_extension_is_optional(tmp_path: Path) -> None:
    """Callers pass ``"vtm"`` as readily as ``".vtm"``; both work."""
    plt = tmp_path / "Pd.plt"

    assert data_paths.default_output_path(
        str(plt), "_gba_patches", "vtm"
    ) == data_paths.default_output_path(str(plt), "_gba_patches", ".vtm")


def test_a_bare_filename_resolves_against_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``Pd.plt`` opened from the data directory writes into it.

    This is the compatibility case: when the input is already relative to the
    launch directory, beside-the-input and the old behaviour coincide, so
    existing invocations are unaffected.
    """
    (tmp_path / "Pd.plt").write_bytes(b"#!TDV112")
    monkeypatch.chdir(tmp_path)

    out = data_paths.default_output_path("Pd.plt", "_1d_zones", ".vtm")

    assert Path(out) == tmp_path / "Pd_1d_zones.vtm"


def test_output_path_accepts_a_path_like(tmp_path: Path) -> None:
    """Callers holding a ``Path`` need no ``str()`` conversion."""
    plt = tmp_path / "arwen.plt"

    out = data_paths.default_output_path(plt, "_1d_zones", ".vtm")

    assert Path(out) == tmp_path / "arwen_1d_zones.vtm"


def test_output_path_does_not_create_the_directory(tmp_path: Path) -> None:
    """Building a default is pure; the writer owns directory creation."""
    missing = tmp_path / "absent" / "Pd.plt"

    out = data_paths.default_output_path(str(missing), "_1d_zones", ".vtm")

    assert Path(out) == tmp_path / "absent" / "Pd_1d_zones.vtm"
    assert not (tmp_path / "absent").exists()


# ---------------------------------------------------------------------------
# Companion .plt lookup
# ---------------------------------------------------------------------------


def test_companion_is_the_sibling_of_a_generated_file(
    fake_plt_dir: Path,
) -> None:
    """The conversion and its source sit together, so the lookup is local."""
    vtm = fake_plt_dir / "Pd_1d_zones.vtm"
    plt = fake_plt_dir / "Pd.plt"
    plt.write_bytes(b"#!TDV112")

    assert data_paths.companion_plt_for(str(vtm)) == str(plt)


def test_companion_strips_each_generated_suffix(fake_plt_dir: Path) -> None:
    """Every derived naming scheme round-trips back to the dataset."""
    plt = fake_plt_dir / "Pd.plt"
    plt.write_bytes(b"#!TDV112")

    for name in ("Pd_1d_zones.vtm", "Pd_gba_patches.vtm", "Pd_zone0.vts"):
        assert data_paths.companion_plt_for(str(fake_plt_dir / name)) == str(plt)


def test_companion_falls_back_to_the_configured_plt_dir(
    fake_plt_dir: Path, tmp_path: Path
) -> None:
    """A .vtm moved into the checkout still finds its dataset in ../Data/PLT."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    plt = fake_plt_dir / "Pd.plt"
    plt.write_bytes(b"#!TDV112")

    found = data_paths.companion_plt_for(str(checkout / "Pd_1d_zones.vtm"))

    assert found == str(plt)


def test_companion_never_guesses_a_dataset_name(
    fake_plt_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No companion means None.

    The old lookup ended with hardcoded fallbacks to ethene4.plt / ethene2.plt
    / ethene.plt in the working directory, so a viewer asked to refresh
    Pd_1d_zones.vtm could silently convert a *different* dataset and write the
    result beside that one.
    """
    (tmp_path / "ethene4.plt").write_bytes(b"#!TDV112")
    monkeypatch.chdir(tmp_path)

    assert data_paths.companion_plt_for(str(tmp_path / "Pd_1d_zones.vtm")) is None


def test_companion_returns_none_for_a_bare_suffix(tmp_path: Path) -> None:
    """A file named only by its suffix has no stem to search for."""
    assert data_paths.companion_plt_for(str(tmp_path / "_1d_zones.vtm")) is None
