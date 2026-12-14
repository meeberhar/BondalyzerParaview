"""Headless tests for :mod:`gba_topology2.src.molecule_inset`.

No render window is needed: a ``vtkRenderer`` and its cameras exist without
an OpenGL context, so the viewport, actor census, colour choices, and the
orientation sync are all testable directly.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from vtkmodules.vtkRenderingCore import vtkCamera

from gba_topology2.src.data_paths import require_fixture
from gba_topology2.src.molecule_inset import (
    ANALYZED_WHITE,
    CURRENT_YELLOW,
    DIM_GRAY,
    INSET_VIEWPORT,
    ball_radius_for,
    build_inset_renderer,
    hex_to_rgb,
    sync_inset_orientation,
)
from gba_topology2.src.molecule_model import (
    Molecule,
    MoleculeAtom,
    MoleculeBond,
    read_molecule,
)

ATOMS_ONLY_PLT = str(require_fixture("plt", "arwen_atoms_only.plt"))


def _actors(renderer: Any) -> list[Any]:
    """Actors of a renderer as a list (vtkActorCollection is not iterable)."""

    actors = renderer.GetActors()
    return [actors.GetItemAsObject(i) for i in range(actors.GetNumberOfItems())]


def _balls(renderer: Any) -> list[Any]:
    return [a for a in _actors(renderer) if a.GetObjectName() != "inset_stick"]


def _sticks(renderer: Any) -> list[Any]:
    return [a for a in _actors(renderer) if a.GetObjectName() == "inset_stick"]


def _atom(number: int, symbol: str, pos: tuple[float, float, float]) -> MoleculeAtom:
    return MoleculeAtom(
        atom_number=number,
        symbol=symbol,
        element_number=6,
        position=np.asarray(pos, dtype=np.float64),
        color_hex="#909090",
        analyzed=number in (1, 2),
    )


def _two_atom_molecule() -> Molecule:
    return Molecule(
        atoms=(_atom(1, "C", (0.0, 0.0, 0.0)), _atom(2, "H", (1.5, 0.0, 0.0))),
        bonds=(MoleculeBond(1, 2, True),),
    )


class TestHexToRgb:
    def test_known_colour(self) -> None:
        r, g, b = hex_to_rgb("#909090")
        assert r == pytest.approx(0x90 / 255.0)
        assert g == pytest.approx(r)
        assert b == pytest.approx(r)

    def test_white_without_hash(self) -> None:
        assert hex_to_rgb("ffffff") == (1.0, 1.0, 1.0)

    def test_garbage_is_white(self) -> None:
        assert hex_to_rgb("nope") == (1.0, 1.0, 1.0)
        assert hex_to_rgb("#12345") == (1.0, 1.0, 1.0)
        assert hex_to_rgb("#gggggg") == (1.0, 1.0, 1.0)


class TestBuildInsetRenderer:
    def test_viewport_is_the_upper_left_corner(self) -> None:
        renderer = build_inset_renderer(_two_atom_molecule(), 1)
        assert renderer.GetViewport() == INSET_VIEWPORT
        assert INSET_VIEWPORT[0] <= 0.5 and INSET_VIEWPORT[2] <= 0.5
        assert INSET_VIEWPORT[1] >= 0.5

    def test_ball_radius_uses_covalent_radii(self) -> None:
        # trame_viewer.py convention: r_cov * BALL_AND_STICK_SCALE (1.05).
        assert ball_radius_for("C") == pytest.approx(0.76 * 1.05)
        assert ball_radius_for("H") == pytest.approx(0.31 * 1.05)
        assert ball_radius_for("Uup") == pytest.approx(0.75 * 1.05)  # default

    def test_two_atoms_one_bond_makes_two_balls_one_stick(self) -> None:
        renderer = build_inset_renderer(_two_atom_molecule(), 1)
        assert len(_balls(renderer)) == 2
        assert len(_sticks(renderer)) == 1

    def test_current_atom_is_yellow(self) -> None:
        renderer = build_inset_renderer(_two_atom_molecule(), 1)
        colors = [
            actor.GetProperty().GetColor()
            for actor in _balls(renderer)
            if actor.GetPosition() == (0.0, 0.0, 0.0)
        ]
        assert len(colors) == 1
        assert colors[0] == pytest.approx(CURRENT_YELLOW)

    def test_analyzed_atoms_are_white(self) -> None:
        # Atom 2 is analyzed (see _atom) but not current: white.
        renderer = build_inset_renderer(_two_atom_molecule(), 1)
        whites = [
            actor
            for actor in _balls(renderer)
            if actor.GetPosition() == (1.5, 0.0, 0.0)
        ]
        assert len(whites) == 1
        assert whites[0].GetProperty().GetColor() == pytest.approx(ANALYZED_WHITE)

    def test_non_analyzed_atoms_are_dim_gray(self) -> None:
        mol = Molecule(
            atoms=(
                _atom(1, "C", (0.0, 0.0, 0.0)),
                _atom(3, "H", (3.0, 0.0, 0.0)),  # number 3: not analyzed
            ),
            bonds=(),
        )
        renderer = build_inset_renderer(mol, 1)
        grays = [
            actor
            for actor in _balls(renderer)
            if actor.GetPosition() == (3.0, 0.0, 0.0)
        ]
        assert len(grays) == 1
        assert grays[0].GetProperty().GetColor() == pytest.approx(DIM_GRAY)

    def test_vdw_bonds_are_drawn(self) -> None:
        # The inset shows ALL inferred bonds, covalent and (vdW) alike,
        # matching trame_viewer.py's inferred-bond representation.
        mol = Molecule(
            atoms=(_atom(1, "C", (0.0, 0.0, 0.0)), _atom(2, "H", (1.5, 0.0, 0.0))),
            bonds=(MoleculeBond(1, 2, False),),  # vdW only
        )
        renderer = build_inset_renderer(mol, 1)
        assert len(_sticks(renderer)) == 1

    def test_analyzed_mode_shows_only_analyzed_atoms(self) -> None:
        mol = Molecule(
            atoms=(
                _atom(1, "C", (0.0, 0.0, 0.0)),
                _atom(2, "C", (1.5, 0.0, 0.0)),
                _atom(3, "H", (3.0, 0.0, 0.0)),  # not analyzed
            ),
            bonds=(MoleculeBond(1, 2, True), MoleculeBond(2, 3, True)),
        )
        renderer = build_inset_renderer(mol, 1, mode="analyzed")
        # Atoms 1, 2 (analyzed) + the bond between them; atom 3 and bond 2-3
        # are outside the analysed set.
        assert len(_balls(renderer)) == 2
        assert len(_sticks(renderer)) == 1

    def test_current_atom_always_visible_in_analyzed_mode(self) -> None:
        mol = _two_atom_molecule()  # atoms 1,2 analyzed; add a third, not
        mol = Molecule(
            atoms=mol.atoms + (_atom(3, "H", (3.0, 0.0, 0.0)),),
            bonds=mol.bonds,
        )
        renderer = build_inset_renderer(mol, 3, mode="analyzed")
        # 3 is not analyzed, but it is the current atom: it must be drawn.
        positions = [a.GetPosition() for a in _balls(renderer)]
        assert (3.0, 0.0, 0.0) in positions

    def test_camera_pivots_on_the_current_atom(self) -> None:
        renderer = build_inset_renderer(_two_atom_molecule(), 2)
        assert renderer.GetActiveCamera().GetFocalPoint() == pytest.approx(
            (1.5, 0.0, 0.0)
        )
        renderer = build_inset_renderer(_two_atom_molecule(), 1)
        assert renderer.GetActiveCamera().GetFocalPoint() == pytest.approx(
            (0.0, 0.0, 0.0)
        )

    def test_camera_falls_back_to_centroid_without_current_atom(self) -> None:
        renderer = build_inset_renderer(_two_atom_molecule(), None)
        focal = np.asarray(renderer.GetActiveCamera().GetFocalPoint())
        assert focal == pytest.approx(np.array([0.75, 0.0, 0.0]))

    def test_empty_molecule_yields_empty_renderer(self) -> None:
        renderer = build_inset_renderer(Molecule(), None)
        assert renderer.GetActors().GetNumberOfItems() == 0

    def test_unknown_current_atom_leaves_analyzed_atoms_white(self) -> None:
        renderer = build_inset_renderer(_two_atom_molecule(), 99)
        for actor in _balls(renderer):
            assert actor.GetProperty().GetColor() == pytest.approx(ANALYZED_WHITE)

    def test_fixture_molecule_actors(self) -> None:
        mol = read_molecule(ATOMS_ONLY_PLT)
        renderer = build_inset_renderer(mol, 10, "full")
        # 33 balls, no bonds in the atoms-only fixture.
        assert len(_balls(renderer)) == 33
        assert len(_sticks(renderer)) == 0


class TestSyncInsetOrientation:
    def test_direction_of_projection_is_copied(self) -> None:
        main = vtkCamera()
        main.SetFocalPoint(0.0, 0.0, 0.0)
        main.SetPosition(0.0, 0.0, 10.0)
        main.SetViewUp(0.0, 1.0, 0.0)
        inset = vtkCamera()
        inset.SetFocalPoint(5.0, 5.0, 5.0)
        inset.SetPosition(5.0, 5.0, 20.0)
        sync_inset_orientation(main, inset)
        pos = np.asarray(inset.GetPosition())
        focal = np.asarray(inset.GetFocalPoint())
        direction = (pos - focal) / np.linalg.norm(pos - focal)
        assert direction == pytest.approx(np.array([0.0, 0.0, 1.0]))
        assert inset.GetViewUp() == pytest.approx((0.0, 1.0, 0.0))

    def test_focal_point_and_distance_are_kept(self) -> None:
        main = vtkCamera()
        main.SetFocalPoint(0.0, 0.0, 0.0)
        main.SetPosition(10.0, 0.0, 0.0)
        main.SetViewUp(0.0, 0.0, 1.0)
        inset = vtkCamera()
        inset.SetFocalPoint(1.0, 2.0, 3.0)
        inset.SetPosition(1.0, 2.0, 8.0)  # distance 5 along +Z
        sync_inset_orientation(main, inset)
        focal = np.asarray(inset.GetFocalPoint())
        pos = np.asarray(inset.GetPosition())
        assert focal == pytest.approx(np.array([1.0, 2.0, 3.0]))
        assert float(np.linalg.norm(pos - focal)) == pytest.approx(5.0)

    def test_degenerate_main_camera_is_ignored(self) -> None:
        main = vtkCamera()
        main.SetFocalPoint(0.0, 0.0, 0.0)
        main.SetPosition(0.0, 0.0, 0.0)  # zero direction
        inset = vtkCamera()
        inset.SetFocalPoint(0.0, 0.0, 0.0)
        inset.SetPosition(0.0, 0.0, 7.0)
        sync_inset_orientation(main, inset)
        assert inset.GetPosition() == pytest.approx((0.0, 0.0, 7.0))
