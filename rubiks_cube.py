from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np

Coord = tuple[int, int, int]

FACE_ORDER = ("U", "D", "L", "R", "F", "B")
FACE_TO_INDEX = {face: index for index, face in enumerate(FACE_ORDER)}
INDEX_TO_FACE = {index: face for face, index in FACE_TO_INDEX.items()}
IGNORED_PATCH_VALUE = -1


def is_patch_coordinate(coord: Coord) -> bool:
    if len(coord) != 3:
        return False
    if any(abs(value) > 2 for value in coord):
        return False
    outer_axes = sum(abs(value) == 2 for value in coord)
    return outer_axes == 1


def is_edge_patch_coordinate(coord: Coord) -> bool:
    if not is_patch_coordinate(coord):
        return False
    return sorted(abs(value) for value in coord) == [0, 1, 2]


def edge_partner_coord(coord: Coord) -> Coord:
    if not is_edge_patch_coordinate(coord):
        raise ValueError(f"{coord} is not an edge patch coordinate.")
    values = list(coord)
    abs_values = [abs(value) for value in values]
    face_axis = abs_values.index(2)
    adjacent_axis = abs_values.index(1)
    partner = values[:]
    partner[face_axis] = int(np.sign(values[face_axis])) * 1
    partner[adjacent_axis] = int(np.sign(values[adjacent_axis])) * 2
    return tuple(partner)  # type: ignore[return-value]


PATCH_COORDS: tuple[Coord, ...] = tuple(
    (x, y, z)
    for x in range(-2, 3)
    for y in range(-2, 3)
    for z in range(-2, 3)
    if is_patch_coordinate((x, y, z))
)
EDGE_PATCH_COORDS: tuple[Coord, ...] = tuple(
    coord for coord in PATCH_COORDS if is_edge_patch_coordinate(coord)
)
EDGE_PATCH_INDEX = {coord: index for index, coord in enumerate(EDGE_PATCH_COORDS)}


def solved_face_index(coord: Coord) -> int:
    x, y, z = coord
    if z == 2:
        return FACE_TO_INDEX["U"]
    if z == -2:
        return FACE_TO_INDEX["D"]
    if x == -2:
        return FACE_TO_INDEX["L"]
    if x == 2:
        return FACE_TO_INDEX["R"]
    if y == 2:
        return FACE_TO_INDEX["F"]
    if y == -2:
        return FACE_TO_INDEX["B"]
    raise ValueError(f"{coord} is not a patch coordinate.")


def coord_to_index(coord: Coord) -> tuple[int, int, int]:
    x, y, z = coord
    return x + 2, y + 2, z + 2


def index_to_coord(index: tuple[int, int, int]) -> Coord:
    x, y, z = index
    return x - 2, y - 2, z - 2


def cubie_center(coord: Coord) -> Coord:
    def clip(value: int) -> int:
        if value > 0:
            return 1
        if value < 0:
            return -1
        return 0

    return tuple(clip(value) for value in coord)  # type: ignore[return-value]


PATCH_COORDS_BY_CUBIE_CENTER: dict[Coord, tuple[Coord, ...]] = {
    center: tuple(coord for coord in PATCH_COORDS if cubie_center(coord) == center)
    for center in {cubie_center(coord) for coord in PATCH_COORDS}
}


def rotate_x(coord: Coord) -> Coord:
    x, y, z = coord
    return x, -z, y


def rotate_y(coord: Coord) -> Coord:
    x, y, z = coord
    return z, y, -x


def rotate_z(coord: Coord) -> Coord:
    x, y, z = coord
    return -y, x, z


ROTATORS: dict[str, Callable[[Coord], Coord]] = {
    "x": rotate_x,
    "y": rotate_y,
    "z": rotate_z,
}


def rotate_coord(coord: Coord, axis: str, quarter_turns: int) -> Coord:
    rotated = coord
    turns = quarter_turns % 4
    for _ in range(turns):
        rotated = ROTATORS[axis](rotated)
    return rotated


@dataclass(frozen=True)
class MoveSpec:
    name: str
    axis: str
    layer_sign: int
    quarter_turns: int

    def affects(self, coord: Coord) -> bool:
        axis_index = {"x": 0, "y": 1, "z": 2}[self.axis]
        return coord[axis_index] * self.layer_sign > 0


MOVE_SPECS: dict[str, MoveSpec] = {
    "R": MoveSpec("R", "x", 1, 1),
    "R'": MoveSpec("R'", "x", 1, -1),
    #"R2": MoveSpec("R2", "x", 1, 2),
    "L": MoveSpec("L", "x", -1, -1),
    "L'": MoveSpec("L'", "x", -1, 1),
    #"L2": MoveSpec("L2", "x", -1, 2),
    "F": MoveSpec("F", "y", 1, 1),
    "F'": MoveSpec("F'", "y", 1, -1),
    #"F2": MoveSpec("F2", "y", 1, 2),
    "B": MoveSpec("B", "y", -1, -1),
    "B'": MoveSpec("B'", "y", -1, 1),
    #"B2": MoveSpec("B2", "y", -1, 2),
    "U": MoveSpec("U", "z", 1, -1),
    "U'": MoveSpec("U'", "z", 1, 1),
    #"U2": MoveSpec("U2", "z", 1, 2),
    "D": MoveSpec("D", "z", -1, 1),
    "D'": MoveSpec("D'", "z", -1, -1),
    #"D2": MoveSpec("D2", "z", -1, 2),
}

MOVE_NAMES = tuple(MOVE_SPECS)
INVERSE_MOVES: dict[str, str] = {
    "R": "R'",
    "R'": "R",
    "L": "L'",
    "L'": "L",
    "F": "F'",
    "F'": "F",
    "B": "B'",
    "B'": "B",
    "U": "U'",
    "U'": "U",
    "D": "D'",
    "D'": "D",
}
MOVE_PERMUTATIONS: dict[str, tuple[tuple[Coord, Coord], ...]] = {
    name: tuple(
        (coord, rotate_coord(coord, spec.axis, spec.quarter_turns))
        for coord in PATCH_COORDS
        if spec.affects(coord)
    )
    for name, spec in MOVE_SPECS.items()
}
FACE_GRID_COORDS: dict[str, tuple[tuple[Coord, Coord, Coord], ...]] = {
    "U": (
        ((-1, -1, 2), (0, -1, 2), (1, -1, 2)),
        ((-1, 0, 2), (0, 0, 2), (1, 0, 2)),
        ((-1, 1, 2), (0, 1, 2), (1, 1, 2)),
    ),
    "D": (
        ((-1, 1, -2), (0, 1, -2), (1, 1, -2)),
        ((-1, 0, -2), (0, 0, -2), (1, 0, -2)),
        ((-1, -1, -2), (0, -1, -2), (1, -1, -2)),
    ),
    "L": (
        ((-2, -1, 1), (-2, 0, 1), (-2, 1, 1)),
        ((-2, -1, 0), (-2, 0, 0), (-2, 1, 0)),
        ((-2, -1, -1), (-2, 0, -1), (-2, 1, -1)),
    ),
    "R": (
        ((2, 1, 1), (2, 0, 1), (2, -1, 1)),
        ((2, 1, 0), (2, 0, 0), (2, -1, 0)),
        ((2, 1, -1), (2, 0, -1), (2, -1, -1)),
    ),
    "F": (
        ((-1, 2, 1), (0, 2, 1), (1, 2, 1)),
        ((-1, 2, 0), (0, 2, 0), (1, 2, 0)),
        ((-1, 2, -1), (0, 2, -1), (1, 2, -1)),
    ),
    "B": (
        ((1, -2, 1), (0, -2, 1), (-1, -2, 1)),
        ((1, -2, 0), (0, -2, 0), (-1, -2, 0)),
        ((1, -2, -1), (0, -2, -1), (-1, -2, -1)),
    ),
}
NET_FACE_GRID_COORDS: dict[str, tuple[tuple[Coord, Coord, Coord], ...]] = {
    "U": FACE_GRID_COORDS["U"],
    "L": FACE_GRID_COORDS["L"],
    "F": FACE_GRID_COORDS["F"],
    "R": FACE_GRID_COORDS["R"],
    "D": FACE_GRID_COORDS["D"],
    "B": (
        ((-1, -2, 1), (0, -2, 1), (1, -2, 1)),
        ((-1, -2, 0), (0, -2, 0), (1, -2, 0)),
        ((-1, -2, -1), (0, -2, -1), (1, -2, -1)),
    ),
}
BOTTOM_LAYER_SIDE_COORDS: dict[str, tuple[Coord, Coord, Coord]] = {
    "L": ((-2, -1, -1), (-2, 0, -1), (-2, 1, -1)),
    "R": ((2, 1, -1), (2, 0, -1), (2, -1, -1)),
    "F": ((-1, 2, -1), (0, 2, -1), (1, 2, -1)),
    "B": ((1, -2, -1), (0, -2, -1), (-1, -2, -1)),
}
PLUS_SHAPE_FIRST_LAYER_COORDS: tuple[Coord, ...] = (
    (0, 1, -2),
    (-1, 0, -2),
    (0, 0, -2),
    (1, 0, -2),
    (0, -1, -2),
)
PLUS_SHAPE_FIRST_LAYER_EDGE_COORDS: tuple[Coord, ...] = (
    (0, 1, -2),
    (-1, 0, -2),
    (1, 0, -2),
    (0, -1, -2),
)
ALIGN_PLUS_FIRST_LAYER_TARGETS: dict[str, tuple[Coord, Coord]] = {
    "F": ((0, 1, -2), (0, 2, -1)),
    "L": ((-1, 0, -2), (-2, 0, -1)),
    "R": ((1, 0, -2), (2, 0, -1)),
    "B": ((0, -1, -2), (0, -2, -1)),
}
FIRST_LAYER_CORNER_TARGETS: dict[str, tuple[tuple[str, Coord], ...]] = {
    "DFL": (
        ("D", (-1, 1, -2)),
        ("F", (-1, 2, -1)),
        ("L", (-2, 1, -1)),
    ),
    "DFR": (
        ("D", (1, 1, -2)),
        ("F", (1, 2, -1)),
        ("R", (2, 1, -1)),
    ),
    "DBL": (
        ("D", (-1, -1, -2)),
        ("B", (-1, -2, -1)),
        ("L", (-2, -1, -1)),
    ),
    "DBR": (
        ("D", (1, -1, -2)),
        ("B", (1, -2, -1)),
        ("R", (2, -1, -1)),
    ),
}
FIRST_LAYER_OPPOSITE_CORNER_PAIRS: tuple[tuple[str, str], ...] = (
    ("DFL", "DBR"),
    ("DFR", "DBL"),
)


def solved_stickers() -> np.ndarray:
    stickers = np.full((5, 5, 5), -1, dtype=np.int8)
    for coord in PATCH_COORDS:
        stickers[coord_to_index(coord)] = solved_face_index(coord)
    return stickers


def _normalize_rng(
    rng: np.random.Generator | int | None,
) -> np.random.Generator:
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng)


def random_move_sequence(
    length: int = 20,
    rng: np.random.Generator | int | None = None,
) -> list[str]:
    """
    Generate a scramble sequence from legal cube moves.

    The sequence avoids immediately undoing the previous move and avoids
    repeating the same face twice in a row, which makes the scramble less
    redundant while staying fully solvable.
    """

    if length < 0:
        raise ValueError("length must be non-negative.")

    generator = _normalize_rng(rng)
    moves: list[str] = []

    for _ in range(length):
        candidates = list(MOVE_NAMES)
        if moves:
            previous = moves[-1]
            previous_face = previous[0]
            candidates = [
                move
                for move in candidates
                if move != INVERSE_MOVES[previous] and move[0] != previous_face
            ]
        moves.append(str(generator.choice(candidates)))

    return moves


@dataclass
class Cube:
    """
    Sticker-space cube representation.

    Coordinates use x=left/right, y=back/front, z=down/up.
    A patch is any position with exactly one coordinate equal to +/-2.
    The other two coordinates are in {-1, 0, 1}.
    """

    stickers: np.ndarray = field(default_factory=solved_stickers)

    def __post_init__(self) -> None:
        if self.stickers.shape != (5, 5, 5):
            raise ValueError("stickers must have shape (5, 5, 5).")

    def copy(self) -> "Cube":
        return Cube(self.stickers.copy())

    def is_same_state(self, other: "Cube") -> bool:
        """
        Return True when both cubes have exactly the same sticker layout.

        This is a strict comparison and does not treat rotated or mirrored
        cubes as equal.
        """
        other_stickers = getattr(other, "stickers", None)
        if other_stickers is None:
            return False
        return bool(np.array_equal(self.stickers, other_stickers))

    def get(self, coord: Coord) -> int:
        if not is_patch_coordinate(coord):
            raise ValueError(f"{coord} is not a valid patch coordinate.")
        return int(self.stickers[coord_to_index(coord)])

    def set(self, coord: Coord, face_index: int) -> None:
        if not is_patch_coordinate(coord):
            raise ValueError(f"{coord} is not a valid patch coordinate.")
        if face_index not in INDEX_TO_FACE:
            raise ValueError(f"{face_index} is not a valid face index.")
        self.stickers[coord_to_index(coord)] = face_index

    def reset(self) -> "Cube":
        self.stickers[:] = solved_stickers()
        return self

    @classmethod
    def scrambled(
        cls,
        num_moves: int = 20,
        rng: np.random.Generator | int | None = None,
    ) -> tuple["Cube", list[str]]:
        cube = cls()
        moves = cube.scramble(num_moves=num_moves, rng=rng, reset_first=False)
        return cube, moves

    def apply(self, move: str) -> "Cube":
        if move not in MOVE_PERMUTATIONS:
            raise KeyError(f"Unknown move {move!r}. Valid moves: {MOVE_NAMES}")

        old_stickers = self.stickers.copy()
        for old_coord, new_coord in MOVE_PERMUTATIONS[move]:
            self.stickers[coord_to_index(new_coord)] = old_stickers[coord_to_index(old_coord)]
        return self

    def turned(self, move: str) -> "Cube":
        return self.copy().apply(move)

    def apply_many(self, moves: Iterable[str] | str) -> "Cube":
        if isinstance(moves, str):
            moves = moves.split()
        for move in moves:
            self.apply(move)
        return self

    def scramble(
        self,
        num_moves: int = 20,
        rng: np.random.Generator | int | None = None,
        reset_first: bool = True,
    ) -> list[str]:
        if reset_first:
            self.reset()
        moves = random_move_sequence(length=num_moves, rng=rng)
        self.apply_many(moves)
        return moves

    def to_one_hot(self) -> np.ndarray:
        tensor = np.zeros((5, 5, 5, len(FACE_ORDER)), dtype=np.int8)
        for coord in PATCH_COORDS:
            face_index = self.get(coord)
            tensor[coord_to_index(coord)][face_index] = 1
        return tensor

    @classmethod
    def from_one_hot(cls, tensor: np.ndarray) -> "Cube":
        if tensor.shape != (5, 5, 5, len(FACE_ORDER)):
            raise ValueError("tensor must have shape (5, 5, 5, 6).")

        stickers = np.full((5, 5, 5), -1, dtype=np.int8)
        for coord in PATCH_COORDS:
            cell = tensor[coord_to_index(coord)]
            if cell.sum() != 1:
                raise ValueError(f"{coord} must contain exactly one active color.")
            stickers[coord_to_index(coord)] = int(np.argmax(cell))
        return cls(stickers)

    def as_dict(self) -> dict[Coord, int]:
        return {coord: self.get(coord) for coord in PATCH_COORDS}

    def face_at(self, coord: Coord) -> str:
        return INDEX_TO_FACE[self.get(coord)]

    def face_grid(self, face: str) -> np.ndarray:
        if face not in FACE_GRID_COORDS:
            raise KeyError(f"Unknown face {face!r}. Valid faces: {FACE_ORDER}")
        return np.array(
            [[self.face_at(coord) for coord in row] for row in FACE_GRID_COORDS[face]],
            dtype="<U1",
        )

    def is_face_solved(self, face: str) -> bool:
        return bool(np.all(self.face_grid(face) == face))

    def number_of_correct_d_face_patches(self) -> int:
        return sum(
            self.face_at(coord) == "D"
            for row in FACE_GRID_COORDS["D"]
            for coord in row
        )

    def number_of_correct_plus_shape_first_layer_patches(self) -> int:
        return sum(self.face_at(coord) == "D" for coord in PLUS_SHAPE_FIRST_LAYER_COORDS)

    def is_plus_shape_first_layer_solved(self) -> bool:
        return self.number_of_correct_plus_shape_first_layer_patches() == len(
            PLUS_SHAPE_FIRST_LAYER_COORDS
        )

    def number_of_correct_align_plus_first_layer_patches(self) -> int:
        return sum(
            self.face_at(d_coord) == "D" and self.face_at(side_coord) == face
            for face, (d_coord, side_coord) in ALIGN_PLUS_FIRST_LAYER_TARGETS.items()
        )

    def is_align_plus_first_layer_solved(self) -> bool:
        return self.number_of_correct_align_plus_first_layer_patches() == len(
            ALIGN_PLUS_FIRST_LAYER_TARGETS
        )

    def number_of_correct_bottom_layer_patches(self) -> int:
        count = self.number_of_correct_d_face_patches()
        for face, coords in BOTTOM_LAYER_SIDE_COORDS.items():
            count += sum(self.face_at(coord) == face for coord in coords)
        return count

    def correct_first_layer_corner_names(self) -> tuple[str, ...]:
        return tuple(
            corner_name
            for corner_name, targets in FIRST_LAYER_CORNER_TARGETS.items()
            if all(self.face_at(coord) == face for face, coord in targets)
        )

    def number_of_correct_first_layer_corners(self) -> int:
        return len(self.correct_first_layer_corner_names())

    def has_correct_opposite_first_layer_corner_pair(self) -> bool:
        correct_corners = set(self.correct_first_layer_corner_names())
        return any(
            first in correct_corners and second in correct_corners
            for first, second in FIRST_LAYER_OPPOSITE_CORNER_PAIRS
        )

    def is_one_corner_first_layer_solved(self) -> bool:
        return (
            self.is_align_plus_first_layer_solved()
            and self.number_of_correct_first_layer_corners() >= 1
        )

    def is_opposite_corners_first_layer_solved(self) -> bool:
        return (
            self.is_align_plus_first_layer_solved()
            and self.has_correct_opposite_first_layer_corner_pair()
        )

    def is_three_corners_first_layer_solved(self) -> bool:
        return (
            self.is_align_plus_first_layer_solved()
            and self.number_of_correct_first_layer_corners() >= 3
        )

    def is_four_corners_first_layer_solved(self) -> bool:
        return (
            self.is_align_plus_first_layer_solved()
            and self.number_of_correct_first_layer_corners() >= 4
        )

    def is_bottom_layer_solved(self) -> bool:
        if not self.is_face_solved("D"):
            return False
        for face, coords in BOTTOM_LAYER_SIDE_COORDS.items():
            if any(self.face_at(coord) != face for coord in coords):
                return False
        return True

    def bottom_layer_state_key(self) -> tuple[int, ...]:
        target_color = FACE_TO_INDEX["D"]
        tracked_coords: set[Coord] = set()
        for cubie_coords in PATCH_COORDS_BY_CUBIE_CENTER.values():
            if any(self.get(coord) == target_color for coord in cubie_coords):
                tracked_coords.update(cubie_coords)

        return tuple(
            self.get(coord) if coord in tracked_coords else IGNORED_PATCH_VALUE
            for coord in PATCH_COORDS
        )

    def d_face_state_key(self) -> tuple[int, ...]:
        return tuple(
            self.get(coord)
            for row in FACE_GRID_COORDS["D"]
            for coord in row
        )

    def d_face_binary_state_key(self) -> tuple[int, ...]:
        return tuple(
            int(self.face_at(coord) == "D")
            for row in FACE_GRID_COORDS["D"]
            for coord in row
        )

    def plus_shape_first_layer_state_key(self) -> tuple[int, ...]:
        return tuple(self.get(coord) for coord in PLUS_SHAPE_FIRST_LAYER_COORDS)

    def plus_shape_first_layer_binary_state_key(self) -> tuple[int, ...]:
        return tuple(int(self.face_at(coord) == "D") for coord in PLUS_SHAPE_FIRST_LAYER_COORDS)

    def plus_shape_first_layer_d_edge_positions(self) -> tuple[Coord, ...]:
        return tuple(coord for coord in EDGE_PATCH_COORDS if self.face_at(coord) == "D")

    def plus_shape_first_layer_d_edge_position_state_key(self) -> tuple[int, ...]:
        return tuple(
            EDGE_PATCH_INDEX[coord] for coord in self.plus_shape_first_layer_d_edge_positions()
        )

    def align_plus_first_layer_state_key(self) -> tuple[int, ...]:
        positions_by_face: dict[str, int] = {}
        for coord in EDGE_PATCH_COORDS:
            if self.face_at(coord) != "D":
                continue
            partner = edge_partner_coord(coord)
            side_face = self.face_at(partner)
            if side_face in ALIGN_PLUS_FIRST_LAYER_TARGETS:
                positions_by_face[side_face] = EDGE_PATCH_INDEX[coord]

        expected_faces = ("F", "L", "R", "B")
        if set(positions_by_face) != set(expected_faces):
            raise ValueError("Could not determine all D-edge cubie positions for align_plus_first_layer.")
        return tuple(positions_by_face[face] for face in expected_faces)

    def align_plus_first_layer_symmetry_state_key(self) -> tuple[int, ...]:
        target_color = FACE_TO_INDEX["D"]
        edge_pairs: list[tuple[int, int]] = []

        for coord in EDGE_PATCH_COORDS:
            if self.get(coord) != target_color:
                continue
            partner_color = self.get(edge_partner_coord(coord))
            edge_pairs.append((EDGE_PATCH_INDEX[coord], partner_color))

        if len(edge_pairs) != 4:
            raise ValueError(
                "Could not determine all target edge cubies for "
                "align_plus_first_layer_symmetry."
            )

        edge_pairs.sort()
        flattened_pairs = tuple(
            value
            for edge_index, partner_color in edge_pairs
            for value in (edge_index, partner_color)
        )
        return (target_color, *flattened_pairs)

    def d_patch_binary_state_key(self) -> tuple[int, ...]:
        coords: list[Coord] = []
        for face in ("D", "U", "L", "F", "R", "B"):
            coords.extend(coord for row in FACE_GRID_COORDS[face] for coord in row)
        return tuple(int(self.face_at(coord) == "D") for coord in coords)

    def state_key(self) -> tuple[int, ...]:
        return tuple(self.get(coord) for coord in PATCH_COORDS)

    def render_faces(self) -> str:
        blocks = []
        for face in FACE_ORDER:
            rows = [" ".join(row) for row in self.face_grid(face)]
            blocks.append(f"{face}:\n" + "\n".join(rows))
        return "\n\n".join(blocks)

    def display_faces(self) -> None:
        print(self.render_faces())

    def render_net(self) -> str:
        def face_rows(face: str) -> list[str]:
            return [
                " ".join(self.face_at(coord) for coord in row)
                for row in NET_FACE_GRID_COORDS[face]
            ]

        blank = " " * 5
        u_rows = face_rows("U")
        l_rows = face_rows("L")
        f_rows = face_rows("F")
        r_rows = face_rows("R")
        d_rows = face_rows("D")
        b_rows = face_rows("B")

        lines = ["Cube Net:", f"{blank} U"]
        lines.extend(f"{blank} {row}" for row in u_rows)
        lines.append("L     F     R")
        lines.extend(
            f"{left}   {front}   {right}"
            for left, front, right in zip(l_rows, f_rows, r_rows)
        )
        lines.append(f"{blank} D")
        lines.extend(f"{blank} {row}" for row in d_rows)
        lines.append(f"{blank} B")
        lines.extend(f"{blank} {row}" for row in b_rows)
        return "\n".join(lines)

    def display_net(self) -> None:
        print(self.render_net())


def _build_move_function(move: str) -> Callable[[Cube], Cube]:
    def operation(cube: Cube, move_name: str = move) -> Cube:
        return cube.apply(move_name)

    safe_name = move.replace("'", "_prime").replace("2", "_double")
    operation.__name__ = f"move_{safe_name}"
    return operation


MOVE_FUNCTIONS: dict[str, Callable[[Cube], Cube]] = {
    move: _build_move_function(move) for move in MOVE_NAMES
}
