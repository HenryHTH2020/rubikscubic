from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from rubiks_cube import (
    ALIGN_PLUS_FIRST_LAYER_TARGETS,
    Coord,
    EDGE_PATCH_COORDS,
    EDGE_PATCH_INDEX,
    MOVE_NAMES,
    MOVE_PERMUTATIONS,
    rotate_coord,
)

State = tuple[int, ...]
StateTransform = Callable[[State], State]
CoordTransform = Callable[[Coord], Coord]


def _identity(coord: Coord) -> Coord:
    return coord


def _mirror_x(coord: Coord) -> Coord:
    x, y, z = coord
    return -x, y, z


SYMMETRY_TRANSFORMS: dict[str, CoordTransform] = {
    "identity": _identity,
    "rot_z_90": lambda coord: rotate_coord(coord, "z", 1),
    "rot_z_180": lambda coord: rotate_coord(coord, "z", 2),
    "rot_z_270": lambda coord: rotate_coord(coord, "z", 3),
    "mirror_x": _mirror_x,
    "mirror_x_rot_z_90": lambda coord: rotate_coord(_mirror_x(coord), "z", 1),
    "mirror_x_rot_z_180": lambda coord: rotate_coord(_mirror_x(coord), "z", 2),
    "mirror_x_rot_z_270": lambda coord: rotate_coord(_mirror_x(coord), "z", 3),
}


def _build_edge_state_symmetry_maps() -> dict[str, tuple[int, ...]]:
    return {
        symmetry_name: tuple(
            EDGE_PATCH_INDEX[transform(coord)] for coord in EDGE_PATCH_COORDS
        )
        for symmetry_name, transform in SYMMETRY_TRANSFORMS.items()
    }


def _build_move_symmetry_maps(
    action_names: tuple[str, ...] = MOVE_NAMES,
) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    normalized_move_permutations = {
        move: frozenset(MOVE_PERMUTATIONS[move]) for move in action_names
    }
    move_maps: dict[str, dict[str, str]] = {}

    for symmetry_name, transform in SYMMETRY_TRANSFORMS.items():
        transformed_moves: dict[str, str] = {}
        for move in action_names:
            transformed_permutation = frozenset(
                (transform(old_coord), transform(new_coord))
                for old_coord, new_coord in MOVE_PERMUTATIONS[move]
            )
            for candidate_move, candidate_permutation in normalized_move_permutations.items():
                if transformed_permutation == candidate_permutation:
                    transformed_moves[move] = candidate_move
                    break
            else:
                raise ValueError(
                    f"Could not map move {move!r} under symmetry {symmetry_name!r}."
                )
        move_maps[symmetry_name] = transformed_moves

    inverse_move_maps = {
        symmetry_name: {mapped_move: move for move, mapped_move in move_map.items()}
        for symmetry_name, move_map in move_maps.items()
    }
    return move_maps, inverse_move_maps


@dataclass(frozen=True)
class SymmetryReducer:
    state_transforms: dict[str, StateTransform]
    move_maps: dict[str, dict[str, str]]
    inverse_move_maps: dict[str, dict[str, str]]
    action_names: tuple[str, ...]
    action_name_to_index: dict[str, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "action_name_to_index",
            {move: index for index, move in enumerate(self.action_names)},
        )

    def transform_state(self, state: State, symmetry_name: str) -> State:
        return self.state_transforms[symmetry_name](state)

    def canonicalize_state(self, state: State) -> tuple[State, str]:
        candidates = [
            (self.transform_state(state, symmetry_name), symmetry_name)
            for symmetry_name in self.state_transforms
        ]
        return min(candidates, key=lambda item: item[0])

    def actual_action_to_canonical(self, action_index: int, symmetry_name: str) -> int:
        actual_move = self.action_names[action_index]
        canonical_move = self.move_maps[symmetry_name][actual_move]
        return self.action_name_to_index[canonical_move]

    def canonical_action_to_actual(self, action_index: int, symmetry_name: str) -> int:
        canonical_move = self.action_names[action_index]
        actual_move = self.inverse_move_maps[symmetry_name][canonical_move]
        return self.action_name_to_index[actual_move]


EDGE_STATE_SYMMETRY_INDEX_MAPS = _build_edge_state_symmetry_maps()
MOVE_SYMMETRY_MAPS, MOVE_SYMMETRY_INVERSE_MAPS = _build_move_symmetry_maps()


def build_sorted_edge_index_reducer(
    action_names: tuple[str, ...] = MOVE_NAMES,
) -> SymmetryReducer:
    state_transforms = {
        symmetry_name: (
            lambda state, index_map=index_map: tuple(sorted(index_map[index] for index in state))
        )
        for symmetry_name, index_map in EDGE_STATE_SYMMETRY_INDEX_MAPS.items()
    }
    return SymmetryReducer(
        state_transforms=state_transforms,
        move_maps=MOVE_SYMMETRY_MAPS,
        inverse_move_maps=MOVE_SYMMETRY_INVERSE_MAPS,
        action_names=action_names,
    )


def _build_align_face_symmetry_maps() -> dict[str, dict[str, str]]:
    side_coord_to_face = {
        side_coord: face for face, (_, side_coord) in ALIGN_PLUS_FIRST_LAYER_TARGETS.items()
    }
    face_maps: dict[str, dict[str, str]] = {}
    for symmetry_name, transform in SYMMETRY_TRANSFORMS.items():
        face_maps[symmetry_name] = {
            face: side_coord_to_face[transform(side_coord)]
            for face, (_, side_coord) in ALIGN_PLUS_FIRST_LAYER_TARGETS.items()
        }
    return face_maps


ALIGN_FACE_SYMMETRY_MAPS = _build_align_face_symmetry_maps()
ALIGN_PLUS_FIRST_LAYER_FACE_ORDER = ("F", "L", "R", "B")


def build_align_plus_reducer(
    action_names: tuple[str, ...] = MOVE_NAMES,
) -> SymmetryReducer:
    state_transforms: dict[str, StateTransform] = {}

    for symmetry_name, transform in SYMMETRY_TRANSFORMS.items():
        face_map = ALIGN_FACE_SYMMETRY_MAPS[symmetry_name]

        def transform_state(
            state: State,
            transform: CoordTransform = transform,
            face_map: dict[str, str] = face_map,
        ) -> State:
            transformed_positions: dict[str, int] = {}
            for face, edge_index in zip(ALIGN_PLUS_FIRST_LAYER_FACE_ORDER, state):
                transformed_face = face_map[face]
                transformed_coord = transform(EDGE_PATCH_COORDS[edge_index])
                transformed_positions[transformed_face] = EDGE_PATCH_INDEX[transformed_coord]
            return tuple(transformed_positions[face] for face in ALIGN_PLUS_FIRST_LAYER_FACE_ORDER)

        state_transforms[symmetry_name] = transform_state

    return SymmetryReducer(
        state_transforms=state_transforms,
        move_maps=MOVE_SYMMETRY_MAPS,
        inverse_move_maps=MOVE_SYMMETRY_INVERSE_MAPS,
        action_names=action_names,
    )


_REGISTERED_REDUCERS: dict[tuple[str, str], SymmetryReducer] = {
    ("plus_shape_first_layer_d_edge_position", "plus_shape_first_layer"): (
        build_sorted_edge_index_reducer()
    ),
    ("align_plus_first_layer", "align_plus_first_layer"): build_align_plus_reducer(),
}


def register_symmetry_reducer(
    state_mode: str,
    target_name: str,
    reducer: SymmetryReducer,
) -> None:
    _REGISTERED_REDUCERS[(state_mode, target_name)] = reducer


def get_registered_symmetry_reducer(
    state_mode: str,
    target_name: str,
) -> SymmetryReducer | None:
    return _REGISTERED_REDUCERS.get((state_mode, target_name))
