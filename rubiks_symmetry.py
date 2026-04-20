from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from rubiks_cube import (
    Coord,
    EDGE_PATCH_COORDS,
    EDGE_PATCH_INDEX,
    FACE_ORDER,
    IGNORED_PATCH_VALUE,
    MOVE_NAMES,
    MOVE_PERMUTATIONS,
    PATCH_COORDS,
    rotate_coord,
    solved_face_index,
)

State = tuple[int, ...]
StateTransform = Callable[[State], State]
CoordTransform = Callable[[Coord], Coord]


def _identity(coord: Coord) -> Coord:
    return coord


def _mirror_x(coord: Coord) -> Coord:
    x, y, z = coord
    return -x, y, z


def _rotation_signature(transform: CoordTransform) -> tuple[Coord, Coord, Coord]:
    return transform((1, 0, 0)), transform((0, 1, 0)), transform((0, 0, 1))


def _build_transform_closure(
    generators: tuple[tuple[str, CoordTransform], ...],
) -> dict[str, CoordTransform]:
    discovered: dict[tuple[Coord, Coord, Coord], tuple[str, CoordTransform]] = {
        _rotation_signature(_identity): ("identity", _identity)
    }
    queue: list[tuple[str, CoordTransform]] = [("identity", _identity)]
    queue_index = 0

    while queue_index < len(queue):
        sequence, transform = queue[queue_index]
        queue_index += 1
        for axis_name, generator in generators:
            next_sequence = axis_name if sequence == "identity" else f"{sequence}_{axis_name}"

            def next_transform(
                coord: Coord,
                transform: CoordTransform = transform,
                generator: CoordTransform = generator,
            ) -> Coord:
                return generator(transform(coord))

            signature = _rotation_signature(next_transform)# try to apply this cumulative transform to the three identity on three axes and see if it's new
            if signature in discovered:
                continue
            discovered[signature] = (next_sequence, next_transform) # add the new transform to the queue for further exploration
            queue.append((next_sequence, next_transform))

    return {
        name: transform
        for _, (name, transform) in sorted(
            discovered.items(),
            key=lambda item: item[0],
        )
    }

def _build_cube_symmetry_transforms() -> dict[str, CoordTransform]:
    return _build_transform_closure(
        (
            ("rot_x_90", lambda coord: rotate_coord(coord, "x", 1)),
            ("rot_y_90", lambda coord: rotate_coord(coord, "y", 1)),
            ("rot_z_90", lambda coord: rotate_coord(coord, "z", 1)),
            ("mirror_x", _mirror_x),
        )
    )


def _build_d_face_symmetry_transforms() -> dict[str, CoordTransform]:
    return _build_transform_closure(
        (
            ("rot_z_90", lambda coord: rotate_coord(coord, "z", 1)),
            ("mirror_x", _mirror_x),
        )
    )


SYMMETRY_TRANSFORMS: dict[str, CoordTransform] = _build_cube_symmetry_transforms() # all the possible transforms of the cube, not the final state transforms, just the coordinate transforms.
D_FACE_SYMMETRY_TRANSFORMS: dict[str, CoordTransform] = _build_d_face_symmetry_transforms()
PATCH_COORD_INDEX = {coord: index for index, coord in enumerate(PATCH_COORDS)}
FACE_CENTER_COORDS: tuple[Coord, ...] = (
    (0, 0, 2),
    (0, 0, -2),
    (-2, 0, 0),
    (2, 0, 0),
    (0, 2, 0),
    (0, -2, 0),
)
EDGE_PATCH_POSITION_MAPS: dict[str, tuple[int, ...]] = {
    symmetry_name: tuple(
        EDGE_PATCH_INDEX[transform(coord)] for coord in EDGE_PATCH_COORDS
    )
    for symmetry_name, transform in SYMMETRY_TRANSFORMS.items()
}
COLOR_MAPS: dict[str, tuple[int, ...]] = {
    symmetry_name: tuple(
        solved_face_index(transform(center_coord))
        for center_coord in FACE_CENTER_COORDS
    )
    for symmetry_name, transform in SYMMETRY_TRANSFORMS.items()
}


def _build_move_symmetry_maps(
    transforms: dict[str, CoordTransform],
    action_names: tuple[str, ...] = MOVE_NAMES,
) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    normalized_move_permutations = {
        move: frozenset(MOVE_PERMUTATIONS[move]) for move in action_names
    }
    move_maps: dict[str, dict[str, str]] = {}

    for symmetry_name, transform in transforms.items():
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

MOVE_SYMMETRY_MAPS, MOVE_SYMMETRY_INVERSE_MAPS = _build_move_symmetry_maps(
    SYMMETRY_TRANSFORMS
)
D_FACE_MOVE_SYMMETRY_MAPS, D_FACE_MOVE_SYMMETRY_INVERSE_MAPS = _build_move_symmetry_maps(
    D_FACE_SYMMETRY_TRANSFORMS
)


def _build_full_state_transforms() -> dict[str, StateTransform]:
    state_transforms: dict[str, StateTransform] = {}

    for symmetry_name, transform in SYMMETRY_TRANSFORMS.items():
        source_to_target = tuple(
            PATCH_COORD_INDEX[transform(coord)] for coord in PATCH_COORDS
        )
        color_map = COLOR_MAPS[symmetry_name]
        if len(color_map) != len(FACE_ORDER):
            raise ValueError("Face color permutation does not match FACE_ORDER.")

        def transform_state(
            state: State,
            source_to_target: tuple[int, ...] = source_to_target,
            color_map: tuple[int, ...] = color_map,
        ) -> State:
            transformed = [0] * len(state)
            for source_index, target_index in enumerate(source_to_target):
                transformed[target_index] = color_map[state[source_index]]
            return tuple(transformed)

        state_transforms[symmetry_name] = transform_state

    return state_transforms


def _build_masked_full_state_transforms(
    transforms: dict[str, CoordTransform],
    ignored_patch_value: int = IGNORED_PATCH_VALUE,
) -> dict[str, StateTransform]:
    state_transforms: dict[str, StateTransform] = {}

    for symmetry_name, transform in transforms.items():
        source_to_target = tuple(
            PATCH_COORD_INDEX[transform(coord)] for coord in PATCH_COORDS
        )
        color_map = COLOR_MAPS[symmetry_name]

        def transform_state(
            state: State,
            source_to_target: tuple[int, ...] = source_to_target,
            color_map: tuple[int, ...] = color_map,
            ignored_patch_value: int = ignored_patch_value,
        ) -> State:
            transformed = [ignored_patch_value] * len(state)
            for source_index, target_index in enumerate(source_to_target):
                value = state[source_index]
                transformed[target_index] = (
                    value if value == ignored_patch_value else color_map[value]
                )
            return tuple(transformed)

        state_transforms[symmetry_name] = transform_state

    return state_transforms


def _build_subset_state_transforms(
    state_coords: tuple[Coord, ...],
    transforms: dict[str, CoordTransform],
) -> dict[str, StateTransform]:
    state_coord_index = {coord: index for index, coord in enumerate(state_coords)}
    state_transforms: dict[str, StateTransform] = {}

    for symmetry_name, transform in transforms.items():
        source_to_target = tuple(
            state_coord_index[transform(coord)] for coord in state_coords
        )
        color_map = COLOR_MAPS[symmetry_name]

        def transform_state(
            state: State,
            source_to_target: tuple[int, ...] = source_to_target,
            color_map: tuple[int, ...] = color_map,
        ) -> State:
            transformed = [0] * len(state)
            for source_index, target_index in enumerate(source_to_target):
                transformed[target_index] = color_map[state[source_index]]
            return tuple(transformed)

        state_transforms[symmetry_name] = transform_state

    return state_transforms


def _build_align_plus_reduced_state_transforms() -> dict[str, StateTransform]:
    state_transforms: dict[str, StateTransform] = {}

    for symmetry_name in SYMMETRY_TRANSFORMS:
        edge_position_map = EDGE_PATCH_POSITION_MAPS[symmetry_name]
        color_map = COLOR_MAPS[symmetry_name]

        def transform_state(
            state: State,
            edge_position_map: tuple[int, ...] = edge_position_map,
            color_map: tuple[int, ...] = color_map,
        ) -> State:
            if len(state) != 9:
                raise ValueError(
                    "align_plus_first_layer_symmetry state must have length 9."
                )

            transformed_pairs = [
                (
                    edge_position_map[state[index]],
                    color_map[state[index + 1]],
                )
                for index in range(1, len(state), 2)
            ]
            transformed_pairs.sort()
            flattened_pairs = tuple(
                value
                for edge_index, partner_color in transformed_pairs
                for value in (edge_index, partner_color)
            )
            return (color_map[state[0]], *flattened_pairs)

        state_transforms[symmetry_name] = transform_state

    return state_transforms
def build_full_state_symmetry_reducer(
    action_names: tuple[str, ...] = MOVE_NAMES,
) -> SymmetryReducer:
    return SymmetryReducer(
        state_transforms=_build_full_state_transforms(),
        move_maps=MOVE_SYMMETRY_MAPS,
        inverse_move_maps=MOVE_SYMMETRY_INVERSE_MAPS,
        action_names=action_names,
    )


FULL_STATE_SYMMETRY_REDUCER = build_full_state_symmetry_reducer()
ALIGN_PLUS_REDUCED_SYMMETRY_REDUCER = SymmetryReducer(
    state_transforms=_build_align_plus_reduced_state_transforms(),
    move_maps=MOVE_SYMMETRY_MAPS,
    inverse_move_maps=MOVE_SYMMETRY_INVERSE_MAPS,
    action_names=MOVE_NAMES,
)
BOTTOM_LAYER_D_FACE_SYMMETRY_REDUCER = SymmetryReducer(
    state_transforms=_build_masked_full_state_transforms(D_FACE_SYMMETRY_TRANSFORMS),
    move_maps=D_FACE_MOVE_SYMMETRY_MAPS,
    inverse_move_maps=D_FACE_MOVE_SYMMETRY_INVERSE_MAPS,
    action_names=MOVE_NAMES,
)
_REGISTERED_REDUCERS: dict[tuple[str, str], SymmetryReducer] = {
    (
        "d_cubies_masked",
        "bottom_layer",
    ): BOTTOM_LAYER_D_FACE_SYMMETRY_REDUCER,
    (
        "bottom_layer",
        "bottom_layer",
    ): BOTTOM_LAYER_D_FACE_SYMMETRY_REDUCER,
    (
        "d_edge_cubies_symmetry",
        "align_plus_first_layer",
    ): ALIGN_PLUS_REDUCED_SYMMETRY_REDUCER,
    (
        "align_plus_first_layer_symmetry",
        "align_plus_first_layer",
    ): ALIGN_PLUS_REDUCED_SYMMETRY_REDUCER,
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
    if state_mode == "full":
        return FULL_STATE_SYMMETRY_REDUCER
    return _REGISTERED_REDUCERS.get((state_mode, target_name))
