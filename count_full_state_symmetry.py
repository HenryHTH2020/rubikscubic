from __future__ import annotations

import argparse
from dataclasses import dataclass, field

from rubiks_cube import Cube, MOVE_NAMES, MOVE_PERMUTATIONS, PATCH_COORDS
from rubiks_symmetry import SymmetryReducer, build_full_state_symmetry_reducer

State = tuple[int, ...]
PATCH_COORD_INDEX = {coord: index for index, coord in enumerate(PATCH_COORDS)}
MOVE_SOURCE_INDEX_BY_TARGET: dict[str, tuple[int, ...]] = {}

for move_name, permutation in MOVE_PERMUTATIONS.items():
    source_index_by_target = list(range(len(PATCH_COORDS)))
    for old_coord, new_coord in permutation:
        source_index_by_target[PATCH_COORD_INDEX[new_coord]] = PATCH_COORD_INDEX[old_coord]
    MOVE_SOURCE_INDEX_BY_TARGET[move_name] = tuple(source_index_by_target)


def apply_move_to_state(state: State, move_name: str) -> State:
    source_index_by_target = MOVE_SOURCE_INDEX_BY_TARGET[move_name]
    return tuple(state[source_index] for source_index in source_index_by_target)


@dataclass(frozen=True)
class DepthCounts:
    depth: int
    exact_step_states: int
    exact_step_symmetry_classes: int
    new_distance_states: int
    new_distance_symmetry_classes: int
    cumulative_distance_states: int
    cumulative_distance_symmetry_classes: int


@dataclass
class IncrementalSymmetryCounter:
    """
    Cache exact-depth and minimum-distance counts so later depths can build on
    earlier results instead of restarting from the solved cube.
    """

    reducer: SymmetryReducer = field(default_factory=build_full_state_symmetry_reducer, init=False)
    counts: list[DepthCounts] = field(init=False)
    step_frontier: set[State] = field(init=False)
    distance_frontier: set[State] = field(init=False)
    seen_distance: set[State] = field(init=False)
    seen_distance_canonical: set[State] = field(init=False)

    def __post_init__(self) -> None:
        solved_state = Cube().state_key()
        solved_canonical = self.reducer.canonicalize_state(solved_state)[0]
        self.step_frontier = {solved_state}
        self.distance_frontier = {solved_state}
        self.seen_distance = {solved_state}
        self.seen_distance_canonical = {solved_canonical}
        self.counts = [
            DepthCounts(
                depth=0,
                exact_step_states=1,
                exact_step_symmetry_classes=1,
                new_distance_states=1,
                new_distance_symmetry_classes=1,
                cumulative_distance_states=1,
                cumulative_distance_symmetry_classes=1,
            )
        ]

    @property
    def max_depth(self) -> int:
        return self.counts[-1].depth

    def extend_to(self, max_depth: int) -> None:
        if max_depth < 0:
            raise ValueError("max_depth must be non-negative.")

        while self.max_depth < max_depth:
            depth = self.max_depth + 1
            next_step_frontier: set[State] = set()
            for state in self.step_frontier:
                for move_name in MOVE_NAMES:
                    next_step_frontier.add(apply_move_to_state(state, move_name))

            exact_step_canonical = {
                self.reducer.canonicalize_state(state)[0]
                for state in next_step_frontier
            }

            next_distance_frontier: set[State] = set()
            for state in self.distance_frontier:
                for move_name in MOVE_NAMES:
                    next_state = apply_move_to_state(state, move_name)
                    if next_state not in self.seen_distance:
                        next_distance_frontier.add(next_state)

            self.seen_distance.update(next_distance_frontier)
            next_distance_canonical = {
                self.reducer.canonicalize_state(state)[0]
                for state in next_distance_frontier
            }
            self.seen_distance_canonical.update(next_distance_canonical)
            self.counts.append(
                DepthCounts(
                    depth=depth,
                    exact_step_states=len(next_step_frontier),
                    exact_step_symmetry_classes=len(exact_step_canonical),
                    new_distance_states=len(next_distance_frontier),
                    new_distance_symmetry_classes=len(next_distance_canonical),
                    cumulative_distance_states=len(self.seen_distance),
                    cumulative_distance_symmetry_classes=len(self.seen_distance_canonical),
                )
            )
            self.step_frontier = next_step_frontier
            self.distance_frontier = next_distance_frontier

    def counts_through(self, max_depth: int) -> list[DepthCounts]:
        self.extend_to(max_depth)
        return self.counts[: max_depth + 1]

    def exact_step_symmetry_count(self, num_scrambles: int) -> int:
        self.extend_to(num_scrambles)
        return self.counts[num_scrambles].exact_step_symmetry_classes

    def exact_step_symmetry_counts(self, max_depth: int) -> list[int]:
        self.extend_to(max_depth)
        return [
            depth_count.exact_step_symmetry_classes
            for depth_count in self.counts[: max_depth + 1]
        ]


def count_non_symmetric_states_after_scrambles(
    num_scrambles: int,
    counter: IncrementalSymmetryCounter | None = None,
) -> int:
    """
    Return the number of full-cube states reachable after exactly `num_scrambles`
    moves from the solved cube, modulo the full 48 cube symmetries.

    Pass a shared `counter` to reuse previous depths across multiple calls.
    """

    if counter is None:
        counter = IncrementalSymmetryCounter()
    return counter.exact_step_symmetry_count(num_scrambles)


def count_non_symmetric_states_for_consecutive_scrambles(max_scrambles: int) -> list[int]:
    """
    Return exact-step non-symmetric state counts for depths 0..max_scrambles.

    This is efficient for consecutive depths because each larger depth is built
    from the previously cached frontier.
    """

    return IncrementalSymmetryCounter().exact_step_symmetry_counts(max_scrambles)


def count_states_by_depth(
    max_depth: int,
) -> list[DepthCounts]:
    return IncrementalSymmetryCounter().counts_through(max_depth)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Count exact-depth Rubik's cube full sticker states from the solved cube, "
            "and quotient them by the full 48 cube symmetries."
        )
    )
    parser.add_argument(
        "max_depth",
        type=int,
        help="Enumerate depths from 0 through this exact move depth.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    counts = count_states_by_depth(args.max_depth)
    print(
        "depth  exact_step_states  exact_step_symmetry_classes  "
        "new_distance_states  new_distance_symmetry_classes  "
        "cumulative_distance_states  cumulative_distance_symmetry_classes"
    )
    for count in counts:
        print(
            f"{count.depth:>5}  "
            f"{count.exact_step_states:>17}  "
            f"{count.exact_step_symmetry_classes:>27}  "
            f"{count.new_distance_states:>19}  "
            f"{count.new_distance_symmetry_classes:>29}  "
            f"{count.cumulative_distance_states:>26}  "
            f"{count.cumulative_distance_symmetry_classes:>36}"
        )


if __name__ == "__main__":
    main()
