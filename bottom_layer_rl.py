from __future__ import annotations

from dataclasses import dataclass, field
import importlib
from pathlib import Path
import pickle
import sys
from typing import Callable

import numpy as np

import rubiks_symmetry
from rubiks_cube import Cube, MOVE_NAMES, MOVE_PERMUTATIONS, PATCH_COORDS
from rubiks_symmetry import (
    SymmetryReducer,
    get_registered_symmetry_reducer,
)

StateEncoder = Callable[[Cube], tuple[int, ...]]
TargetCounter = Callable[[Cube], int]
TargetChecker = Callable[[Cube], bool]
State = tuple[int, ...]
PATCH_COORD_INDEX = {coord: index for index, coord in enumerate(PATCH_COORDS)}
MOVE_SOURCE_INDEX_BY_TARGET: dict[str, tuple[int, ...]] = {}
LIVE_STATUS_INTERVAL = 100
ALIGNED_PLUS_PRESERVING_CORNER_ALGORITHMS: tuple[tuple[str, ...], ...] = (
    ("R", "U", "R'", "U'"),
    ("U", "R", "U'", "R'"),
    ("L'", "U'", "L", "U"),
    ("U'", "L'", "U", "L"),
    ("F", "U", "F'", "U'"),
    ("U", "F", "U'", "F'"),
    ("B'", "U'", "B", "U"),
    ("U'", "B'", "U", "B"),
)
U_ROTATION_VARIANTS: tuple[tuple[str, ...], ...] = (
    (),
    ("U",),
    ("U'",),
    ("U", "U"),
)
CORNER_STAGE_BASE_START_SEQUENCES: dict[str, tuple[str, ...]] = {
    "stage1": (
        "B'", "U'", "B", "U",
        "R", "U'", "L'", "U", "R'", "U'", "L", "U",
        "R'", "U", "R",
    ),
    "stage2": (
        "B'", "U'", "B", "U",
        "R", "U'", "L'", "U", "R'", "U'", "L", "U",
    ),
    "stage3": (
        "R", "U", "R'", "U'",
        "B'", "U'", "B", "U",
    ),
    "stage4": (
        "R", "U", "R'", "U'",
    ),
}

for move_name, permutation in MOVE_PERMUTATIONS.items():
    source_index_by_target = list(range(len(PATCH_COORDS)))
    for old_coord, new_coord in permutation:
        source_index_by_target[PATCH_COORD_INDEX[new_coord]] = PATCH_COORD_INDEX[old_coord]
    MOVE_SOURCE_INDEX_BY_TARGET[move_name] = tuple(source_index_by_target)
STATE_ENCODERS: dict[str, StateEncoder] = {
    "full": lambda cube: cube.state_key(),
    "d_cubies_masked": lambda cube: cube.bottom_layer_state_key(),
    "bottom_layer": lambda cube: cube.bottom_layer_state_key(),
    "d_face": lambda cube: cube.d_face_state_key(),
    "d_face_binary": lambda cube: cube.d_face_binary_state_key(),
    "d_patches_binary": lambda cube: cube.d_patch_binary_state_key(),
    "plus_shape_first_layer": lambda cube: cube.plus_shape_first_layer_state_key(),
    "plus_shape_first_layer_binary": lambda cube: cube.plus_shape_first_layer_binary_state_key(),
    "plus_shape_first_layer_d_edge_position": (
        lambda cube: cube.plus_shape_first_layer_d_edge_position_state_key()
    ),
    "align_plus_first_layer": lambda cube: cube.align_plus_first_layer_state_key(),
    "d_edge_cubies_symmetry": (
        lambda cube: cube.align_plus_first_layer_symmetry_state_key()
    ),
    "align_plus_first_layer_symmetry": (
        lambda cube: cube.align_plus_first_layer_symmetry_state_key()
    ),
}
TARGET_COUNTERS: dict[str, TargetCounter] = {
    "plus_shape_first_layer": lambda cube: cube.number_of_correct_plus_shape_first_layer_patches(),
    "align_plus_first_layer": lambda cube: cube.number_of_correct_align_plus_first_layer_patches(),
    "d_face": lambda cube: cube.number_of_correct_d_face_patches(),
    "bottom_layer": lambda cube: cube.number_of_correct_bottom_layer_patches(),
    "one_corner_first_layer": lambda cube: cube.number_of_correct_first_layer_corners(),
    "opposite_corners_first_layer": lambda cube: cube.number_of_correct_first_layer_corners(),
    "three_corners_first_layer": lambda cube: cube.number_of_correct_first_layer_corners(),
    "four_corners_first_layer": lambda cube: cube.number_of_correct_first_layer_corners(),
}
TARGET_CHECKERS: dict[str, TargetChecker] = {
    "plus_shape_first_layer": lambda cube: cube.is_plus_shape_first_layer_solved(),
    "align_plus_first_layer": lambda cube: cube.is_align_plus_first_layer_solved(),
    "d_face": lambda cube: cube.is_face_solved("D"),
    "bottom_layer": lambda cube: cube.is_bottom_layer_solved(),
    "one_corner_first_layer": lambda cube: cube.is_one_corner_first_layer_solved(),
    "opposite_corners_first_layer": lambda cube: cube.is_opposite_corners_first_layer_solved(),
    "three_corners_first_layer": lambda cube: cube.is_three_corners_first_layer_solved(),
    "four_corners_first_layer": lambda cube: cube.is_four_corners_first_layer_solved(),
}


def get_state_encoder(state_mode: str) -> StateEncoder:
    if state_mode not in STATE_ENCODERS:
        raise KeyError(
            f"Unknown state_mode {state_mode!r}. "
            f"Valid modes: {tuple(STATE_ENCODERS)}"
        )
    return STATE_ENCODERS[state_mode]


def get_target_counter(target_name: str) -> TargetCounter:
    if target_name not in TARGET_COUNTERS:
        raise KeyError(
            f"Unknown target_name {target_name!r}. "
            f"Valid targets: {tuple(TARGET_COUNTERS)}"
        )
    return TARGET_COUNTERS[target_name]


def get_target_checker(target_name: str) -> TargetChecker:
    if target_name not in TARGET_CHECKERS:
        raise KeyError(
            f"Unknown target_name {target_name!r}. "
            f"Valid targets: {tuple(TARGET_CHECKERS)}"
        )
    return TARGET_CHECKERS[target_name]


def get_align_agent_state_mode(align_agent: "QLearningAgent") -> str:
    return (
        "d_edge_cubies_symmetry"
        if align_agent.symmetry_reducer is not None
        else "align_plus_first_layer"
    )


def _render_live_status(message: str, active: bool) -> bool:
    sys.stdout.write(f"\r{message}")
    sys.stdout.flush()
    return active or bool(message)


def _clear_live_status(active: bool) -> bool:
    if active:
        sys.stdout.write("\r" + (" " * 160) + "\r")
        sys.stdout.flush()
    return False


def _print_solve_event(
    stage_label: str,
    stage_index: int,
    total_stages: int,
    scramble_moves: int,
    episode_index: int,
    global_episode_index: int,
    consecutive_solves: int,
    streak_required: int,
    solved_label: str,
    live_status_active: bool,
) -> bool:
    return _clear_live_status(live_status_active)


def get_symmetry_reducer(
    state_mode: str,
    target_name: str,
    use_symmetry: bool,
) -> SymmetryReducer | None:
    if not use_symmetry:
        return None

    reducer = get_registered_symmetry_reducer(state_mode, target_name)
    if reducer is not None:
        return reducer

    # Notebook workflows often reload this module without reloading
    # rubiks_symmetry, so retry once against a freshly reloaded dependency.
    importlib.reload(rubiks_symmetry)
    reducer = rubiks_symmetry.get_registered_symmetry_reducer(state_mode, target_name)
    if reducer is not None:
        return reducer

    raise ValueError(
        "Full 48-symmetry reduction is only available for `state_mode='full'` "
        "or for explicitly registered full-symmetry-compatible reducers. "
        f"No full-symmetry reducer is registered for state_mode={state_mode!r}, "
        f"target_name={target_name!r}."
    )


def recommended_max_steps(scramble_moves: int) -> int:
    if scramble_moves < 0:
        raise ValueError("scramble_moves must be non-negative.")
    return scramble_moves


def apply_move_to_full_state(state: State, move_name: str) -> State:
    source_index_by_target = MOVE_SOURCE_INDEX_BY_TARGET[move_name]
    return tuple(state[source_index] for source_index in source_index_by_target)


def canonicalize_state_key(
    state: State,
    symmetry_reducer: SymmetryReducer | None,
) -> State:
    if symmetry_reducer is None:
        return state
    return symmetry_reducer.canonicalize_state(state)[0]


def bootstrap_unvisited_state_action_values(
    agent: "QLearningAgent",
    env: "BottomLayerEnv",
    state: State,
    allowed_actions: tuple[int, ...] | list[int] | None = None,
    next_allowed_actions_getter: Callable[[Cube, State], tuple[int, ...] | list[int] | None] | None = None,
) -> None:
    canonical_state = state
    symmetry_name: str | None = None
    if agent.symmetry_reducer is not None:
        canonical_state, symmetry_name = agent.symmetry_reducer.canonicalize_state(state)

    if canonical_state in agent.q_table:
        return

    candidate_actions = tuple(range(agent.action_size)) if allowed_actions is None else tuple(allowed_actions)
    if not candidate_actions:
        raise ValueError("No candidate actions available for state bootstrap.")

    q_values = np.full(agent.action_size, -np.inf, dtype=np.float32)
    target_checker = get_target_checker(env.target_name)

    for action_index in candidate_actions:
        move_name = env.action_names[action_index]
        next_cube = env.cube.copy()
        next_cube.apply(move_name)
        next_state = env.state_encoder(next_cube)
        solved = bool(target_checker(next_cube))
        truncated = env.steps_taken + 1 >= env.max_steps and not solved
        reward = 100000000 if solved else -1

        if solved or truncated:
            action_value = float(reward)
        else:
            canonical_next_state = canonicalize_state_key(
                next_state,
                agent.symmetry_reducer,
            )
            next_q_values = agent.q_table.get(canonical_next_state)
            if next_q_values is None:
                next_value = 0.0
            elif next_allowed_actions_getter is None:
                finite_next_values = next_q_values[np.isfinite(next_q_values)]
                next_value = float(finite_next_values.max()) if finite_next_values.size else 0.0
            else:
                next_allowed_actions = next_allowed_actions_getter(next_cube, next_state)
                if next_allowed_actions:
                    if agent.symmetry_reducer is not None:
                        canonical_next_state_2, next_symmetry_name = agent.symmetry_reducer.canonicalize_state(next_state)
                        canonical_next_allowed = sorted(
                            {
                                agent.symmetry_reducer.actual_action_to_canonical(
                                    next_action,
                                    next_symmetry_name,
                                )
                                for next_action in next_allowed_actions
                            }
                        )
                        next_q_values = agent.q_table.get(canonical_next_state_2)
                    else:
                        canonical_next_allowed = sorted(set(next_allowed_actions))
                    if next_q_values is None:
                        next_value = 0.0
                    else:
                        candidate_next_values = next_q_values[np.array(canonical_next_allowed, dtype=np.int64)]
                        finite_next_values = candidate_next_values[np.isfinite(candidate_next_values)]
                        next_value = float(finite_next_values.max()) if finite_next_values.size else 0.0
                else:
                    next_value = 0.0
            action_value = float(reward + agent.gamma * next_value)

        canonical_action = action_index
        if agent.symmetry_reducer is not None and symmetry_name is not None:
            canonical_action = agent.symmetry_reducer.actual_action_to_canonical(
                action_index,
                symmetry_name,
            )
        q_values[canonical_action] = max(q_values[canonical_action], action_value)

    q_values[~np.isfinite(q_values)] = 0.0
    agent.q_table[canonical_state] = q_values
    agent._ensure_state_action_visits(canonical_state)


@dataclass
class RecordedStateBasin:
    seen_states: set[State]
    bootstrap_states: set[State]
    state_values: dict[State, float]
    allowed_actions: dict[State, tuple[int, ...]]


@dataclass
class BottomLayerEnv:
    """
    Episodic environment for solving the bottom layer in one go.

    Reward:
    - -1 for every non-terminal move
    - 0 for a move that reaches a solved bottom layer
    """

    scramble_moves: int = 12
    max_steps: int = 60
    use_dynamic_max_steps: bool = True
    rng: np.random.Generator | int | None = None
    target_name: str = "plus_shape_first_layer"
    state_encoder: StateEncoder | None = None
    cube: Cube = field(default_factory=Cube)
    move_history: list[str] = field(default_factory=list)
    steps_taken: int = 0
    max_patches: int = 0

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.rng)
        if self.state_encoder is None:
            self.state_encoder = get_state_encoder("plus_shape_first_layer_d_edge_position")
        self.max_patches = get_target_counter(self.target_name)(Cube())

    @property
    def action_names(self) -> tuple[str, ...]:
        return MOVE_NAMES

    @property
    def action_size(self) -> int:
        return len(self.action_names)

    def encode_state(self) -> tuple[int, ...]:
        return self.state_encoder(self.cube)

    def reset(self, scramble_moves: int | None = None) -> tuple[int, ...]:
        self.cube.reset()
        self.move_history = []
        self.steps_taken = 0
        scramble_len = self.scramble_moves if scramble_moves is None else scramble_moves
        if self.use_dynamic_max_steps:
            self.max_steps = recommended_max_steps(scramble_len)
        if scramble_len > 0:
            self.move_history = self.cube.scramble(
                num_moves=scramble_len,
                rng=self.rng,
                reset_first=False,
            )
        return self.encode_state()

    def reset_to_cube(self, cube: Cube, copy_state: bool = True) -> tuple[int, ...]:
        self.cube = cube.copy() if copy_state else cube
        self.move_history = []
        self.steps_taken = 0
        return self.encode_state()

    def number_of_correct_patches(self) -> int:
        return get_target_counter(self.target_name)(self.cube)

    def step(self, action_index: int) -> tuple[tuple[int, ...], int, bool, dict[str, object]]:
        move = self.action_names[action_index]
        self.cube.apply(move)
        self.steps_taken += 1
        correct_patches = self.number_of_correct_patches()
        solved = get_target_checker(self.target_name)(self.cube)
        truncated = self.steps_taken >= self.max_steps and not solved

        done = solved or truncated
        if solved:
            reward = 100000000
        else:
            reward = -1

        info = {
            "move": move,
            "target_name": self.target_name,
            "target_solved": solved,
            f"{self.target_name}_solved": solved,
            "truncated": truncated,
            "steps_taken": self.steps_taken,
            "correct_patches": correct_patches,
            "max_target_patches": self.max_patches,
        }
        return self.encode_state(), reward, done, info


@dataclass
class QLearningAgent:
    action_size: int
    alpha: float = 0.2
    alpha_decay: float = 0.4
    alpha_min: float = 0.01
    gamma: float = 0.99
    epsilon: float = 1.0
    epsilon_decay: float = 0.995
    epsilon_min: float = 0.0005
    max_steps: int = 5
    episode_num: int = 5000
    rng: np.random.Generator | int | None = None
    symmetry_reducer: SymmetryReducer | None = None
    q_table: dict[tuple[int, ...], np.ndarray] = field(default_factory=dict)
    state_action_visits: dict[tuple[int, ...], np.ndarray] = field(default_factory=dict)
    
    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.rng)

    def _ensure_state(self, state: tuple[int, ...]) -> np.ndarray:
        if state not in self.q_table:
            self.q_table[state] = np.zeros(self.action_size, dtype=np.float32)
        return self.q_table[state]

    def _ensure_state_action_visits(self, state: tuple[int, ...]) -> np.ndarray:
        if state not in self.state_action_visits:
            self.state_action_visits[state] = np.zeros(self.action_size, dtype=np.int32)
        return self.state_action_visits[state]

    def choose_action(
        self,
        state: tuple[int, ...],
        greedy: bool = False,
        allowed_actions: tuple[int, ...] | list[int] | None = None,
    ) -> int:
        symmetry_name: str | None = None
        canonical_state = state
        if self.symmetry_reducer is not None:
            canonical_state, symmetry_name = self.symmetry_reducer.canonicalize_state(state)

        q_values = self._ensure_state(canonical_state)
        if allowed_actions is None:
            candidate_actions = np.flatnonzero(np.isfinite(q_values))
            if candidate_actions.size == 0:
                candidate_actions = np.arange(self.action_size)
        else:
            if self.symmetry_reducer is not None and symmetry_name is not None:
                candidate_actions = np.array(
                    sorted(
                        {
                            self.symmetry_reducer.actual_action_to_canonical(
                                action_index,
                                symmetry_name,
                            )
                            for action_index in allowed_actions
                        }
                    ),
                    dtype=np.int64,
                )
            else:
                candidate_actions = np.array(sorted(set(allowed_actions)), dtype=np.int64)
            if candidate_actions.size == 0:
                raise ValueError("No allowed actions available for choose_action().")
            candidate_actions = candidate_actions[np.isfinite(q_values[candidate_actions])]
            if candidate_actions.size == 0:
                raise ValueError("Allowed actions were all pruned from the Q-table.")

        if not greedy and float(self.rng.random()) < self.epsilon:
            action_index = int(self.rng.choice(candidate_actions))
        else:
            candidate_q_values = q_values[candidate_actions]
            best_actions = candidate_actions[
                np.flatnonzero(candidate_q_values == candidate_q_values.max())
            ]
            action_index = int(self.rng.choice(best_actions))

        if self.symmetry_reducer is None or symmetry_name is None:
            return action_index
        return self.symmetry_reducer.canonical_action_to_actual(action_index, symmetry_name)

    def update(
        self,
        state: tuple[int, ...],
        action: int,
        reward: float,
        next_state: tuple[int, ...],
        episode_index: int,
        done: bool,
        next_allowed_actions: tuple[int, ...] | list[int] | None = None,
    ) -> None:
        canonical_state = state
        canonical_next_state = next_state
        canonical_action = action
        canonical_next_allowed_actions: np.ndarray | None = None

        if self.symmetry_reducer is not None:
            canonical_state, symmetry_name = self.symmetry_reducer.canonicalize_state(state)
            canonical_next_state, next_symmetry_name = self.symmetry_reducer.canonicalize_state(next_state)
            canonical_action = self.symmetry_reducer.actual_action_to_canonical(
                action, symmetry_name
            )
            if next_allowed_actions is not None:
                canonical_next_allowed_actions = np.array(
                    sorted(
                        {
                            self.symmetry_reducer.actual_action_to_canonical(
                                action_index,
                                next_symmetry_name,
                            )
                            for action_index in next_allowed_actions
                        }
                    ),
                    dtype=np.int64,
                )
        elif next_allowed_actions is not None:
            canonical_next_allowed_actions = np.array(
                sorted(set(next_allowed_actions)),
                dtype=np.int64,
            )

        q_values = self._ensure_state(canonical_state)
        next_q_values = self._ensure_state(canonical_next_state)
        if done:
            target = reward
        elif canonical_next_allowed_actions is None:
            finite_next_values = next_q_values[np.isfinite(next_q_values)]
            next_value = float(finite_next_values.max()) if finite_next_values.size else 0.0
            target = reward + self.gamma * next_value
        else:
            if canonical_next_allowed_actions.size == 0:
                next_value = 0.0
            else:
                candidate_next_values = next_q_values[canonical_next_allowed_actions]
                finite_next_values = candidate_next_values[np.isfinite(candidate_next_values)]
                next_value = float(finite_next_values.max()) if finite_next_values.size else 0.0
            target = reward + self.gamma * next_value
        visit_counts = self._ensure_state_action_visits(canonical_state)
        visit_counts[canonical_action] += 1
        step_alpha = max(
            self.alpha_min,
            self.alpha / float(visit_counts[canonical_action] ** self.alpha_decay),
        )
        q_values[canonical_action] += step_alpha * (target - q_values[canonical_action])

    def decay_epsilon(self) -> None:
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        else:
            self.epsilon = self.epsilon_min


def train_q_learning(
    episodes: int = 5000,
    scramble_moves: int = 8,
    max_steps: int = 60,
    alpha: float = 0.2,
    alpha_decay: float = 0.4,
    alpha_min: float = 0.01,
    gamma: float = 0.99,
    epsilon: float = 1.0,
    epsilon_decay: float = 0.995,
    epsilon_min: float = 0.05,
    use_dynamic_max_steps: bool = True,
    seed: int | None = None,
    state_mode: str = "plus_shape_first_layer_d_edge_position",
    target_name: str = "plus_shape_first_layer",
    use_full_state: bool | None = None,
    use_symmetry: bool = True,
) -> tuple[QLearningAgent, BottomLayerEnv, list[int]]:
    if use_full_state is not None:
        state_mode = "full" if use_full_state else "d_cubies_masked"
        target_name = "bottom_layer" if not use_full_state else target_name

    env = BottomLayerEnv(
        scramble_moves=scramble_moves,
        max_steps=max_steps,
        use_dynamic_max_steps=use_dynamic_max_steps,
        rng=seed,
        target_name=target_name,
        state_encoder=get_state_encoder(state_mode),
    )
    agent = QLearningAgent(
        action_size=env.action_size,
        alpha=alpha,
        alpha_decay=alpha_decay,
        alpha_min=alpha_min,
        gamma=gamma,
        epsilon=epsilon,
        epsilon_decay=epsilon_decay,
        epsilon_min=epsilon_min,
        rng=seed,
        symmetry_reducer=get_symmetry_reducer(state_mode, target_name, use_symmetry),
    )
    agent.episode_num = episodes
    agent.episode_len = max_steps
    episode_returns: list[float] = []
    solved_count = 0
    last_solved_episode = -1
    for episode_index in range(episodes):
        state = env.reset()
        total_reward = 0
        for _ in range(env.max_steps):
            action = agent.choose_action(state)
            next_state, reward, done, info = env.step(action)
            agent.update(state, action, reward, next_state, episode_index, done)
            state = next_state
            total_reward += reward
            if info["target_solved"]:
                print(f"Episode solved with reward {total_reward} in {env.steps_taken} steps.", end=" ")
                solved_count += 1
                print(f"after {episode_index - last_solved_episode - 1} episodes. Q_state_num={len(agent.q_table)}")
                last_solved_episode = episode_index
                
            if done:
                break
        
        episode_returns.append(total_reward)
        agent.decay_epsilon()

    print(f"Successful solves: {solved_count}")

    return agent, env, episode_returns


def train_q_learning_curriculum(
    curriculum: list[int] | tuple[int, ...] = (1, 2, 3, 4, 5, 6),
    episodes_per_stage: int = 1000,
    streak_required: int = 1000,
    max_steps: int = 60,
    alpha: float = 0.2,
    alpha_decay: float = 0.4,
    alpha_min: float = 0.01,
    gamma: float = 0.99,
    epsilon: float = 1.0,
    epsilon_decay: float = 0.995,
    epsilon_min: float = 0.05,
    use_dynamic_max_steps: bool = True,
    seed: int | None = None,
    state_mode: str = "plus_shape_first_layer_d_edge_position",
    target_name: str = "plus_shape_first_layer",
    use_symmetry: bool = True,
) -> tuple[QLearningAgent, BottomLayerEnv, list[int]]:
    if not curriculum:
        raise ValueError("curriculum must contain at least one scramble length.")
    if any(scramble_moves < 0 for scramble_moves in curriculum):
        raise ValueError("curriculum scramble lengths must be non-negative.")
    if episodes_per_stage <= 0:
        raise ValueError("episodes_per_stage must be positive.")

    env = BottomLayerEnv(
        scramble_moves=curriculum[0],
        max_steps=max_steps,
        use_dynamic_max_steps=use_dynamic_max_steps,
        rng=seed,
        target_name=target_name,
        state_encoder=get_state_encoder(state_mode),
    )
    agent = QLearningAgent(
        action_size=env.action_size,
        alpha=alpha,
        alpha_decay=alpha_decay,
        alpha_min=alpha_min,
        gamma=gamma,
        epsilon=epsilon,
        epsilon_decay=epsilon_decay,
        epsilon_min=epsilon_min,
        rng=seed,
        symmetry_reducer=get_symmetry_reducer(state_mode, target_name, use_symmetry),
    )
    agent.episode_num = 0
    agent.episode_len = max_steps

    episode_returns: list[int] = []
    solved_count = 0
    global_episode_index = 0

    for stage_index, scramble_moves in enumerate(curriculum, start=1):
        env.scramble_moves = scramble_moves
        stage_start_episode = global_episode_index
        stage_test_solves = 0
        consecutive_stage_test_solves = 0
        last_stage_test_solve_episode = 0
        live_status_active = False
        print(
            f"Stage 1 | scramble {stage_index}/{len(curriculum)}: "
            f"scramble_moves={scramble_moves}, "
            f"required_consecutive_test_solves={streak_required}, "
            f"least_episodes={episodes_per_stage}"
        )
        episode_index = 0 
        while consecutive_stage_test_solves < streak_required or episode_index < episodes_per_stage:
            state = env.reset(scramble_moves=scramble_moves)
            total_reward = 0
            episode_index += 1
            info: dict[str, object] = {"target_solved": False}
            for _ in range(env.max_steps):
                bootstrap_unvisited_state_action_values(agent, env, state)
                action = agent.choose_action(state)
                next_state, reward, done, info = env.step(action)
                agent.update(state, action, reward, next_state, global_episode_index, done)
                state = next_state
                total_reward += reward
                if done:
                    break

            episode_returns.append(total_reward)
            agent.decay_epsilon()

            _, _, test_solved = run_greedy_episode(
                agent,
                env,
                scramble_moves=scramble_moves,
            )
            if test_solved:
                solved_count += 1
                stage_test_solves += 1
                consecutive_stage_test_solves += 1
                last_stage_test_solve_episode = episode_index
                live_status_active = _print_solve_event(
                    stage_label="Stage 1",
                    stage_index=stage_index,
                    total_stages=len(curriculum),
                    scramble_moves=scramble_moves,
                    episode_index=episode_index,
                    global_episode_index=global_episode_index,
                    consecutive_solves=consecutive_stage_test_solves,
                    streak_required=streak_required,
                    solved_label="greedy test solved",
                    live_status_active=live_status_active,
                )
            else:
                consecutive_stage_test_solves = 0

            global_episode_index += 1

            if not test_solved:
                episodes_since_solve = episode_index - last_stage_test_solve_episode
                if episodes_since_solve >= LIVE_STATUS_INTERVAL:
                    live_status_active = _render_live_status(
                        "Stage 1 "
                        f"| scramble {stage_index}/{len(curriculum)} "
                        f"(moves={scramble_moves}) "
                        f"| no greedy test solve for {episodes_since_solve} episodes "
                        f"| test_streak={consecutive_stage_test_solves}/{streak_required} "
                        f"| epsilon={agent.epsilon:.4f} "
                        f"| q_states={len(agent.q_table)}",
                        live_status_active,
                    )

            if consecutive_stage_test_solves == streak_required and episode_index >= episodes_per_stage:
                live_status_active = _clear_live_status(live_status_active)
                print(
                    f"  Episodes={global_episode_index}, "
                    f"stage_test_streak={consecutive_stage_test_solves}/{streak_required}, "
                    f"stage_test_solves={stage_test_solves}, "
                    f"epsilon={agent.epsilon:.4f}, q_states={len(agent.q_table)}"
                )

        live_status_active = _clear_live_status(live_status_active)
        print(
            f"Stage 1 | scramble {stage_index}/{len(curriculum)} complete: "
            f"consecutive_test_solves={consecutive_stage_test_solves}/{streak_required}, "
            f"total_stage_test_solves={stage_test_solves}, "
            f"stage_episodes={global_episode_index - stage_start_episode}, "
            f"epsilon={agent.epsilon:.4f}, q_states={len(agent.q_table)}"
        )

    agent.episode_num = global_episode_index
    print(f"Successful greedy test solves across curriculum: {solved_count}")
    return agent, env, episode_returns


def build_stage_start_cube(
    starter_agent: QLearningAgent,
    starter_env: BottomLayerEnv,
    scramble_moves: int,
    max_attempts: int = 100,
) -> tuple[Cube, list[str], list[str]]:
    if max_attempts <= 0:
        raise ValueError("max_attempts must be positive.")

    for _ in range(max_attempts):
        cube, solution_moves, solved = run_greedy_episode(
            starter_agent,
            starter_env,
            scramble_moves=scramble_moves,
        )
        if solved:
            return cube, starter_env.move_history.copy(), solution_moves

    raise RuntimeError(
        f"Could not build a solved start state for target "
        f"{starter_env.target_name!r} after {max_attempts} attempts."
    )


def run_greedy_episode_from_cube(
    agent: QLearningAgent,
    env: BottomLayerEnv,
    start_cube: Cube,
    move_history: list[str] | None = None,
    success_checker: Callable[[BottomLayerEnv, State], bool] | None = None,
    allowed_actions_getter: Callable[[BottomLayerEnv, State], tuple[int, ...] | list[int] | None] | None = None,
) -> tuple[Cube, list[str], bool]:
    state = env.reset_to_cube(start_cube)
    env.move_history = [] if move_history is None else list(move_history)
    solution_moves: list[str] = []

    if success_checker is None:
        success_checker = lambda current_env, _state: bool(
            get_target_checker(current_env.target_name)(current_env.cube)
        )

    if success_checker(env, state):
        return env.cube.copy(), solution_moves, True

    for _ in range(env.max_steps):
        allowed_actions = None
        if allowed_actions_getter is not None:
            allowed_actions = allowed_actions_getter(env, state)
            if not allowed_actions:
                return env.cube.copy(), solution_moves, False
        action = agent.choose_action(state, greedy=True, allowed_actions=allowed_actions)
        state, _, done, info = env.step(action)
        solution_moves.append(info["move"])  # type: ignore[arg-type]
        if success_checker(env, state):
            return env.cube.copy(), solution_moves, True
        if done:
            break

    return env.cube.copy(), solution_moves, success_checker(env, state)


def sample_aligned_plus_corner_state(
    start_predicate: Callable[[Cube], bool],
    rng: np.random.Generator | int | None = None,
    min_algorithms: int = 1,
    max_algorithms: int = 6,
    max_attempts: int = 500,
) -> tuple[Cube, list[str]]:
    if min_algorithms <= 0:
        raise ValueError("min_algorithms must be positive.")
    if max_algorithms < min_algorithms:
        raise ValueError("max_algorithms must be at least min_algorithms.")
    if max_attempts <= 0:
        raise ValueError("max_attempts must be positive.")

    generator = np.random.default_rng(rng)

    for _ in range(max_attempts):
        cube = Cube()
        move_history: list[str] = []
        algorithm_count = int(generator.integers(min_algorithms, max_algorithms + 1))
        for _ in range(algorithm_count):
            algorithm = ALIGNED_PLUS_PRESERVING_CORNER_ALGORITHMS[
                int(generator.integers(len(ALIGNED_PLUS_PRESERVING_CORNER_ALGORITHMS)))
            ]
            cube.apply_many(algorithm)
            move_history.extend(algorithm)
        if cube.is_align_plus_first_layer_solved() and start_predicate(cube):
            return cube, move_history

    raise RuntimeError(
        "Could not sample an aligned-plus corner state matching the requested predicate."
    )


def sample_fixed_corner_stage_state(
    base_sequence: tuple[str, ...],
    rng: np.random.Generator | int | None = None,
) -> tuple[Cube, list[str]]:
    generator = np.random.default_rng(rng)
    pre_rotation = U_ROTATION_VARIANTS[int(generator.integers(len(U_ROTATION_VARIANTS)))]
    post_rotation = U_ROTATION_VARIANTS[int(generator.integers(len(U_ROTATION_VARIANTS)))]
    move_history = list(pre_rotation + base_sequence + post_rotation)
    cube = Cube()
    cube.apply_many(move_history)
    return cube, move_history


def build_corner_stage_start_sampler(
    stage_key: str,
    rng: np.random.Generator | int | None = None,
) -> Callable[[], tuple[Cube, list[str]]]:
    if stage_key not in CORNER_STAGE_BASE_START_SEQUENCES:
        raise KeyError(
            f"Unknown corner stage {stage_key!r}. "
            f"Valid stages: {tuple(CORNER_STAGE_BASE_START_SEQUENCES)}"
        )

    generator = np.random.default_rng(rng)

    def sampler() -> tuple[Cube, list[str]]:
        return sample_fixed_corner_stage_state(
            CORNER_STAGE_BASE_START_SEQUENCES[stage_key],
            rng=generator,
        )

    return sampler


def build_agent_generated_corner_stage_sampler(
    align_agent: QLearningAgent,
    prior_stage_agents: tuple[tuple[str, QLearningAgent], ...],
    start_predicate: Callable[[Cube], bool],
    scramble_moves: int = 12,
    align_max_steps: int = 30,
    stage_max_steps: int = 20,
    seed: int | None = None,
    max_attempts: int = 200,
) -> Callable[[], tuple[Cube, list[str]]]:
    if max_attempts <= 0:
        raise ValueError("max_attempts must be positive.")

    align_env = BottomLayerEnv(
        scramble_moves=scramble_moves,
        max_steps=align_max_steps,
        use_dynamic_max_steps=False,
        rng=seed,
        target_name="align_plus_first_layer",
        state_encoder=get_state_encoder(get_align_agent_state_mode(align_agent)),
    )
    stage_envs: list[tuple[str, QLearningAgent, BottomLayerEnv]] = []
    for target_name, agent in prior_stage_agents:
        stage_envs.append(
            (
                target_name,
                agent,
                BottomLayerEnv(
                    scramble_moves=0,
                    max_steps=stage_max_steps,
                    use_dynamic_max_steps=False,
                    rng=seed,
                    target_name=target_name,
                    state_encoder=get_state_encoder("d_cubies_masked"),
                ),
            )
        )

    def sampler() -> tuple[Cube, list[str]]:
        for _ in range(max_attempts):
            aligned_cube, align_moves, aligned = run_greedy_episode(
                align_agent,
                align_env,
                scramble_moves=scramble_moves,
            )
            if not aligned:
                continue

            current_cube = aligned_cube
            move_history = align_env.move_history.copy() + align_moves
            chain_succeeded = True

            for _, agent, env in stage_envs:
                current_cube, stage_moves, reached_target = run_greedy_episode_from_cube(
                    agent,
                    env,
                    current_cube,
                    move_history=move_history,
                )
                move_history.extend(stage_moves)
                if not reached_target:
                    chain_succeeded = False
                    break

            if chain_succeeded and start_predicate(current_cube):
                return current_cube, move_history

        raise RuntimeError(
            "Could not generate a corner-stage start state from the align-plus "
            "and prior-stage agents that matched the requested predicate."
        )

    return sampler


def train_bottom_layer_from_aligned_plus(
    align_agent: QLearningAgent,
    curriculum: list[int] | tuple[int, ...] = (1, 2, 3, 4, 5, 6),
    episodes_per_stage: int = 1000,
    streak_required: int = 1000,
    max_steps: int = 60,
    align_max_steps: int | None = None,
    alpha: float = 0.2,
    gamma: float = 0.99,
    epsilon: float = 1.0,
    epsilon_decay: float = 0.995,
    epsilon_min: float = 0.05,
    use_dynamic_max_steps: bool = True,
    seed: int | None = None,
    use_symmetry: bool = False,
    max_start_attempts: int = 100,
) -> tuple[QLearningAgent, BottomLayerEnv, list[int]]:
    if not curriculum:
        raise ValueError("curriculum must contain at least one scramble length.")
    if any(scramble_moves < 0 for scramble_moves in curriculum):
        raise ValueError("curriculum scramble lengths must be non-negative.")
    if episodes_per_stage <= 0:
        raise ValueError("episodes_per_stage must be positive.")
    if streak_required <= 0:
        raise ValueError("streak_required must be positive.")
    if max_start_attempts <= 0:
        raise ValueError("max_start_attempts must be positive.")

    env = BottomLayerEnv(
        scramble_moves=curriculum[0],
        max_steps=max_steps,
        use_dynamic_max_steps=use_dynamic_max_steps,
        rng=seed,
        target_name="bottom_layer",
        state_encoder=get_state_encoder("d_cubies_masked"),
    )
    align_env = BottomLayerEnv(
        scramble_moves=curriculum[0],
        max_steps=max_steps if align_max_steps is None else align_max_steps,
        use_dynamic_max_steps=use_dynamic_max_steps,
        rng=seed,
        target_name="align_plus_first_layer",
        state_encoder=get_state_encoder(get_align_agent_state_mode(align_agent)),
    )
    agent = QLearningAgent(
        action_size=env.action_size,
        alpha=alpha,
        gamma=gamma,
        epsilon=epsilon,
        epsilon_decay=epsilon_decay,
        epsilon_min=epsilon_min,
        rng=seed,
        symmetry_reducer=get_symmetry_reducer("d_cubies_masked", "bottom_layer", use_symmetry),
    )
    agent.episode_num = 0
    agent.episode_len = max_steps

    episode_returns: list[int] = []
    solved_count = 0
    global_episode_index = 0

    for stage_index, scramble_moves in enumerate(curriculum, start=1):
        env.scramble_moves = scramble_moves
        align_env.scramble_moves = scramble_moves
        stage_start_episode = global_episode_index
        stage_solves = 0
        consecutive_stage_solves = 0
        print(
            f"Stage {stage_index}/{len(curriculum)}: "
            f"scramble_moves={scramble_moves}, "
            f"required_consecutive_solves={streak_required}, "
            f"least_episodes={episodes_per_stage}"
        )
        episode_index = 0

        while consecutive_stage_solves < streak_required or episode_index < episodes_per_stage:
            start_cube, scramble_sequence, align_solution = build_stage_start_cube(
                align_agent,
                align_env,
                scramble_moves=scramble_moves,
                max_attempts=max_start_attempts,
            )
            state = env.reset_to_cube(start_cube)
            env.move_history = scramble_sequence + align_solution
            total_reward = 0
            episode_index += 1

            if get_target_checker(env.target_name)(env.cube):
                solved_count += 1
                stage_solves += 1
                consecutive_stage_solves += 1
                episode_returns.append(total_reward)
                agent.decay_epsilon()
                global_episode_index += 1
                if consecutive_stage_solves == streak_required and episode_index >= episodes_per_stage:
                    print(
                        f"  Episodes={global_episode_index}, "
                        f"stage_streak={consecutive_stage_solves}/{streak_required}, "
                        f"stage_solves={stage_solves}, "
                        f"epsilon={agent.epsilon:.4f}, q_states={len(agent.q_table)}"
                    )
                continue

            for _ in range(env.max_steps):
                action = agent.choose_action(state)
                next_state, reward, done, info = env.step(action)
                agent.update(state, action, reward, next_state, global_episode_index, done)
                state = next_state
                total_reward += reward
                if done:
                    if info["target_solved"]:
                        solved_count += 1
                        stage_solves += 1
                        consecutive_stage_solves += 1
                    else:
                        consecutive_stage_solves = 0
                    break

            episode_returns.append(total_reward)
            agent.decay_epsilon()
            global_episode_index += 1

            if consecutive_stage_solves == streak_required and episode_index >= episodes_per_stage:
                print(
                    f"  Episodes={global_episode_index}, "
                    f"stage_streak={consecutive_stage_solves}/{streak_required}, "
                    f"stage_solves={stage_solves}, "
                    f"epsilon={agent.epsilon:.4f}, q_states={len(agent.q_table)}"
                )

        print(
            f"Stage {stage_index} complete: "
            f"consecutive_solves={consecutive_stage_solves}/{streak_required}, "
            f"total_stage_solves={stage_solves}, "
            f"stage_episodes={global_episode_index - stage_start_episode}, "
            f"epsilon={agent.epsilon:.4f}, q_states={len(agent.q_table)}"
        )

    agent.episode_num = global_episode_index
    print(f"Successful solves across curriculum: {solved_count}")
    return agent, env, episode_returns


DEFAULT_MODEL_DIR = Path("/root/Projects/rubrik's cubic/saved_models")
DEFAULT_PLUS_SHAPE_FIRST_LAYER_MODEL_PATH = (
    DEFAULT_MODEL_DIR / "plus_shape_first_layer_q_agent.pkl"
)
DEFAULT_ALIGN_PLUS_FIRST_LAYER_MODEL_PATH = (
    DEFAULT_MODEL_DIR / "align_plus_first_layer_q_agent.pkl"
)
DEFAULT_BOTTOM_LAYER_FROM_ALIGNED_PLUS_MODEL_PATH = (
    DEFAULT_MODEL_DIR / "bottom_layer_from_aligned_plus_q_agent.pkl"
)


def save_q_learning_agent(
    agent: QLearningAgent,
    path: str | Path,
    metadata: dict[str, object] | None = None,
) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "action_size": agent.action_size,
        "alpha": agent.alpha,
        "alpha_decay": agent.alpha_decay,
        "alpha_min": agent.alpha_min,
        "gamma": agent.gamma,
        "epsilon": agent.epsilon,
        "epsilon_decay": agent.epsilon_decay,
        "epsilon_min": agent.epsilon_min,
        "max_steps": agent.max_steps,
        "episode_num": agent.episode_num,
        "q_table": {state: values.copy() for state, values in agent.q_table.items()},
        "state_action_visits": {
            state: values.copy() for state, values in agent.state_action_visits.items()
        },
        "use_symmetry": agent.symmetry_reducer is not None,
        "metadata": metadata or {},
    }

    with output_path.open("wb") as file:
        pickle.dump(payload, file)

    return output_path


def load_q_learning_agent(
    path: str | Path,
    use_symmetry: bool | None = None,
) -> tuple[QLearningAgent, dict[str, object]]:
    input_path = Path(path)
    with input_path.open("rb") as file:
        payload = pickle.load(file)

    metadata = dict(payload.get("metadata", {}))
    if use_symmetry is None:
        use_symmetry = bool(payload.get("use_symmetry", False))

    state_mode = str(
        metadata.get("state_mode", "plus_shape_first_layer_d_edge_position")
    )
    target_name = str(metadata.get("target_name", "plus_shape_first_layer"))
    resolved_use_symmetry = use_symmetry

    try:
        symmetry_reducer = get_symmetry_reducer(state_mode, target_name, resolved_use_symmetry)
    except ValueError:
        # Allow legacy checkpoints whose state encoding is no longer paired with a
        # registered symmetry reducer to load in non-symmetric mode.
        if resolved_use_symmetry:
            resolved_use_symmetry = False
            symmetry_reducer = get_symmetry_reducer(state_mode, target_name, resolved_use_symmetry)
        else:
            raise

    agent = QLearningAgent(
        action_size=int(payload["action_size"]),
        alpha=float(payload["alpha"]),
        alpha_decay=float(payload["alpha_decay"]),
        alpha_min=float(payload["alpha_min"]),
        gamma=float(payload["gamma"]),
        epsilon=float(payload["epsilon"]),
        epsilon_decay=float(payload["epsilon_decay"]),
        epsilon_min=float(payload["epsilon_min"]),
        max_steps=int(payload["max_steps"]),
        episode_num=int(payload["episode_num"]),
        symmetry_reducer=symmetry_reducer,
    )
    agent.q_table = {
        tuple(state): np.array(values, dtype=np.float32)
        for state, values in payload["q_table"].items()
    }
    agent.state_action_visits = {
        tuple(state): np.array(values, dtype=np.int32)
        for state, values in payload.get("state_action_visits", {}).items()
    }

    return agent, metadata


def save_plus_shape_first_layer_model(
    agent: QLearningAgent,
    path: str | Path = DEFAULT_PLUS_SHAPE_FIRST_LAYER_MODEL_PATH,
) -> Path:
    return save_q_learning_agent(
        agent,
        path,
        metadata={
            "target_name": "plus_shape_first_layer",
            "state_mode": "plus_shape_first_layer_d_edge_position",
            "description": "Q-learning agent for the D-face plus shape target.",
        },
    )


def load_plus_shape_first_layer_model(
    path: str | Path = DEFAULT_PLUS_SHAPE_FIRST_LAYER_MODEL_PATH,
) -> tuple[QLearningAgent, dict[str, object]]:
    return load_q_learning_agent(path, use_symmetry=True)


def save_align_plus_first_layer_model(
    agent: QLearningAgent,
    path: str | Path = DEFAULT_ALIGN_PLUS_FIRST_LAYER_MODEL_PATH,
    state_mode: str | None = None,
) -> Path:
    if state_mode is None:
        state_mode = (
            "d_edge_cubies_symmetry"
            if agent.symmetry_reducer is not None
            else "align_plus_first_layer"
        )
    return save_q_learning_agent(
        agent,
        path,
        metadata={
            "target_name": "align_plus_first_layer",
            "state_mode": state_mode,
            "description": "Q-learning agent for aligning the D-face plus shape with side centers.",
        },
    )


def load_align_plus_first_layer_model(
    path: str | Path = DEFAULT_ALIGN_PLUS_FIRST_LAYER_MODEL_PATH,
    use_symmetry: bool | None = None,
) -> tuple[QLearningAgent, dict[str, object]]:
    return load_q_learning_agent(path, use_symmetry=use_symmetry)


def save_bottom_layer_from_aligned_plus_model(
    agent: QLearningAgent,
    path: str | Path = DEFAULT_BOTTOM_LAYER_FROM_ALIGNED_PLUS_MODEL_PATH,
) -> Path:
    return save_q_learning_agent(
        agent,
        path,
        metadata={
            "target_name": "bottom_layer",
            "state_mode": "d_cubies_masked",
            "description": (
                "Q-learning agent for solving the bottom layer from "
                "align_plus_first_layer start states."
            ),
            "start_stage": "align_plus_first_layer",
        },
    )


def load_bottom_layer_from_aligned_plus_model(
    path: str | Path = DEFAULT_BOTTOM_LAYER_FROM_ALIGNED_PLUS_MODEL_PATH,
) -> tuple[QLearningAgent, dict[str, object]]:
    return load_q_learning_agent(path, use_symmetry=False)


def compare_agent_q_tables(
    agent_a: QLearningAgent,
    agent_b: QLearningAgent,
    atol: float = 1e-6,
) -> dict[str, object]:
    states_a = set(agent_a.q_table)
    states_b = set(agent_b.q_table)
    shared_states = states_a & states_b
    only_in_a = states_a - states_b
    only_in_b = states_b - states_a

    max_abs_diff = 0.0
    mean_abs_diff = 0.0
    mismatched_states: list[tuple[int, ...]] = []

    if shared_states:
        diffs = []
        for state in shared_states:
            diff = np.abs(agent_a.q_table[state] - agent_b.q_table[state])
            diffs.append(diff)
            state_max = float(diff.max())
            if state_max > atol:
                mismatched_states.append(state)
            max_abs_diff = max(max_abs_diff, state_max)
        mean_abs_diff = float(np.mean([diff.mean() for diff in diffs]))

    return {
        "same_action_size": agent_a.action_size == agent_b.action_size,
        "same_q_table_keys": states_a == states_b,
        "num_states_a": len(states_a),
        "num_states_b": len(states_b),
        "num_shared_states": len(shared_states),
        "num_only_in_a": len(only_in_a),
        "num_only_in_b": len(only_in_b),
        "only_in_a_sample": list(sorted(only_in_a))[:5],
        "only_in_b_sample": list(sorted(only_in_b))[:5],
        "num_mismatched_shared_states": len(mismatched_states),
        "mismatched_shared_states_sample": list(sorted(mismatched_states))[:5],
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "allclose_on_shared_states": len(mismatched_states) == 0,
    }


def clone_q_learning_agent(agent: QLearningAgent) -> QLearningAgent:
    cloned = QLearningAgent(
        action_size=agent.action_size,
        alpha=agent.alpha,
        alpha_decay=agent.alpha_decay,
        alpha_min=agent.alpha_min,
        gamma=agent.gamma,
        epsilon=agent.epsilon,
        epsilon_decay=agent.epsilon_decay,
        epsilon_min=agent.epsilon_min,
        max_steps=agent.max_steps,
        episode_num=agent.episode_num,
        rng=agent.rng,
        symmetry_reducer=agent.symmetry_reducer,
    )
    cloned.q_table = {
        state: values.copy()
        for state, values in agent.q_table.items()
    }
    cloned.state_action_visits = {
        state: values.copy()
        for state, values in agent.state_action_visits.items()
    }
    if hasattr(agent, "episode_len"):
        cloned.episode_len = agent.episode_len
    return cloned


def prune_negative_state_action_pairs(
    agent: QLearningAgent,
) -> dict[State, tuple[int, ...]]:
    allowed_actions: dict[State, tuple[int, ...]] = {}
    for state in list(agent.q_table):
        q_values = agent.q_table[state]
        non_negative_actions = tuple(
            int(index) for index in np.flatnonzero(q_values >= 0)
        )
        if not non_negative_actions:
            del agent.q_table[state]
            continue
        q_values[q_values < 0] = -np.inf
        allowed_actions[state] = non_negative_actions
    return allowed_actions


def build_recorded_state_basin(
    agent: QLearningAgent,
    seen_states: set[State],
) -> RecordedStateBasin:
    allowed_actions = prune_negative_state_action_pairs(agent)
    state_values = {
        state: float(agent.q_table[state][list(actions)].max())
        for state, actions in allowed_actions.items()
    }
    bootstrap_states = set(state_values)
    return RecordedStateBasin(
        seen_states=set(seen_states),
        bootstrap_states=bootstrap_states,
        state_values=state_values,
        allowed_actions=allowed_actions,
    )


def actions_leading_to_recorded_states(
    cube: Cube,
    state_encoder: StateEncoder,
    allowed_next_states: set[State],
    symmetry_reducer: SymmetryReducer | None,
) -> tuple[int, ...]:
    allowed_actions: list[int] = []
    for action_index, move_name in enumerate(MOVE_NAMES):
        next_cube = cube.copy()
        next_cube.apply(move_name)
        next_state = state_encoder(next_cube)
        canonical_next_state = canonicalize_state_key(next_state, symmetry_reducer)
        if canonical_next_state in allowed_next_states:
            allowed_actions.append(action_index)
    return tuple(allowed_actions)


def train_first_layer_completion_basin(
    curriculum: list[int] | tuple[int, ...] = tuple(range(1, 11)),
    episodes_per_stage: int = 1000,
    streak_required: int = 1000,
    max_steps: int = 10,
    alpha: float = 0.2,
    alpha_decay: float = 0.4,
    alpha_min: float = 0.01,
    gamma: float = 0.99,
    epsilon: float = 1.0,
    epsilon_decay: float = 0.995,
    epsilon_min: float = 0.05,
    use_dynamic_max_steps: bool = True,
    seed: int | None = None,
    state_mode: str = "d_cubies_masked",
    use_symmetry: bool = True,
) -> tuple[QLearningAgent, BottomLayerEnv, list[int], RecordedStateBasin]:
    agent, env, episode_returns = train_q_learning_curriculum(
        curriculum=curriculum,
        episodes_per_stage=episodes_per_stage,
        streak_required=streak_required,
        max_steps=max_steps,
        alpha=alpha,
        alpha_decay=alpha_decay,
        alpha_min=alpha_min,
        gamma=gamma,
        epsilon=epsilon,
        epsilon_decay=epsilon_decay,
        epsilon_min=epsilon_min,
        use_dynamic_max_steps=use_dynamic_max_steps,
        seed=seed,
        state_mode=state_mode,
        target_name="bottom_layer",
        use_symmetry=use_symmetry,
    )

    seen_states: set[State] = set(agent.q_table)
    basin = build_recorded_state_basin(agent, seen_states)
    return agent, env, episode_returns, basin


def train_aligned_plus_to_recorded_basin(
    align_agent: QLearningAgent,
    completion_agent: QLearningAgent,
    completion_basin: RecordedStateBasin,
    curriculum: list[int] | tuple[int, ...] = tuple(range(1, 11)),
    episodes_per_stage: int = 1000,
    streak_required: int = 1000,
    max_steps: int = 10,
    align_max_steps: int | None = None,
    use_dynamic_max_steps: bool = True,
    seed: int | None = None,
    max_start_attempts: int = 100,
) -> tuple[QLearningAgent, BottomLayerEnv, list[int], RecordedStateBasin]:
    if not curriculum:
        raise ValueError("curriculum must contain at least one scramble length.")

    env = BottomLayerEnv(
        scramble_moves=curriculum[0],
        max_steps=max_steps,
        use_dynamic_max_steps=use_dynamic_max_steps,
        rng=seed,
        target_name="bottom_layer",
        state_encoder=get_state_encoder("d_cubies_masked"),
    )
    align_env = BottomLayerEnv(
        scramble_moves=curriculum[0],
        max_steps=max_steps if align_max_steps is None else align_max_steps,
        use_dynamic_max_steps=use_dynamic_max_steps,
        rng=seed,
        target_name="align_plus_first_layer",
        state_encoder=get_state_encoder(get_align_agent_state_mode(align_agent)),
    )
    agent = clone_q_learning_agent(completion_agent)
    agent.episode_len = max_steps

    episode_returns: list[int] = []
    seen_states = set(completion_basin.seen_states)
    solved_count = 0
    global_episode_index = 0

    for stage_index, scramble_moves in enumerate(curriculum, start=1):
        env.scramble_moves = scramble_moves
        align_env.scramble_moves = scramble_moves
        stage_start_episode = global_episode_index
        stage_test_hits = 0
        consecutive_stage_test_hits = 0
        last_stage_test_hit_episode = 0
        live_status_active = False
        print(
            f"Stage 2 | scramble {stage_index}/{len(curriculum)}: "
            f"scramble_moves={scramble_moves}, "
            f"required_consecutive_test_hits={streak_required}, "
            f"least_episodes={episodes_per_stage}"
        )
        episode_index = 0

        while consecutive_stage_test_hits < streak_required or episode_index < episodes_per_stage:
            start_cube, scramble_sequence, align_solution = build_stage_start_cube(
                align_agent,
                align_env,
                scramble_moves=scramble_moves,
                max_attempts=max_start_attempts,
            )
            state = env.reset_to_cube(start_cube)
            env.move_history = scramble_sequence + align_solution
            seen_states.add(canonicalize_state_key(state, agent.symmetry_reducer))
            total_reward = 0
            episode_index += 1

            hit_basin = False
            for _ in range(env.max_steps):
                bootstrap_unvisited_state_action_values(agent, env, state)
                action = agent.choose_action(state)
                next_state, _, _, info = env.step(action)
                canonical_next_state = canonicalize_state_key(next_state, agent.symmetry_reducer)
                seen_states.add(canonical_next_state)
                hit_basin = canonical_next_state in completion_basin.bootstrap_states
                reward = (
                    completion_basin.state_values[canonical_next_state]
                    if hit_basin
                    else -1
                )
                done = hit_basin or env.steps_taken >= env.max_steps
                agent.update(state, action, reward, next_state, global_episode_index, done)
                state = next_state
                total_reward += reward
                if done:
                    break

            episode_returns.append(total_reward)
            agent.decay_epsilon()

            test_start_cube, test_scramble_sequence, test_align_solution = build_stage_start_cube(
                align_agent,
                align_env,
                scramble_moves=scramble_moves,
                max_attempts=max_start_attempts,
            )
            _, _, test_hit_basin = run_greedy_episode_from_cube(
                agent,
                env,
                test_start_cube,
                move_history=test_scramble_sequence + test_align_solution,
                success_checker=lambda current_env, current_state, basin_states=completion_basin.bootstrap_states, reducer=agent.symmetry_reducer: (
                    canonicalize_state_key(current_state, reducer) in basin_states
                ),
            )
            if test_hit_basin:
                solved_count += 1
                stage_test_hits += 1
                consecutive_stage_test_hits += 1
                last_stage_test_hit_episode = episode_index
                live_status_active = _print_solve_event(
                    stage_label="Stage 2",
                    stage_index=stage_index,
                    total_stages=len(curriculum),
                    scramble_moves=scramble_moves,
                    episode_index=episode_index,
                    global_episode_index=global_episode_index,
                    consecutive_solves=consecutive_stage_test_hits,
                    streak_required=streak_required,
                    solved_label="greedy test basin hit",
                    live_status_active=live_status_active,
                )
            else:
                consecutive_stage_test_hits = 0

            global_episode_index += 1

            if not test_hit_basin:
                episodes_since_hit = episode_index - last_stage_test_hit_episode
                if episodes_since_hit >= LIVE_STATUS_INTERVAL:
                    live_status_active = _render_live_status(
                        "Stage 2 "
                        f"| scramble {stage_index}/{len(curriculum)} "
                        f"(moves={scramble_moves}) "
                        f"| no greedy test basin hit for {episodes_since_hit} episodes "
                        f"| test_streak={consecutive_stage_test_hits}/{streak_required} "
                        f"| epsilon={agent.epsilon:.4f} "
                        f"| q_states={len(agent.q_table)}",
                        live_status_active,
                    )

            if consecutive_stage_test_hits == streak_required and episode_index >= episodes_per_stage:
                live_status_active = _clear_live_status(live_status_active)
                print(
                    f"  Episodes={global_episode_index}, "
                    f"stage_test_streak={consecutive_stage_test_hits}/{streak_required}, "
                    f"stage_test_hits={stage_test_hits}, "
                    f"epsilon={agent.epsilon:.4f}, q_states={len(agent.q_table)}"
                )

        live_status_active = _clear_live_status(live_status_active)
        print(
            f"Stage 2 | scramble {stage_index}/{len(curriculum)} complete: "
            f"consecutive_test_hits={consecutive_stage_test_hits}/{streak_required}, "
            f"total_stage_test_hits={stage_test_hits}, "
            f"stage_episodes={global_episode_index - stage_start_episode}, "
            f"epsilon={agent.epsilon:.4f}, q_states={len(agent.q_table)}"
        )

    agent.episode_num = global_episode_index
    print(f"Successful greedy test basin hits across stage2: {solved_count}")
    basin = build_recorded_state_basin(agent, seen_states)
    return agent, env, episode_returns, basin


def fine_tune_first_layer_on_recorded_states(
    align_agent: QLearningAgent,
    base_agent: QLearningAgent,
    allowed_states: set[State],
    curriculum: list[int] | tuple[int, ...] = tuple(range(1, 11)),
    episodes_per_stage: int = 1000,
    streak_required: int = 1000,
    max_steps: int = 20,
    align_max_steps: int | None = None,
    use_dynamic_max_steps: bool = True,
    seed: int | None = None,
    max_start_attempts: int = 100,
) -> tuple[QLearningAgent, BottomLayerEnv, list[int], RecordedStateBasin]:
    if not curriculum:
        raise ValueError("curriculum must contain at least one scramble length.")

    env = BottomLayerEnv(
        scramble_moves=curriculum[0],
        max_steps=max_steps,
        use_dynamic_max_steps=use_dynamic_max_steps,
        rng=seed,
        target_name="bottom_layer",
        state_encoder=get_state_encoder("d_cubies_masked"),
    )
    align_env = BottomLayerEnv(
        scramble_moves=curriculum[0],
        max_steps=max_steps if align_max_steps is None else align_max_steps,
        use_dynamic_max_steps=use_dynamic_max_steps,
        rng=seed,
        target_name="align_plus_first_layer",
        state_encoder=get_state_encoder(get_align_agent_state_mode(align_agent)),
    )
    agent = clone_q_learning_agent(base_agent)
    agent.episode_len = max_steps

    episode_returns: list[float] = []
    seen_states = set(allowed_states)
    solved_count = 0
    global_episode_index = 0

    for stage_index, scramble_moves in enumerate(curriculum, start=1):
        env.scramble_moves = scramble_moves
        align_env.scramble_moves = scramble_moves
        stage_start_episode = global_episode_index
        stage_test_solves = 0
        consecutive_stage_test_solves = 0
        last_stage_test_solve_episode = 0
        live_status_active = False
        print(
            f"Stage 3 | scramble {stage_index}/{len(curriculum)}: "
            f"scramble_moves={scramble_moves}, "
            f"required_consecutive_test_solves={streak_required}, "
            f"least_episodes={episodes_per_stage}"
        )
        episode_index = 0

        while consecutive_stage_test_solves < streak_required or episode_index < episodes_per_stage:
            start_cube, scramble_sequence, align_solution = build_stage_start_cube(
                align_agent,
                align_env,
                scramble_moves=scramble_moves,
                max_attempts=max_start_attempts,
            )
            state = env.reset_to_cube(start_cube)
            env.move_history = scramble_sequence + align_solution
            seen_states.add(canonicalize_state_key(state, agent.symmetry_reducer))
            total_reward = 0
            episode_index += 1

            solved = False
            progressed = False
            for _ in range(env.max_steps):
                allowed_actions = actions_leading_to_recorded_states(
                    env.cube,
                    env.state_encoder,
                    allowed_states,
                    agent.symmetry_reducer,
                )
                if not allowed_actions:
                    break

                bootstrap_unvisited_state_action_values(
                    agent,
                    env,
                    state,
                    allowed_actions=allowed_actions,
                    next_allowed_actions_getter=lambda next_cube, next_state, allowed=allowed_states, reducer=agent.symmetry_reducer, encoder=env.state_encoder: actions_leading_to_recorded_states(
                        next_cube,
                        encoder,
                        allowed,
                        reducer,
                    ),
                )
                progressed = True
                action = agent.choose_action(state, allowed_actions=allowed_actions)
                next_state, _, _, info = env.step(action)
                canonical_next_state = canonicalize_state_key(next_state, agent.symmetry_reducer)
                seen_states.add(canonical_next_state)
                solved = bool(get_target_checker("bottom_layer")(env.cube))
                reward = 100000000 if solved else -1
                done = solved or env.steps_taken >= env.max_steps
                next_allowed_actions = None
                if not done:
                    next_allowed_actions = actions_leading_to_recorded_states(
                        env.cube,
                        env.state_encoder,
                        allowed_states,
                        agent.symmetry_reducer,
                    )
                agent.update(
                    state,
                    action,
                    reward,
                    next_state,
                    global_episode_index,
                    done,
                    next_allowed_actions=next_allowed_actions,
                )
                state = next_state
                total_reward += reward
                if done:
                    break

            episode_returns.append(total_reward)
            agent.decay_epsilon()

            test_start_cube, test_scramble_sequence, test_align_solution = build_stage_start_cube(
                align_agent,
                align_env,
                scramble_moves=scramble_moves,
                max_attempts=max_start_attempts,
            )
            _, _, test_solved = run_greedy_episode_from_cube(
                agent,
                env,
                test_start_cube,
                move_history=test_scramble_sequence + test_align_solution,
                allowed_actions_getter=lambda current_env, _state, allowed=allowed_states, reducer=agent.symmetry_reducer: actions_leading_to_recorded_states(
                    current_env.cube,
                    current_env.state_encoder,
                    allowed,
                    reducer,
                ),
            )
            if test_solved:
                solved_count += 1
                stage_test_solves += 1
                consecutive_stage_test_solves += 1
                last_stage_test_solve_episode = episode_index
                live_status_active = _print_solve_event(
                    stage_label="Stage 3",
                    stage_index=stage_index,
                    total_stages=len(curriculum),
                    scramble_moves=scramble_moves,
                    episode_index=episode_index,
                    global_episode_index=global_episode_index,
                    consecutive_solves=consecutive_stage_test_solves,
                    streak_required=streak_required,
                    solved_label="greedy test solved",
                    live_status_active=live_status_active,
                )
            else:
                consecutive_stage_test_solves = 0

            global_episode_index += 1

            if not test_solved:
                episodes_since_solve = episode_index - last_stage_test_solve_episode
                if episodes_since_solve >= LIVE_STATUS_INTERVAL:
                    live_status_active = _render_live_status(
                        "Stage 3 "
                        f"| scramble {stage_index}/{len(curriculum)} "
                        f"(moves={scramble_moves}) "
                        f"| no greedy test solve for {episodes_since_solve} episodes "
                        f"| test_streak={consecutive_stage_test_solves}/{streak_required} "
                        f"| epsilon={agent.epsilon:.4f} "
                        f"| q_states={len(agent.q_table)}",
                        live_status_active,
                    )

            if consecutive_stage_test_solves == streak_required and episode_index >= episodes_per_stage:
                live_status_active = _clear_live_status(live_status_active)
                print(
                    f"  Episodes={global_episode_index}, "
                    f"stage_test_streak={consecutive_stage_test_solves}/{streak_required}, "
                    f"stage_test_solves={stage_test_solves}, "
                    f"epsilon={agent.epsilon:.4f}, q_states={len(agent.q_table)}"
                )

        live_status_active = _clear_live_status(live_status_active)
        print(
            f"Stage 3 | scramble {stage_index}/{len(curriculum)} complete: "
            f"consecutive_test_solves={consecutive_stage_test_solves}/{streak_required}, "
            f"total_stage_test_solves={stage_test_solves}, "
            f"stage_episodes={global_episode_index - stage_start_episode}, "
            f"epsilon={agent.epsilon:.4f}, q_states={len(agent.q_table)}"
        )

    agent.episode_num = global_episode_index
    print(f"Successful greedy test solves across stage3: {solved_count}")
    basin = build_recorded_state_basin(agent, seen_states)
    return agent, env, episode_returns, basin


def train_first_layer_via_recorded_states(
    align_agent: QLearningAgent,
    stage1_curriculum: list[int] | tuple[int, ...] = tuple(range(1, 11)),
    stage2_curriculum: list[int] | tuple[int, ...] | None = None,
    stage3_curriculum: list[int] | tuple[int, ...] | None = None,
    episodes_per_stage: int = 1000,
    streak_required: int = 1000,
    stage1_max_steps: int = 10,
    stage2_max_steps: int = 10,
    stage3_max_steps: int = 20,
    alpha: float = 0.2,
    alpha_decay: float = 0.4,
    alpha_min: float = 0.01,
    gamma: float = 0.99,
    epsilon: float = 1.0,
    epsilon_decay: float = 0.995,
    epsilon_min: float = 0.05,
    use_dynamic_max_steps: bool = True,
    seed: int | None = None,
    use_symmetry: bool = True,
    run_stage3: bool = True,
    max_start_attempts: int = 100,
) -> dict[str, object]:
    if stage2_curriculum is None:
        stage2_curriculum = stage1_curriculum
    if stage3_curriculum is None:
        stage3_curriculum = stage2_curriculum

    stage1_agent, stage1_env, stage1_returns, stage1_basin = (
        train_first_layer_completion_basin(
            curriculum=stage1_curriculum,
            episodes_per_stage=episodes_per_stage,
            streak_required=streak_required,
            max_steps=stage1_max_steps,
            alpha=alpha,
            alpha_decay=alpha_decay,
            alpha_min=alpha_min,
            gamma=gamma,
            epsilon=epsilon,
            epsilon_decay=epsilon_decay,
            epsilon_min=epsilon_min,
            use_dynamic_max_steps=use_dynamic_max_steps,
            seed=seed,
            state_mode="d_cubies_masked",
            use_symmetry=use_symmetry,
        )
    )

    stage2_agent, stage2_env, stage2_returns, stage2_basin = (
        train_aligned_plus_to_recorded_basin(
            align_agent=align_agent,
            completion_agent=stage1_agent,
            completion_basin=stage1_basin,
            curriculum=stage2_curriculum,
            episodes_per_stage=episodes_per_stage,
            streak_required=streak_required,
            max_steps=stage2_max_steps,
            use_dynamic_max_steps=use_dynamic_max_steps,
            seed=seed,
            max_start_attempts=max_start_attempts,
        )
    )

    result: dict[str, object] = {
        "stage1": {
            "agent": stage1_agent,
            "env": stage1_env,
            "episode_returns": stage1_returns,
            "basin": stage1_basin,
        },
        "stage2": {
            "agent": stage2_agent,
            "env": stage2_env,
            "episode_returns": stage2_returns,
            "basin": stage2_basin,
        },
    }

    if run_stage3:
        allowed_states = stage1_basin.seen_states | stage2_basin.seen_states
        stage3_agent, stage3_env, stage3_returns, stage3_basin = (
            fine_tune_first_layer_on_recorded_states(
                align_agent=align_agent,
                base_agent=stage2_agent,
                allowed_states=allowed_states,
                curriculum=stage3_curriculum,
                episodes_per_stage=episodes_per_stage,
                streak_required=streak_required,
                max_steps=stage3_max_steps,
                use_dynamic_max_steps=use_dynamic_max_steps,
                seed=seed,
                max_start_attempts=max_start_attempts,
            )
        )
        result["stage3"] = {
            "agent": stage3_agent,
            "env": stage3_env,
            "episode_returns": stage3_returns,
            "basin": stage3_basin,
        }

    return result


def run_greedy_episode(
    agent: QLearningAgent,
    env: BottomLayerEnv,
    scramble_moves: int | None = None,
    reset_env: bool = True,
) -> tuple[Cube, list[str], bool]:
    if not reset_env and scramble_moves is not None:
        raise ValueError("scramble_moves can only be provided when reset_env is True.")

    state = env.reset(scramble_moves=scramble_moves) if reset_env else env.encode_state()
    solution_moves: list[str] = []

    if get_target_checker(env.target_name)(env.cube):
        return env.cube.copy(), solution_moves, True

    for _ in range(env.max_steps):
        action = agent.choose_action(state, greedy=True)
        state, _, done, info = env.step(action)
        solution_moves.append(info["move"])  # type: ignore[arg-type]
        if done:
            return env.cube.copy(), solution_moves, bool(info["target_solved"])

    return env.cube.copy(), solution_moves, get_target_checker(env.target_name)(env.cube)


def train_aligned_plus_corner_stage(
    target_name: str,
    start_predicate: Callable[[Cube], bool],
    start_state_sampler: Callable[[], tuple[Cube, list[str]]] | None = None,
    test_state_sampler: Callable[[], tuple[Cube, list[str]]] | None = None,
    base_agent: QLearningAgent | None = None,
    episodes: int = 1000,
    streak_required: int = 100,
    max_steps: int = 20,
    alpha: float = 0.2,
    alpha_decay: float = 0.4,
    alpha_min: float = 0.01,
    gamma: float = 0.99,
    epsilon: float = 1.0,
    epsilon_decay: float = 0.995,
    epsilon_min: float = 0.05,
    seed: int | None = None,
    use_symmetry: bool = True,
    min_algorithms: int = 1,
    max_algorithms: int = 6,
    max_start_attempts: int = 500,
) -> tuple[QLearningAgent, BottomLayerEnv, list[float]]:
    env = BottomLayerEnv(
        scramble_moves=0,
        max_steps=max_steps,
        use_dynamic_max_steps=False,
        rng=seed,
        target_name=target_name,
        state_encoder=get_state_encoder("d_cubies_masked"),
    )
    if base_agent is None:
        agent = QLearningAgent(
            action_size=env.action_size,
            alpha=alpha,
            alpha_decay=alpha_decay,
            alpha_min=alpha_min,
            gamma=gamma,
            epsilon=epsilon,
            epsilon_decay=epsilon_decay,
            epsilon_min=epsilon_min,
            rng=seed,
            symmetry_reducer=get_symmetry_reducer("d_cubies_masked", "bottom_layer", use_symmetry),
        )
    else:
        agent = clone_q_learning_agent(base_agent)
        agent.epsilon = epsilon
        agent.epsilon_decay = epsilon_decay
        agent.epsilon_min = epsilon_min
        agent.alpha = alpha
        agent.alpha_decay = alpha_decay
        agent.alpha_min = alpha_min
        agent.gamma = gamma
    agent.episode_num = 0
    agent.episode_len = max_steps

    episode_returns: list[float] = []
    consecutive_test_solves = 0
    total_test_solves = 0
    last_test_solve_episode = 0
    live_status_active = False

    print(
        f"Corner stage {target_name}: "
        f"required_consecutive_test_solves={streak_required}, "
        f"least_episodes={episodes}"
    )

    episode_index = 0
    while consecutive_test_solves < streak_required or episode_index < episodes:
        if start_state_sampler is None:
            start_cube, move_history = sample_aligned_plus_corner_state(
                start_predicate=start_predicate,
                rng=seed,
                min_algorithms=min_algorithms,
                max_algorithms=max_algorithms,
                max_attempts=max_start_attempts,
            )
        else:
            start_cube, move_history = start_state_sampler()
        state = env.reset_to_cube(start_cube)
        env.move_history = move_history
        total_reward = 0.0
        episode_index += 1

        for _ in range(env.max_steps):
            bootstrap_unvisited_state_action_values(agent, env, state)
            action = agent.choose_action(state)
            next_state, reward, done, info = env.step(action)
            agent.update(state, action, reward, next_state, episode_index - 1, done)
            state = next_state
            total_reward += reward
            if done:
                break

        episode_returns.append(total_reward)
        agent.decay_epsilon()

        if test_state_sampler is None:
            test_cube, test_moves = sample_aligned_plus_corner_state(
                start_predicate=start_predicate,
                rng=seed,
                min_algorithms=min_algorithms,
                max_algorithms=max_algorithms,
                max_attempts=max_start_attempts,
            )
        else:
            test_cube, test_moves = test_state_sampler()
        _, _, test_solved = run_greedy_episode_from_cube(
            agent,
            env,
            test_cube,
            move_history=test_moves,
        )
        if test_solved:
            total_test_solves += 1
            consecutive_test_solves += 1
            last_test_solve_episode = episode_index
            live_status_active = _print_solve_event(
                stage_label=f"Corner stage {target_name}",
                stage_index=1,
                total_stages=1,
                scramble_moves=0,
                episode_index=episode_index,
                global_episode_index=episode_index - 1,
                consecutive_solves=consecutive_test_solves,
                streak_required=streak_required,
                solved_label="greedy test solved",
                live_status_active=live_status_active,
            )
        else:
            consecutive_test_solves = 0
            episodes_since_solve = episode_index - last_test_solve_episode
            if episodes_since_solve >= LIVE_STATUS_INTERVAL:
                live_status_active = _render_live_status(
                    f"Corner stage {target_name} "
                    f"| no greedy test solve for {episodes_since_solve} episodes "
                    f"| test_streak={consecutive_test_solves}/{streak_required} "
                    f"| epsilon={agent.epsilon:.4f} "
                    f"| q_states={len(agent.q_table)}",
                    live_status_active,
                )

        if consecutive_test_solves == streak_required and episode_index >= episodes:
            live_status_active = _clear_live_status(live_status_active)
            print(
                f"  Episodes={episode_index}, "
                f"stage_test_streak={consecutive_test_solves}/{streak_required}, "
                f"stage_test_solves={total_test_solves}, "
                f"epsilon={agent.epsilon:.4f}, q_states={len(agent.q_table)}"
            )

    live_status_active = _clear_live_status(live_status_active)
    print(
        f"Corner stage {target_name} complete: "
        f"consecutive_test_solves={consecutive_test_solves}/{streak_required}, "
        f"total_stage_test_solves={total_test_solves}, "
        f"episodes={episode_index}, "
        f"epsilon={agent.epsilon:.4f}, q_states={len(agent.q_table)}"
    )

    agent.episode_num = episode_index
    return agent, env, episode_returns


def train_first_layer_corner_stages(
    align_agent: QLearningAgent,
    episodes_per_stage: int = 1000,
    streak_required: int = 100,
    max_steps: int = 20,
    alpha: float = 0.2,
    alpha_decay: float = 0.4,
    alpha_min: float = 0.01,
    gamma: float = 0.99,
    epsilon: float = 1.0,
    epsilon_decay: float = 0.995,
    epsilon_min: float = 0.05,
    seed: int | None = None,
    use_symmetry: bool = True,
    min_algorithms: int = 1,
    max_algorithms: int = 6,
    max_start_attempts: int = 500,
    align_scramble_moves: int = 12,
    align_max_steps: int = 30,
) -> dict[str, object]:
    stage_definitions = (
        (
            "stage1",
            "one_corner_first_layer",
            lambda cube: cube.is_align_plus_first_layer_solved()
            and cube.number_of_correct_first_layer_corners() == 0,
        ),
        (
            "stage2",
            "opposite_corners_first_layer",
            lambda cube: cube.is_align_plus_first_layer_solved()
            and cube.number_of_correct_first_layer_corners() == 1,
        ),
        (
            "stage3",
            "three_corners_first_layer",
            lambda cube: cube.is_align_plus_first_layer_solved()
            and cube.number_of_correct_first_layer_corners() == 2
            and cube.has_correct_opposite_first_layer_corner_pair(),
        ),
        (
            "stage4",
            "four_corners_first_layer",
            lambda cube: cube.is_align_plus_first_layer_solved()
            and cube.number_of_correct_first_layer_corners() == 3,
        ),
    )

    result: dict[str, object] = {}
    base_agent: QLearningAgent | None = None
    trained_stage_agents: list[tuple[str, QLearningAgent]] = []

    for stage_key, target_name, start_predicate in stage_definitions:
        stage_sampler = build_agent_generated_corner_stage_sampler(
            align_agent=align_agent,
            prior_stage_agents=tuple(trained_stage_agents),
            start_predicate=start_predicate,
            scramble_moves=align_scramble_moves,
            align_max_steps=align_max_steps,
            stage_max_steps=max_steps,
            seed=seed,
            max_attempts=max_start_attempts,
        )
        agent, env, episode_returns = train_aligned_plus_corner_stage(
            target_name=target_name,
            start_predicate=start_predicate,
            start_state_sampler=stage_sampler,
            test_state_sampler=stage_sampler,
            base_agent=base_agent,
            episodes=episodes_per_stage,
            streak_required=streak_required,
            max_steps=max_steps,
            alpha=alpha,
            alpha_decay=alpha_decay,
            alpha_min=alpha_min,
            gamma=gamma,
            epsilon=epsilon,
            epsilon_decay=epsilon_decay,
            epsilon_min=epsilon_min,
            seed=seed,
            use_symmetry=use_symmetry,
            min_algorithms=min_algorithms,
            max_algorithms=max_algorithms,
            max_start_attempts=max_start_attempts,
        )
        result[stage_key] = {
            "agent": agent,
            "env": env,
            "episode_returns": episode_returns,
            "target_name": target_name,
        }
        base_agent = agent
        trained_stage_agents.append((target_name, agent))

    return result
