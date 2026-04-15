from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import pickle
from typing import Callable

import numpy as np

from rubiks_cube import Cube, MOVE_NAMES
from rubiks_symmetry import (
    SymmetryReducer,
    get_registered_symmetry_reducer,
)

StateEncoder = Callable[[Cube], tuple[int, ...]]
TargetCounter = Callable[[Cube], int]
TargetChecker = Callable[[Cube], bool]
STATE_ENCODERS: dict[str, StateEncoder] = {
    "full": lambda cube: cube.state_key(),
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
}
TARGET_COUNTERS: dict[str, TargetCounter] = {
    "plus_shape_first_layer": lambda cube: cube.number_of_correct_plus_shape_first_layer_patches(),
    "align_plus_first_layer": lambda cube: cube.number_of_correct_align_plus_first_layer_patches(),
    "d_face": lambda cube: cube.number_of_correct_d_face_patches(),
    "bottom_layer": lambda cube: cube.number_of_correct_bottom_layer_patches(),
}
TARGET_CHECKERS: dict[str, TargetChecker] = {
    "plus_shape_first_layer": lambda cube: cube.is_plus_shape_first_layer_solved(),
    "align_plus_first_layer": lambda cube: cube.is_align_plus_first_layer_solved(),
    "d_face": lambda cube: cube.is_face_solved("D"),
    "bottom_layer": lambda cube: cube.is_bottom_layer_solved(),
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


def get_symmetry_reducer(
    state_mode: str,
    target_name: str,
    use_symmetry: bool,
) -> SymmetryReducer | None:
    del use_symmetry
    return get_registered_symmetry_reducer(state_mode, target_name)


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
            reward = 10000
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
    
    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.rng)

    def _ensure_state(self, state: tuple[int, ...]) -> np.ndarray:
        if state not in self.q_table:
            self.q_table[state] = np.zeros(self.action_size, dtype=np.float32)
        return self.q_table[state]

    def choose_action(self, state: tuple[int, ...], greedy: bool = False) -> int:
        symmetry_name: str | None = None
        canonical_state = state
        if self.symmetry_reducer is not None:
            canonical_state, symmetry_name = self.symmetry_reducer.canonicalize_state(state)

        q_values = self._ensure_state(canonical_state)
        if not greedy and float(self.rng.random()) < self.epsilon:
            action_index = int(self.rng.integers(self.action_size))
        else:
            best_actions = np.flatnonzero(q_values == q_values.max())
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
    ) -> None:
        canonical_state = state
        canonical_next_state = next_state
        canonical_action = action

        if self.symmetry_reducer is not None:
            canonical_state, symmetry_name = self.symmetry_reducer.canonicalize_state(state)
            canonical_next_state, _ = self.symmetry_reducer.canonicalize_state(next_state)
            canonical_action = self.symmetry_reducer.actual_action_to_canonical(
                action, symmetry_name
            )

        q_values = self._ensure_state(canonical_state)
        next_q_values = self._ensure_state(canonical_next_state)
        target = reward if done else reward + self.gamma * float(next_q_values.max())
        self.alpha = max(self.alpha_min, self.alpha/((episode_index)*self.episode_len + 1)**self.alpha_decay)
        q_values[canonical_action] += self.alpha * (target - q_values[canonical_action])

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
    gamma: float = 0.99,
    epsilon: float = 1.0,
    epsilon_decay: float = 0.995,
    epsilon_min: float = 0.05,
    seed: int | None = None,
    state_mode: str = "plus_shape_first_layer_d_edge_position",
    target_name: str = "plus_shape_first_layer",
    use_full_state: bool | None = None,
    use_symmetry: bool = True,
) -> tuple[QLearningAgent, BottomLayerEnv, list[int]]:
    if use_full_state is not None:
        state_mode = "full" if use_full_state else "bottom_layer"
        target_name = "bottom_layer" if not use_full_state else target_name

    env = BottomLayerEnv(
        scramble_moves=scramble_moves,
        max_steps=max_steps,
        rng=seed,
        target_name=target_name,
        state_encoder=get_state_encoder(state_mode),
    )
    agent = QLearningAgent(
        action_size=env.action_size,
        alpha=alpha,
        gamma=gamma,
        epsilon=epsilon,
        epsilon_decay=epsilon_decay,
        epsilon_min=epsilon_min,
        rng=seed,
        symmetry_reducer=get_symmetry_reducer(state_mode, target_name, use_symmetry),
    )
    agent.episode_num = episodes
    agent.episode_len = max_steps
    episode_returns: list[int] = []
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
                #print(f"({env.max_patches} {len(agent.q_table)})",end="")
                break
        #if episode_index - last_solved_episode > 100 and solved_count > 0:
            #print(f"Q_state_num={len(agent.q_table)}. No solves for {episode_index - last_solved_episode} episodes.")
        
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
    gamma: float = 0.99,
    epsilon: float = 1.0,
    epsilon_decay: float = 0.995,
    epsilon_min: float = 0.05,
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
        rng=seed,
        target_name=target_name,
        state_encoder=get_state_encoder(state_mode),
    )
    agent = QLearningAgent(
        action_size=env.action_size,
        alpha=alpha,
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
            state = env.reset(scramble_moves=scramble_moves)
            total_reward = 0
            episode_index += 1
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
        rng=seed,
        target_name="bottom_layer",
        state_encoder=get_state_encoder("bottom_layer"),
    )
    align_env = BottomLayerEnv(
        scramble_moves=curriculum[0],
        max_steps=max_steps if align_max_steps is None else align_max_steps,
        rng=seed,
        target_name="align_plus_first_layer",
        state_encoder=get_state_encoder("align_plus_first_layer"),
    )
    agent = QLearningAgent(
        action_size=env.action_size,
        alpha=alpha,
        gamma=gamma,
        epsilon=epsilon,
        epsilon_decay=epsilon_decay,
        epsilon_min=epsilon_min,
        rng=seed,
        symmetry_reducer=get_symmetry_reducer("bottom_layer", "bottom_layer", use_symmetry),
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
        symmetry_reducer=get_symmetry_reducer(state_mode, target_name, use_symmetry),
    )
    agent.q_table = {
        tuple(state): np.array(values, dtype=np.float32)
        for state, values in payload["q_table"].items()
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
) -> Path:
    return save_q_learning_agent(
        agent,
        path,
        metadata={
            "target_name": "align_plus_first_layer",
            "state_mode": "align_plus_first_layer",
            "description": "Q-learning agent for aligning the D-face plus shape with side centers.",
        },
    )


def load_align_plus_first_layer_model(
    path: str | Path = DEFAULT_ALIGN_PLUS_FIRST_LAYER_MODEL_PATH,
) -> tuple[QLearningAgent, dict[str, object]]:
    return load_q_learning_agent(path, use_symmetry=True)


def save_bottom_layer_from_aligned_plus_model(
    agent: QLearningAgent,
    path: str | Path = DEFAULT_BOTTOM_LAYER_FROM_ALIGNED_PLUS_MODEL_PATH,
) -> Path:
    return save_q_learning_agent(
        agent,
        path,
        metadata={
            "target_name": "bottom_layer",
            "state_mode": "bottom_layer",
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
