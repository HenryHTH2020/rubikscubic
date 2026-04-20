from __future__ import annotations

import copy
from dataclasses import dataclass, field
import argparse
import heapq
from pathlib import Path
import re
import time
from typing import Any, Callable, Protocol, Sequence

import numpy as np

from rubiks_cube import Cube, FACE_ORDER, MOVE_NAMES, PATCH_COORDS

try:
    import torch
    from torch import nn
except ModuleNotFoundError:  # pragma: no cover - depends on active environment
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


StateKey = tuple[int, ...]


class CostToGoHeuristic(Protocol):
    def predict(self, cubes: Sequence[Cube]) -> np.ndarray:
        """Return one cost-to-go estimate per cube."""


def require_torch() -> Any:
    if torch is None or nn is None:
        raise RuntimeError(
            "PyTorch is required for DeepCubeA's neural value function. "
            "Run this from the MLE conda environment, for example: "
            "`conda run -n MLE python deepcubea.py ...`."
        )
    return torch


def resolve_cuda_device(device: str | None = None) -> Any:
    torch_module = require_torch()
    selected = torch_module.device("cuda" if device is None else device)
    if selected.type != "cuda":
        raise ValueError(
            "This DeepCubeA implementation is configured to avoid CPU neural "
            "execution. Use a CUDA device such as `cuda` or `cuda:0`."
        )
    if not torch_module.cuda.is_available():
        raise RuntimeError(
            "CUDA is not visible to PyTorch. In this workspace GPU access may "
            "require running the command with elevated device permissions."
        )
    return selected


def cube_to_one_hot_vector(cube: Cube) -> np.ndarray:
    """
    Encode a cube exactly as described in the paper: 54 sticker locations times
    6 possible colors, flattened to 324 float features.
    """

    encoded = np.zeros(len(PATCH_COORDS) * len(FACE_ORDER), dtype=np.float32)
    for patch_index, color_index in enumerate(cube.state_key()):
        encoded[patch_index * len(FACE_ORDER) + color_index] = 1.0
    return encoded


def cubes_to_one_hot_matrix(cubes: Sequence[Cube]) -> np.ndarray:
    matrix = np.zeros(
        (len(cubes), len(PATCH_COORDS) * len(FACE_ORDER)),
        dtype=np.float32,
    )
    for row_index, cube in enumerate(cubes):
        matrix[row_index] = cube_to_one_hot_vector(cube)
    return matrix


def is_goal_state_key(state_key: StateKey, goal_key: StateKey | None = None) -> bool:
    return state_key == (Cube().state_key() if goal_key is None else goal_key)


if nn is not None:

    class ResidualBlock(nn.Module):
        def __init__(self, width: int = 1000) -> None:
            super().__init__()
            self.layers = nn.Sequential(
                nn.Linear(width, width),
                nn.BatchNorm1d(width),
                nn.ReLU(),
                nn.Linear(width, width),
                nn.BatchNorm1d(width),
            )
            self.activation = nn.ReLU()

        def forward(self, inputs: Any) -> Any:
            return self.activation(inputs + self.layers(inputs))


    class DeepCubeACostToGoNetwork(nn.Module):
        """
        Residual cost-to-go network from the paper.

        Paper-sized Rubik's cube model:
        - 324 input features
        - fully connected layers of 5000 and 1000 units
        - four residual blocks, each with two 1000-unit hidden layers
        - one linear output estimating distance-to-goal
        """

        def __init__(
            self,
            input_dim: int = 324,
            first_hidden: int = 5000,
            residual_width: int = 1000,
            residual_blocks: int = 4,
        ) -> None:
            super().__init__()
            self.input = nn.Sequential(
                nn.Linear(input_dim, first_hidden),
                nn.BatchNorm1d(first_hidden),
                nn.ReLU(),
                nn.Linear(first_hidden, residual_width),
                nn.BatchNorm1d(residual_width),
                nn.ReLU(),
            )
            self.residual = nn.Sequential(
                *[ResidualBlock(residual_width) for _ in range(residual_blocks)]
            )
            self.output = nn.Linear(residual_width, 1)

        def forward(self, inputs: Any) -> Any:
            hidden = self.input(inputs)
            hidden = self.residual(hidden)
            return self.output(hidden).squeeze(-1)

else:
    ResidualBlock = None  # type: ignore[assignment]
    DeepCubeACostToGoNetwork = None  # type: ignore[assignment]


def build_cost_to_go_network(
    *,
    paper_sized: bool = True,
    input_dim: int = 324,
) -> Any:
    """
    Build the paper model by default.

    Set paper_sized=False for quick smoke tests; the training algorithm is the
    same, but the network is deliberately tiny.
    """

    require_torch()
    if DeepCubeACostToGoNetwork is None:
        raise RuntimeError("DeepCubeACostToGoNetwork is unavailable without PyTorch.")
    if paper_sized:
        return DeepCubeACostToGoNetwork(input_dim=input_dim)
    return DeepCubeACostToGoNetwork(
        input_dim=input_dim,
        first_hidden=256,
        residual_width=128,
        residual_blocks=2,
    )


@dataclass
class TorchCostToGoHeuristic:
    model: Any
    device: str | None = None
    predict_batch_size: int = 65536

    def __post_init__(self) -> None:
        self.device_obj = resolve_cuda_device(self.device)
        self.model.to(self.device_obj)
        self.model.eval()

    def predict(self, cubes: Sequence[Cube]) -> np.ndarray:
        if not cubes:
            return np.empty(0, dtype=np.float32)
        encoded = cubes_to_one_hot_matrix(cubes)
        return predict_encoded_with_model(
            self.model,
            encoded,
            device=self.device_obj,
            batch_size=self.predict_batch_size,
        )


@dataclass
class CudaZeroCostToGoHeuristic:
    """
    GPU-backed zero heuristic for testing BWAS mechanics without a trained DNN.

    With path_cost_weight=1 this behaves like uniform-cost search.
    """

    device: str | None = None

    def __post_init__(self) -> None:
        self.device_obj = resolve_cuda_device(self.device)

    def predict(self, cubes: Sequence[Cube]) -> np.ndarray:
        torch_module = require_torch()
        values = torch_module.zeros(len(cubes), device=self.device_obj)
        return values.detach().cpu().numpy().astype(np.float32, copy=False)


def predict_encoded_with_model(
    model: Any,
    encoded: np.ndarray,
    *,
    device: Any,
    batch_size: int,
    progress_callback: Callable[[int, int], None] | None = None,
) -> np.ndarray:
    torch_module = require_torch()
    was_training = bool(model.training)
    model.eval()
    predictions: list[np.ndarray] = []

    with torch_module.inference_mode():
        for start in range(0, len(encoded), batch_size):
            stop = min(start + batch_size, len(encoded))
            batch = torch_module.as_tensor(
                encoded[start:stop],
                dtype=torch_module.float32,
                device=device,
            )
            values = model(batch).detach().float().cpu().numpy()
            predictions.append(values)
            if progress_callback is not None:
                progress_callback(stop, len(encoded))

    if was_training:
        model.train()
    return np.concatenate(predictions).astype(np.float32, copy=False)


@dataclass
class DAVIConfig:
    """
    Deep approximate value iteration settings.

    The paper used batch_size=10000, max_scramble_depth=30 for Rubik's cube,
    Adam, no regularization, an error threshold of 0.05 checked every 5000
    iterations, and 1,000,000 training iterations.
    """

    batch_size: int = 10000
    max_scramble_depth: int = 30
    learning_rate: float = 1e-3
    target_predict_batch_size: int = 65536
    target_update_every: int = 100
    clamp_target_values: bool = True
    progress_every_seconds: float = 30.0
    device: str | None = None
    seed: int | None = None


@dataclass
class TimedProgressLogger:
    every_seconds: float
    started_at: float = field(default_factory=time.perf_counter)
    last_report_at: float = field(default_factory=time.perf_counter)

    @property
    def enabled(self) -> bool:
        return self.every_seconds > 0

    def maybe(self, message: str) -> None:
        if not self.enabled:
            return
        now = time.perf_counter()
        if now - self.last_report_at < self.every_seconds:
            return
        self.last_report_at = now
        print(
            f"progress={format_duration(now - self.started_at)} {message}",
            flush=True,
        )


@dataclass
class DAVITrainingStats:
    iteration: int
    loss: float
    batch_size: int = 0
    examples_seen: int = 0
    data_seconds: float = 0.0
    target_seconds: float = 0.0
    train_seconds: float = 0.0
    elapsed_seconds: float = 0.0
    cuda_memory_mb: float = 0.0


@dataclass
class EvaluationConfig:
    """
    Lightweight intermediate evaluation settings.

    By default, evaluation is disabled. Set every > 0 to report heuristic
    estimates by scramble depth. Set search_samples > 0 to also run BWAS.
    """

    every: int = 0
    depths: tuple[int, ...] = (1, 2, 5, 10, 20, 30)
    samples: int = 20
    predict_batch_size: int = 65536
    search_samples: int = 0
    search_batch_size: int = 1000
    search_max_generated_nodes: int = 100_000
    search_path_cost_weight: float = 0.6
    seed: int | None = None


@dataclass
class DeepApproximateValueIterationTrainer:
    model: Any
    config: DAVIConfig = field(default_factory=DAVIConfig)
    evaluation_config: EvaluationConfig = field(default_factory=EvaluationConfig)
    action_names: tuple[str, ...] = MOVE_NAMES

    def __post_init__(self) -> None:
        torch_module = require_torch()
        self.device = resolve_cuda_device(self.config.device)
        self.rng = np.random.default_rng(self.config.seed)
        self.eval_rng = np.random.default_rng(self.evaluation_config.seed)
        self.model.to(self.device)
        self.target_model = copy.deepcopy(self.model).to(self.device)
        self.target_model.eval()
        for parameter in self.target_model.parameters():
            parameter.requires_grad_(False)
        self.optimizer = torch_module.optim.Adam(
            self.model.parameters(),
            lr=self.config.learning_rate,
        )
        self.loss_fn = torch_module.nn.MSELoss()
        self.goal_key = Cube().state_key()
        self.progress_logger = TimedProgressLogger(
            self.config.progress_every_seconds
        )
        self._validate_evaluation_config()
        self._validate_training_config()

    def _validate_training_config(self) -> None:
        if self.config.target_update_every < 0:
            raise ValueError("target_update_every must be non-negative.")

    def _validate_evaluation_config(self) -> None:
        if self.evaluation_config.every < 0:
            raise ValueError("eval_every must be non-negative.")
        if self.evaluation_config.samples <= 0:
            raise ValueError("eval_samples must be positive.")
        if self.evaluation_config.predict_batch_size <= 0:
            raise ValueError("eval_predict_batch_size must be positive.")
        if self.evaluation_config.search_samples < 0:
            raise ValueError("eval_search_samples must be non-negative.")
        if self.evaluation_config.search_batch_size <= 0:
            raise ValueError("eval_search_batch_size must be positive.")
        if self.evaluation_config.search_max_generated_nodes <= 0:
            raise ValueError("eval_search_max_generated_nodes must be positive.")
        if self.evaluation_config.search_path_cost_weight < 0:
            raise ValueError("eval_search_path_cost_weight must be non-negative.")
        if any(depth < 0 for depth in self.evaluation_config.depths):
            raise ValueError("eval_depths must be non-negative.")

    def sample_training_cubes(self, iteration: int = 0) -> list[Cube]:
        """
        Sample states by scrambling the solved cube k times, k uniform in [1, K].

        This is the reverse-from-goal distribution used by DeepCubeA to make
        value information propagate outward from the single goal state.
        """

        cubes: list[Cube] = []
        for cube_index in range(self.config.batch_size):
            scramble_depth = int(
                self.rng.integers(1, self.config.max_scramble_depth + 1)
            )
            cube = Cube()
            cube.scramble(
                num_moves=scramble_depth,
                rng=self.rng,
                reset_first=False,
            )
            cubes.append(cube)
            if (cube_index + 1) % 512 == 0:
                self.progress_logger.maybe(
                    f"iteration={iteration} sampled_cubes="
                    f"{cube_index + 1:,}/{self.config.batch_size:,}"
                )
        return cubes

    def compute_davi_targets(
        self,
        cubes: Sequence[Cube],
        iteration: int = 0,
    ) -> np.ndarray:
        """
        J'(s) = min_a [1 + J(A(s, a))], with J(goal) forced to 0.
        """

        child_cubes: list[Cube] = []
        child_goal_mask: list[bool] = []
        for cube in cubes:
            for move in self.action_names:
                child = cube.turned(move)
                child_cubes.append(child)
                child_goal_mask.append(child.state_key() == self.goal_key)
            if len(child_cubes) % 24000 == 0:
                self.progress_logger.maybe(
                    f"iteration={iteration} generated_target_children="
                    f"{len(child_cubes):,}/{len(cubes) * len(self.action_names):,}"
                )

        encoded_children = cubes_to_one_hot_matrix(child_cubes)
        self.progress_logger.maybe(
            f"iteration={iteration} encoded_target_children={len(child_cubes):,}"
        )
        child_values = predict_encoded_with_model(
            self.target_model,
            encoded_children,
            device=self.device,
            batch_size=self.config.target_predict_batch_size,
            progress_callback=lambda done, total: self.progress_logger.maybe(
                f"iteration={iteration} predicted_target_children="
                f"{done:,}/{total:,}"
            ),
        )
        if self.config.clamp_target_values:
            child_values = np.maximum(child_values, 0.0)
        child_values[np.array(child_goal_mask, dtype=bool)] = 0.0
        child_values = child_values.reshape(len(cubes), len(self.action_names))

        targets = 1.0 + child_values.min(axis=1)
        state_goal_mask = np.array(
            [cube.state_key() == self.goal_key for cube in cubes],
            dtype=bool,
        )
        targets[state_goal_mask] = 0.0
        return targets.astype(np.float32, copy=False)

    def train_step(self, iteration: int = 0) -> DAVITrainingStats:
        torch_module = require_torch()
        data_start = time.perf_counter()
        self.progress_logger.maybe(f"iteration={iteration} sampling started")
        cubes = self.sample_training_cubes(iteration=iteration)
        self.progress_logger.maybe(f"iteration={iteration} encoding inputs started")
        inputs = cubes_to_one_hot_matrix(cubes)
        data_seconds = time.perf_counter() - data_start

        target_start = time.perf_counter()
        self.progress_logger.maybe(f"iteration={iteration} target update started")
        targets = self.compute_davi_targets(cubes, iteration=iteration)
        torch_module.cuda.synchronize(self.device)
        target_seconds = time.perf_counter() - target_start

        self.model.train()
        self.progress_logger.maybe(f"iteration={iteration} train step started")
        input_tensor = torch_module.as_tensor(
            inputs,
            dtype=torch_module.float32,
            device=self.device,
        )
        target_tensor = torch_module.as_tensor(
            targets,
            dtype=torch_module.float32,
            device=self.device,
        )

        train_start = time.perf_counter()
        self.optimizer.zero_grad(set_to_none=True)
        predictions = self.model(input_tensor)
        loss = self.loss_fn(predictions, target_tensor)
        loss.backward()
        self.optimizer.step()
        torch_module.cuda.synchronize(self.device)
        train_seconds = time.perf_counter() - train_start

        return DAVITrainingStats(
            iteration=0,
            loss=float(loss.detach().cpu()),
            batch_size=len(cubes),
            data_seconds=data_seconds,
            target_seconds=target_seconds,
            train_seconds=train_seconds,
            cuda_memory_mb=cuda_memory_allocated_mb(self.device),
        )

    def sync_target_model(self, iteration: int, reason: str) -> None:
        self.target_model.load_state_dict(self.model.state_dict())
        self.target_model.eval()
        print(
            f"target_model synced: iteration={iteration} reason={reason}",
            flush=True,
        )

    def sample_evaluation_cubes(self, depth: int) -> list[Cube]:
        cubes: list[Cube] = []
        for _ in range(self.evaluation_config.samples):
            cube = Cube()
            cube.scramble(num_moves=depth, rng=self.eval_rng, reset_first=False)
            cubes.append(cube)
        return cubes

    def evaluate(self, iteration: int) -> None:
        torch_module = require_torch()
        if self.evaluation_config.every <= 0:
            return

        was_training = bool(self.model.training)
        started_at = time.perf_counter()
        search_enabled = self.evaluation_config.search_samples > 0
        print(
            "eval started: "
            f"iteration={iteration} "
            f"depths={','.join(str(depth) for depth in self.evaluation_config.depths)} "
            f"samples={self.evaluation_config.samples} "
            f"search_samples={self.evaluation_config.search_samples}",
            flush=True,
        )

        heuristic: TorchCostToGoHeuristic | None = None
        if search_enabled:
            heuristic = TorchCostToGoHeuristic(
                self.model,
                device=self.config.device,
                predict_batch_size=self.evaluation_config.predict_batch_size,
            )

        for depth in self.evaluation_config.depths:
            depth_started_at = time.perf_counter()
            cubes = self.sample_evaluation_cubes(depth)
            encoded = cubes_to_one_hot_matrix(cubes)
            predictions = predict_encoded_with_model(
                self.model,
                encoded,
                device=self.device,
                batch_size=self.evaluation_config.predict_batch_size,
            )
            torch_module.cuda.synchronize(self.device)

            parts = [
                f"eval iteration={iteration}",
                f"depth={depth}",
                f"samples={len(cubes)}",
                f"avg_h={float(np.mean(predictions)):.3f}",
                f"std_h={float(np.std(predictions)):.3f}",
                f"min_h={float(np.min(predictions)):.3f}",
                f"max_h={float(np.max(predictions)):.3f}",
            ]

            if heuristic is not None:
                solver = BatchWeightedAStarSolver(
                    heuristic=heuristic,
                    path_cost_weight=self.evaluation_config.search_path_cost_weight,
                    batch_size=self.evaluation_config.search_batch_size,
                    max_generated_nodes=(
                        self.evaluation_config.search_max_generated_nodes
                    ),
                    log_every=0,
                )
                search_cubes = cubes[: self.evaluation_config.search_samples]
                results = [solver.solve(cube) for cube in search_cubes]
                solved_results = [result for result in results if result.solved]
                if solved_results:
                    avg_solution_len = float(
                        np.mean([result.path_cost for result in solved_results])
                    )
                else:
                    avg_solution_len = float("nan")
                parts.extend(
                    [
                        f"solved={len(solved_results)}/{len(search_cubes)}",
                        f"avg_solution_len={avg_solution_len:.2f}",
                        f"avg_generated={float(np.mean([r.generated_nodes for r in results])):.0f}",
                        f"avg_expanded={float(np.mean([r.expanded_nodes for r in results])):.0f}",
                    ]
                )

            parts.append(
                f"elapsed={format_duration(time.perf_counter() - depth_started_at)}"
            )
            print(" ".join(parts), flush=True)

        print(
            "eval finished: "
            f"iteration={iteration} elapsed={format_duration(time.perf_counter() - started_at)}",
            flush=True,
        )
        if was_training:
            self.model.train()

    def fit(
        self,
        iterations: int,
        *,
        log_every: int = 100,
        start_iteration: int = 0,
        checkpoint_every: int = 0,
        checkpoint_dir: str | Path | None = None,
        callback: Callable[[DAVITrainingStats], None] | None = None,
    ) -> list[DAVITrainingStats]:
        if start_iteration < 0:
            raise ValueError("start_iteration must be non-negative.")
        if checkpoint_every < 0:
            raise ValueError("checkpoint_every must be non-negative.")
        if start_iteration >= iterations:
            print(
                "DAVI training skipped: "
                f"start_iteration={start_iteration} iterations={iterations}",
                flush=True,
            )
            return []

        started_at = time.perf_counter()
        print(
            "DAVI training started: "
            f"start_iteration={start_iteration} iterations={iterations} "
            f"batch_size={self.config.batch_size} "
            f"K={self.config.max_scramble_depth} device={self.device}",
            flush=True,
        )
        history: list[DAVITrainingStats] = []
        for iteration in range(start_iteration + 1, iterations + 1):
            stats = self.train_step(iteration=iteration)
            elapsed = time.perf_counter() - started_at
            stats = DAVITrainingStats(
                iteration=iteration,
                loss=stats.loss,
                batch_size=stats.batch_size,
                examples_seen=(iteration - start_iteration) * self.config.batch_size,
                data_seconds=stats.data_seconds,
                target_seconds=stats.target_seconds,
                train_seconds=stats.train_seconds,
                elapsed_seconds=elapsed,
                cuda_memory_mb=stats.cuda_memory_mb,
            )
            if callback is not None:
                callback(stats)
            if log_every > 0 and iteration % log_every == 0:
                completed_iterations = iteration - start_iteration
                iterations_per_second = completed_iterations / max(elapsed, 1e-9)
                print(
                    f"iteration={iteration}/{iterations} "
                    f"loss={stats.loss:.6f} "
                    f"examples={stats.examples_seen:,} "
                    f"elapsed={format_duration(elapsed)} "
                    f"iter/s={iterations_per_second:.3f} "
                    f"data={stats.data_seconds:.2f}s "
                    f"targets={stats.target_seconds:.2f}s "
                    f"train={stats.train_seconds:.2f}s "
                    f"cuda_mem={stats.cuda_memory_mb:.0f}MB",
                    flush=True,
                )
            if (
                self.evaluation_config.every > 0
                and iteration % self.evaluation_config.every == 0
            ):
                self.evaluate(iteration)
            if (
                self.config.target_update_every > 0
                and iteration % self.config.target_update_every == 0
            ):
                self.sync_target_model(iteration, "periodic")
            if (
                checkpoint_every > 0
                and checkpoint_dir is not None
                and iteration % checkpoint_every == 0
            ):
                save_training_checkpoint(
                    checkpoint_dir,
                    iteration=iteration,
                    model=self.model,
                    target_model=self.target_model,
                    optimizer=self.optimizer,
                    config=self.config,
                    evaluation_config=self.evaluation_config,
                    rng=self.rng,
                    eval_rng=self.eval_rng,
                )
            history.append(stats)
        return history


@dataclass(slots=True)
class SearchNode:
    cube: Cube
    state_key: StateKey
    g_cost: int
    h_cost: float
    parent: "SearchNode | None" = None
    move: str | None = None

    @property
    def f_cost(self) -> float:
        return self.g_cost + self.h_cost


@dataclass
class BatchWeightedAStarResult:
    solved: bool
    moves: list[str]
    path_cost: int
    generated_nodes: int
    expanded_nodes: int
    iterations: int
    final_cube: Cube


@dataclass
class BatchWeightedAStarSolver:
    heuristic: CostToGoHeuristic
    path_cost_weight: float = 0.6
    batch_size: int = 10000
    max_generated_nodes: int = 1_000_000
    log_every: int = 0
    action_names: tuple[str, ...] = MOVE_NAMES
    goal_cube: Cube = field(default_factory=Cube)

    def __post_init__(self) -> None:
        if self.path_cost_weight < 0.0:
            raise ValueError("path_cost_weight must be non-negative.")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        self.goal_key = self.goal_cube.state_key()

    def solve(self, start_cube: Cube) -> BatchWeightedAStarResult:
        start_cube = start_cube.copy()
        start_key = start_cube.state_key()
        start_h = 0.0 if start_key == self.goal_key else float(
            self.heuristic.predict([start_cube])[0]
        )
        start_node = SearchNode(start_cube, start_key, 0, start_h)

        open_heap: list[tuple[float, int, SearchNode]] = []
        open_best_g: dict[StateKey, int] = {start_key: 0}
        closed_best_g: dict[StateKey, int] = {}
        tie_breaker = 0
        heapq.heappush(
            open_heap,
            (self._priority(start_node), tie_breaker, start_node),
        )

        generated_nodes = 1
        expanded_nodes = 0
        iterations = 0
        started_at = time.perf_counter()

        if self.log_every > 0:
            print(
                "BWAS started: "
                f"lambda={self.path_cost_weight} batch_size={self.batch_size} "
                f"max_generated_nodes={self.max_generated_nodes}",
                flush=True,
            )

        while open_heap and generated_nodes <= self.max_generated_nodes:
            iterations += 1
            if self.log_every > 0 and iterations % self.log_every == 0:
                elapsed = time.perf_counter() - started_at
                print(
                    f"search_iter={iterations} "
                    f"generated={generated_nodes:,} "
                    f"expanded={expanded_nodes:,} "
                    f"open={len(open_heap):,} "
                    f"closed={len(closed_best_g):,} "
                    f"elapsed={format_duration(elapsed)}",
                    flush=True,
                )
            selected: list[SearchNode] = []

            while open_heap and len(selected) < self.batch_size:
                _, _, node = heapq.heappop(open_heap)
                if open_best_g.get(node.state_key) != node.g_cost:
                    continue
                if closed_best_g.get(node.state_key, np.iinfo(np.int32).max) <= node.g_cost:
                    continue
                if node.state_key == self.goal_key:
                    moves = reconstruct_path(node)
                    if self.log_every > 0:
                        elapsed = time.perf_counter() - started_at
                        print(
                            "BWAS solved: "
                            f"moves={len(moves)} generated={generated_nodes:,} "
                            f"expanded={expanded_nodes:,} "
                            f"iterations={iterations} elapsed={format_duration(elapsed)}",
                            flush=True,
                        )
                    return BatchWeightedAStarResult(
                        solved=True,
                        moves=moves,
                        path_cost=len(moves),
                        generated_nodes=generated_nodes,
                        expanded_nodes=expanded_nodes,
                        iterations=iterations,
                        final_cube=node.cube.copy(),
                    )
                selected.append(node)

            if not selected:
                continue

            child_cubes: list[Cube] = []
            child_records: list[tuple[SearchNode, str, StateKey, int]] = []

            for node in selected:
                closed_best_g[node.state_key] = node.g_cost
                expanded_nodes += 1

                for move in self.action_names:
                    child_cube = node.cube.turned(move)
                    child_key = child_cube.state_key()
                    child_g = node.g_cost + 1

                    if closed_best_g.get(child_key, np.iinfo(np.int32).max) <= child_g:
                        continue
                    if child_g < closed_best_g.get(child_key, np.iinfo(np.int32).max):
                        closed_best_g.pop(child_key, None)
                    if open_best_g.get(child_key, np.iinfo(np.int32).max) <= child_g:
                        continue

                    open_best_g[child_key] = child_g
                    child_cubes.append(child_cube)
                    child_records.append((node, move, child_key, child_g))

            if not child_records:
                continue

            child_h_values = self.heuristic.predict(child_cubes)
            for child_cube, child_h, (parent, move, child_key, child_g) in zip(
                child_cubes,
                child_h_values,
                child_records,
            ):
                if child_key == self.goal_key:
                    child_h = 0.0
                child_node = SearchNode(
                    cube=child_cube,
                    state_key=child_key,
                    g_cost=child_g,
                    h_cost=float(child_h),
                    parent=parent,
                    move=move,
                )
                tie_breaker += 1
                heapq.heappush(
                    open_heap,
                    (self._priority(child_node), tie_breaker, child_node),
                )
                generated_nodes += 1

        if self.log_every > 0:
            elapsed = time.perf_counter() - started_at
            print(
                "BWAS stopped without solution: "
                f"generated={generated_nodes:,} expanded={expanded_nodes:,} "
                f"iterations={iterations} elapsed={format_duration(elapsed)}",
                flush=True,
            )

        return BatchWeightedAStarResult(
            solved=False,
            moves=[],
            path_cost=-1,
            generated_nodes=generated_nodes,
            expanded_nodes=expanded_nodes,
            iterations=iterations,
            final_cube=start_cube,
        )

    def _priority(self, node: SearchNode) -> float:
        return self.path_cost_weight * node.g_cost + node.h_cost


def reconstruct_path(node: SearchNode) -> list[str]:
    moves: list[str] = []
    current: SearchNode | None = node
    while current is not None and current.move is not None:
        moves.append(current.move)
        current = current.parent
    moves.reverse()
    return moves


def cuda_memory_allocated_mb(device: Any) -> float:
    torch_module = require_torch()
    return float(torch_module.cuda.max_memory_allocated(device) / (1024 * 1024))


def format_duration(seconds: float) -> str:
    seconds = max(0.0, seconds)
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{seconds:.1f}s"


def save_checkpoint(path: str | Path, model: Any, config: DAVIConfig) -> None:
    torch_module = require_torch()
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "config": config,
    }
    torch_module.save(checkpoint, Path(path))


def torch_load_checkpoint(path: str | Path, device: Any) -> dict[str, Any]:
    torch_module = require_torch()
    try:
        return torch_module.load(Path(path), map_location=device, weights_only=False)
    except TypeError:
        return torch_module.load(Path(path), map_location=device)


def load_checkpoint(
    path: str | Path,
    *,
    paper_sized: bool = True,
    device: str | None = None,
) -> tuple[Any, DAVIConfig]:
    model = build_cost_to_go_network(paper_sized=paper_sized)
    selected_device = resolve_cuda_device(device)
    checkpoint = torch_load_checkpoint(path, selected_device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(selected_device)
    model.eval()
    return model, checkpoint["config"]


def latest_checkpoint_path(checkpoint_dir: str | Path) -> Path:
    return Path(checkpoint_dir) / "latest.pt"


def build_training_checkpoint(
    *,
    iteration: int,
    model: Any,
    target_model: Any,
    optimizer: Any,
    config: DAVIConfig,
    evaluation_config: EvaluationConfig,
    rng: np.random.Generator,
    eval_rng: np.random.Generator,
) -> dict[str, Any]:
    return {
        "iteration": iteration,
        "model_state_dict": model.state_dict(),
        "target_model_state_dict": target_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": config,
        "evaluation_config": evaluation_config,
        "rng_state": rng.bit_generator.state,
        "eval_rng_state": eval_rng.bit_generator.state,
    }


def save_training_checkpoint_file(path: str | Path, checkpoint: dict[str, Any]) -> Path:
    torch_module = require_torch()
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = checkpoint_path.with_suffix(".tmp")
    torch_module.save(checkpoint, tmp_path)
    tmp_path.replace(checkpoint_path)
    return checkpoint_path


def save_training_checkpoint(
    checkpoint_dir: str | Path,
    *,
    iteration: int,
    model: Any,
    target_model: Any,
    optimizer: Any,
    config: DAVIConfig,
    evaluation_config: EvaluationConfig,
    rng: np.random.Generator,
    eval_rng: np.random.Generator,
) -> Path:
    checkpoint_path = latest_checkpoint_path(checkpoint_dir)
    checkpoint = build_training_checkpoint(
        iteration=iteration,
        model=model,
        target_model=target_model,
        optimizer=optimizer,
        config=config,
        evaluation_config=evaluation_config,
        rng=rng,
        eval_rng=eval_rng,
    )
    save_training_checkpoint_file(checkpoint_path, checkpoint)
    print(
        f"checkpoint saved: path={checkpoint_path} iteration={iteration}",
        flush=True,
    )
    return checkpoint_path


def next_versioned_model_path(versioned_dir: str | Path, iteration: int) -> Path:
    directory = Path(versioned_dir)
    max_version = 0
    pattern = re.compile(r"model_v(\d+)_iter\d+\.pt$")
    for path in directory.glob("model_v*_iter*.pt"):
        match = pattern.match(path.name)
        if match is None:
            continue
        max_version = max(max_version, int(match.group(1)))
    return directory / f"model_v{max_version + 1:04d}_iter{iteration:06d}.pt"


def save_versioned_training_model(
    versioned_dir: str | Path,
    *,
    iteration: int,
    model: Any,
    target_model: Any,
    optimizer: Any,
    config: DAVIConfig,
    evaluation_config: EvaluationConfig,
    rng: np.random.Generator,
    eval_rng: np.random.Generator,
) -> Path:
    checkpoint_path = next_versioned_model_path(versioned_dir, iteration)
    checkpoint = build_training_checkpoint(
        iteration=iteration,
        model=model,
        target_model=target_model,
        optimizer=optimizer,
        config=config,
        evaluation_config=evaluation_config,
        rng=rng,
        eval_rng=eval_rng,
    )
    save_training_checkpoint_file(checkpoint_path, checkpoint)
    print(
        f"versioned model saved: path={checkpoint_path} iteration={iteration}",
        flush=True,
    )
    return checkpoint_path


def load_training_checkpoint(
    checkpoint_path: str | Path,
    *,
    model: Any,
    target_model: Any,
    optimizer: Any,
    device: Any,
    rng: np.random.Generator,
    eval_rng: np.random.Generator,
) -> int:
    checkpoint = torch_load_checkpoint(checkpoint_path, device)
    model.load_state_dict(checkpoint["model_state_dict"])
    target_state_dict = checkpoint.get(
        "target_model_state_dict",
        checkpoint["model_state_dict"],
    )
    target_model.load_state_dict(target_state_dict)
    target_model.eval()
    if "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if "rng_state" in checkpoint:
        rng.bit_generator.state = checkpoint["rng_state"]
    if "eval_rng_state" in checkpoint:
        eval_rng.bit_generator.state = checkpoint["eval_rng_state"]
    iteration = int(checkpoint.get("iteration", 0))
    print(
        f"checkpoint loaded: path={checkpoint_path} iteration={iteration}",
        flush=True,
    )
    return iteration


def sample_cubes_at_depth(
    *,
    depth: int,
    samples: int,
    rng: np.random.Generator,
) -> list[Cube]:
    cubes: list[Cube] = []
    for _ in range(samples):
        cube = Cube()
        cube.scramble(num_moves=depth, rng=rng, reset_first=False)
        cubes.append(cube)
    return cubes


def load_model_state_from_any_checkpoint(
    checkpoint_path: str | Path,
    *,
    paper_sized: bool,
    device: str | None,
) -> tuple[Any, dict[str, Any]]:
    selected_device = resolve_cuda_device(device)
    model = build_cost_to_go_network(paper_sized=paper_sized)
    checkpoint = torch_load_checkpoint(checkpoint_path, selected_device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(selected_device)
    model.eval()
    return model, checkpoint


def _cmd_evaluate(args: argparse.Namespace) -> None:
    model, checkpoint = load_model_state_from_any_checkpoint(
        args.checkpoint,
        paper_sized=not args.tiny,
        device=args.device,
    )
    rng = np.random.default_rng(args.seed)
    device = resolve_cuda_device(args.device)
    checkpoint_iteration = checkpoint.get("iteration", "unknown")
    heuristic = TorchCostToGoHeuristic(
        model,
        device=args.device,
        predict_batch_size=args.predict_batch_size,
    )

    print(
        "evaluation started: "
        f"checkpoint={args.checkpoint} iteration={checkpoint_iteration} "
        f"depths={','.join(str(depth) for depth in args.depths)} "
        f"samples={args.samples} search_samples={args.search_samples}",
        flush=True,
    )

    for depth in args.depths:
        started_at = time.perf_counter()
        cubes = sample_cubes_at_depth(depth=depth, samples=args.samples, rng=rng)
        encoded = cubes_to_one_hot_matrix(cubes)
        predictions = predict_encoded_with_model(
            model,
            encoded,
            device=device,
            batch_size=args.predict_batch_size,
        )
        require_torch().cuda.synchronize(device)

        parts = [
            f"eval depth={depth}",
            f"samples={len(cubes)}",
            f"avg_h={float(np.mean(predictions)):.3f}",
            f"std_h={float(np.std(predictions)):.3f}",
            f"min_h={float(np.min(predictions)):.3f}",
            f"max_h={float(np.max(predictions)):.3f}",
        ]

        if args.search_samples > 0:
            solver = BatchWeightedAStarSolver(
                heuristic=heuristic,
                path_cost_weight=args.search_path_cost_weight,
                batch_size=args.search_batch_size,
                max_generated_nodes=args.search_max_generated_nodes,
                log_every=args.search_log_every,
            )
            search_cubes = cubes[: args.search_samples]
            results = [solver.solve(cube) for cube in search_cubes]
            solved_results = [result for result in results if result.solved]
            if solved_results:
                avg_solution_len = float(
                    np.mean([result.path_cost for result in solved_results])
                )
            else:
                avg_solution_len = float("nan")
            parts.extend(
                [
                    f"solved={len(solved_results)}/{len(search_cubes)}",
                    f"avg_solution_len={avg_solution_len:.2f}",
                    f"avg_generated={float(np.mean([r.generated_nodes for r in results])):.0f}",
                    f"avg_expanded={float(np.mean([r.expanded_nodes for r in results])):.0f}",
                ]
            )

        parts.append(f"elapsed={format_duration(time.perf_counter() - started_at)}")
        print(" ".join(parts), flush=True)

    print("evaluation finished", flush=True)


def _cmd_train(args: argparse.Namespace) -> None:
    model = build_cost_to_go_network(paper_sized=not args.tiny)
    config = DAVIConfig(
        batch_size=args.batch_size,
        max_scramble_depth=args.max_scramble_depth,
        learning_rate=args.learning_rate,
        target_predict_batch_size=args.target_predict_batch_size,
        target_update_every=args.target_update_every,
        clamp_target_values=not args.no_clamp_target_values,
        progress_every_seconds=args.progress_every_seconds,
        device=args.device,
        seed=args.seed,
    )
    evaluation_config = EvaluationConfig(
        every=args.eval_every,
        depths=tuple(args.eval_depths),
        samples=args.eval_samples,
        predict_batch_size=args.eval_predict_batch_size,
        search_samples=args.eval_search_samples,
        search_batch_size=args.eval_search_batch_size,
        search_max_generated_nodes=args.eval_search_max_generated_nodes,
        search_path_cost_weight=args.eval_search_path_cost_weight,
        seed=args.eval_seed,
    )
    trainer = DeepApproximateValueIterationTrainer(
        model,
        config,
        evaluation_config=evaluation_config,
    )

    start_iteration = 0
    resume_path = args.resume
    if args.resume_latest:
        latest_path = latest_checkpoint_path(args.checkpoint_dir)
        if latest_path.exists():
            resume_path = latest_path
        else:
            print(
                f"checkpoint resume skipped: no checkpoint at {latest_path}",
                flush=True,
            )
    if resume_path is not None:
        start_iteration = load_training_checkpoint(
            resume_path,
            model=trainer.model,
            target_model=trainer.target_model,
            optimizer=trainer.optimizer,
            device=trainer.device,
            rng=trainer.rng,
            eval_rng=trainer.eval_rng,
        )

    final_iteration = start_iteration + args.iterations
    trainer.fit(
        final_iteration,
        log_every=args.log_every,
        start_iteration=start_iteration,
        checkpoint_every=args.checkpoint_every,
        checkpoint_dir=args.checkpoint_dir,
    )
    if args.save_versioned_model:
        save_versioned_training_model(
            args.versioned_model_dir,
            iteration=final_iteration,
            model=trainer.model,
            target_model=trainer.target_model,
            optimizer=trainer.optimizer,
            config=config,
            evaluation_config=evaluation_config,
            rng=trainer.rng,
            eval_rng=trainer.eval_rng,
        )
    if args.output is not None:
        save_checkpoint(args.output, model, config)


def _cmd_demo_search(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    cube = Cube()
    scramble = cube.scramble(args.scramble_depth, rng=rng, reset_first=False)
    heuristic = CudaZeroCostToGoHeuristic(device=args.device)
    solver = BatchWeightedAStarSolver(
        heuristic=heuristic,
        path_cost_weight=1.0,
        batch_size=args.batch_size,
        max_generated_nodes=args.max_generated_nodes,
        log_every=args.log_every,
    )
    result = solver.solve(cube)
    print(f"scramble: {' '.join(scramble)}")
    print(f"solved: {result.solved}")
    print(f"solution: {' '.join(result.moves)}")
    print(
        "generated_nodes="
        f"{result.generated_nodes} expanded_nodes={result.expanded_nodes}"
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="DeepCubeA reimplementation.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="Train the DAVI cost-to-go DNN.")
    train.add_argument(
        "--iterations",
        type=int,
        default=1000,
        help=(
            "Number of new training iterations to run. When resuming, this is "
            "added to the checkpoint iteration."
        ),
    )
    train.add_argument("--batch-size", type=int, default=10000)
    train.add_argument("--max-scramble-depth", type=int, default=30)
    train.add_argument("--learning-rate", type=float, default=1e-3)
    train.add_argument("--target-predict-batch-size", type=int, default=65536)
    train.add_argument(
        "--target-update-every",
        type=int,
        default=100,
        help=(
            "Copy the online model into the DAVI target model every N "
            "iterations. Set to 0 to keep the initial target model frozen."
        ),
    )
    train.add_argument(
        "--no-clamp-target-values",
        action="store_true",
        help=(
            "Allow negative target-network value predictions in DAVI targets. "
            "By default they are clamped to 0 because true costs are nonnegative."
        ),
    )
    train.add_argument(
        "--progress-every-seconds",
        type=float,
        default=30.0,
        help=(
            "Print intra-iteration progress at this interval. "
            "Set to 0 to disable."
        ),
    )
    train.add_argument("--device", default="cuda")
    train.add_argument("--seed", type=int, default=None)
    train.add_argument("--log-every", type=int, default=100)
    train.add_argument("--output", type=Path, default=None)
    train.add_argument(
        "--checkpoint-every",
        type=int,
        default=0,
        help=(
            "Save a rolling training checkpoint every N iterations. "
            "Set to 0 to disable."
        ),
    )
    train.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("checkpoints"),
        help="Directory containing the rolling latest.pt training checkpoint.",
    )
    train.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Resume training from a specific checkpoint file.",
    )
    train.add_argument(
        "--resume-latest",
        action="store_true",
        help="Resume from checkpoint-dir/latest.pt if it exists.",
    )
    train.add_argument(
        "--save-versioned-model",
        action="store_true",
        help=(
            "At the end of this training run, save a numbered full training "
            "checkpoint such as model_v0001_iter001000.pt."
        ),
    )
    train.add_argument(
        "--versioned-model-dir",
        type=Path,
        default=Path("model_versions"),
        help="Directory for numbered model snapshots saved at the end of a run.",
    )
    train.add_argument(
        "--eval-every",
        type=int,
        default=0,
        help="Run intermediate evaluation every N iterations. Set to 0 to disable.",
    )
    train.add_argument(
        "--eval-depths",
        type=int,
        nargs="+",
        default=[1, 2, 5, 10, 20, 30],
        help="Scramble depths to use for intermediate evaluation.",
    )
    train.add_argument(
        "--eval-samples",
        type=int,
        default=20,
        help="Number of cubes to sample per evaluation depth.",
    )
    train.add_argument(
        "--eval-predict-batch-size",
        type=int,
        default=65536,
        help="Batch size for evaluation heuristic predictions.",
    )
    train.add_argument(
        "--eval-search-samples",
        type=int,
        default=0,
        help=(
            "Number of sampled cubes per depth to solve with BWAS during "
            "evaluation. Set to 0 to skip solve-rate checks."
        ),
    )
    train.add_argument(
        "--eval-search-batch-size",
        type=int,
        default=1000,
        help="BWAS batch size for intermediate solve-rate checks.",
    )
    train.add_argument(
        "--eval-search-max-generated-nodes",
        type=int,
        default=100000,
        help="Generated-node cap for each intermediate BWAS solve.",
    )
    train.add_argument(
        "--eval-search-path-cost-weight",
        type=float,
        default=0.6,
        help="BWAS lambda/path-cost weight for intermediate solve checks.",
    )
    train.add_argument(
        "--eval-seed",
        type=int,
        default=None,
        help="Random seed for intermediate evaluation cube sampling.",
    )
    train.add_argument(
        "--tiny",
        action="store_true",
        help="Use a small network for smoke tests instead of the paper model.",
    )
    train.set_defaults(func=_cmd_train)

    demo = subparsers.add_parser(
        "demo-search",
        help="Run BWAS with a GPU-backed zero heuristic on a shallow scramble.",
    )
    demo.add_argument("--scramble-depth", type=int, default=2)
    demo.add_argument("--batch-size", type=int, default=128)
    demo.add_argument("--max-generated-nodes", type=int, default=50000)
    demo.add_argument("--device", default="cuda")
    demo.add_argument("--seed", type=int, default=0)
    demo.add_argument("--log-every", type=int, default=10)
    demo.set_defaults(func=_cmd_demo_search)

    evaluate = subparsers.add_parser(
        "evaluate",
        help="Evaluate a trained checkpoint across scramble depths.",
    )
    evaluate.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/latest.pt"),
        help="Checkpoint to evaluate.",
    )
    evaluate.add_argument(
        "--depths",
        type=int,
        nargs="+",
        default=[1, 2, 5, 10, 20, 30],
        help="Scramble depths to evaluate.",
    )
    evaluate.add_argument(
        "--samples",
        type=int,
        default=20,
        help="Number of cubes to sample per depth for heuristic evaluation.",
    )
    evaluate.add_argument(
        "--search-samples",
        type=int,
        default=1,
        help="Number of sampled cubes per depth to solve with BWAS.",
    )
    evaluate.add_argument(
        "--predict-batch-size",
        type=int,
        default=65536,
        help="Batch size for model predictions.",
    )
    evaluate.add_argument("--device", default="cuda")
    evaluate.add_argument("--seed", type=int, default=0)
    evaluate.add_argument(
        "--search-batch-size",
        type=int,
        default=1000,
        help="BWAS batch size.",
    )
    evaluate.add_argument(
        "--search-max-generated-nodes",
        type=int,
        default=100000,
        help="Generated-node cap per BWAS solve.",
    )
    evaluate.add_argument(
        "--search-path-cost-weight",
        type=float,
        default=0.6,
        help="BWAS lambda/path-cost weight.",
    )
    evaluate.add_argument(
        "--search-log-every",
        type=int,
        default=0,
        help="Print BWAS progress every N search iterations. Set to 0 to disable.",
    )
    evaluate.add_argument(
        "--tiny",
        action="store_true",
        help="Evaluate a checkpoint saved from --tiny model training.",
    )
    evaluate.set_defaults(func=_cmd_evaluate)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
