"""Island optimization and standalone GA, PSO and DE for two variables."""

import numpy as np


MAX_NFE = 10_000


class _Search:
    """Count target evaluations and keep the best result across all islands."""

    def __init__(self, objective, budget):
        self.objective = objective
        self.budget = budget
        self.history = []
        self.trajectory = []
        self.best_value = float("inf")

    @property
    def nfe(self):
        return len(self.history)

    def evaluate(self, positions):
        if self.nfe + len(positions) > self.budget:
            raise RuntimeError("Evaluation budget exhausted")

        values = np.empty(len(positions))
        for index, position in enumerate(positions):
            value = float(self.objective(position))
            if not np.isfinite(value):
                raise ValueError("The objective must return a finite number")
            values[index] = value
            if value < self.best_value:
                self.best_value = value
                self.trajectory.append(position.copy())
            self.history.append(self.best_value)
        return values


class _Population:
    def __init__(self, search, lower, upper, rng, population_size, quota):
        self.search = search
        self.lower = lower
        self.upper = upper
        self.rng = rng
        self.quota = quota
        self.positions = rng.uniform(lower, upper, size=(min(population_size, quota), 2))
        self.values = search.evaluate(self.positions)
        self.remaining = quota - len(self.positions)

    def best(self):
        index = int(np.argmin(self.values))
        return self.positions[index].copy(), float(self.values[index])

    def receive(self, position, value):
        return self._replace_worst(position, value, self.values)

    def _replace_worst(self, position, value, scores):
        worst = int(np.argmax(scores))
        is_present = np.any(np.all(self.positions == position, axis=1))
        if value >= scores[worst] or is_present:
            return None
        self.positions[worst] = position
        self.values[worst] = value
        return worst


class _GeneticAlgorithm(_Population):
    TOURNAMENT_SIZE = 3
    BLEND_ALPHA = 0.25
    MUTATION_PROBABILITY = 0.35
    INITIAL_MUTATION_SCALE = 0.10
    FINAL_MUTATION_SCALE = 0.0001

    def step(self, count):
        size = len(self.positions)
        tournaments = self.rng.integers(size, size=(count, 2, self.TOURNAMENT_SIZE))
        winners = np.argmin(self.values[tournaments], axis=2, keepdims=True)
        parent_indices = np.take_along_axis(tournaments, winners, axis=2)[..., 0]
        first = self.positions[parent_indices[:, 0]]
        second = self.positions[parent_indices[:, 1]]
        blend = self.rng.uniform(-self.BLEND_ALPHA, 1 + self.BLEND_ALPHA, size=first.shape)
        children = first + blend * (second - first)

        # Shrink mutations with the fraction of the island budget already spent.
        progress = 1 - self.remaining / self.quota
        scale = self.INITIAL_MUTATION_SCALE * (
            self.FINAL_MUTATION_SCALE / self.INITIAL_MUTATION_SCALE
        ) ** progress
        mutation_mask = self.rng.random(children.shape) < self.MUTATION_PROBABILITY
        noise = self.rng.normal(0, scale * (self.upper - self.lower), size=children.shape)
        children = np.clip(children + mutation_mask * noise, self.lower, self.upper)
        child_values = self.search.evaluate(children)

        positions = np.concatenate((self.positions, children))
        values = np.concatenate((self.values, child_values))
        survivors = np.argsort(values, kind="stable")[:size]
        self.positions = positions[survivors]
        self.values = values[survivors]


class _ParticleSwarm(_Population):
    INERTIA = 0.729
    COGNITIVE_WEIGHT = 1.49445
    SOCIAL_WEIGHT = 1.49445
    VELOCITY_LIMIT = 0.20

    def __init__(self, search, lower, upper, rng, population_size, quota):
        super().__init__(search, lower, upper, rng, population_size, quota)
        self.max_velocity = self.VELOCITY_LIMIT * (upper - lower)
        self.velocities = rng.uniform(
            -self.max_velocity, self.max_velocity, size=self.positions.shape
        )
        self.personal_positions = self.positions.copy()
        self.personal_values = self.values.copy()

    def best(self):
        index = int(np.argmin(self.personal_values))
        return self.personal_positions[index].copy(), float(self.personal_values[index])

    def step(self, count):
        leader, _ = self.best()
        positions = self.positions[:count]
        cognitive = self.rng.random(positions.shape) * (self.personal_positions[:count] - positions)
        social = self.rng.random(positions.shape) * (leader - positions)
        velocities = (
            self.INERTIA * self.velocities[:count]
            + self.COGNITIVE_WEIGHT * cognitive
            + self.SOCIAL_WEIGHT * social
        )
        velocities = np.clip(velocities, -self.max_velocity, self.max_velocity)
        proposed = positions + velocities
        positions = np.clip(proposed, self.lower, self.upper)
        values = self.search.evaluate(positions)

        self.velocities[:count] = np.where(proposed == positions, velocities, 0)
        self.positions[:count] = positions
        self.values[:count] = values
        improved = np.flatnonzero(values < self.personal_values[:count])
        self.personal_positions[improved] = positions[improved]
        self.personal_values[improved] = values[improved]

    def receive(self, position, value):
        # Rank recipients by personal records so migration preserves the swarm record.
        index = self._replace_worst(position, value, self.personal_values)
        if index is not None:
            self.velocities[index] = 0
            self.personal_positions[index] = position
            self.personal_values[index] = value
        return index


class _DifferentialEvolution(_Population):
    DIFFERENTIAL_WEIGHT = 0.8
    CROSSOVER_PROBABILITY = 0.9

    def step(self, count):
        trials = self.positions[:count].copy()
        for index, trial in enumerate(trials):
            # Draw from the population with the current target removed.
            donors = self.rng.choice(len(self.positions) - 1, size=3, replace=False)
            donors += donors >= index
            base, first, second = self.positions[donors]
            mutant = base + self.DIFFERENTIAL_WEIGHT * (first - second)
            mask = self.rng.random(2) < self.CROSSOVER_PROBABILITY
            mask[self.rng.integers(2)] = True
            trial[mask] = mutant[mask]

        trials = np.clip(trials, self.lower, self.upper)
        values = self.search.evaluate(trials)
        accepted = np.flatnonzero(values <= self.values[:count])
        self.positions[accepted] = trials[accepted]
        self.values[accepted] = values[accepted]


_METHODS = (_GeneticAlgorithm, _ParticleSwarm, _DifferentialEvolution)


def _run(f, bounds, max_nfe, seed, constraints, method_indices, *, population_size=24, k=5):
    if constraints is not None and len(constraints):
        raise ValueError("Variant 20 supports box bounds only")
    limits = np.asarray(bounds, dtype=float)
    if limits.shape != (2, 2) or not np.all(np.isfinite(limits)):
        raise ValueError("bounds must contain two finite (lower, upper) pairs")
    lower, upper = limits.T
    if np.any(lower >= upper):
        raise ValueError("Each lower bound must be smaller than its upper bound")
    for name, value, minimum in (
        ("max_nfe", max_nfe, 1), ("population_size", population_size, 4), ("k", k, 1)
    ):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")

    budget = min(max_nfe, MAX_NFE)
    search = _Search(f, budget)
    quota, extra = divmod(budget, len(method_indices))
    seeds = np.random.SeedSequence(seed).spawn(len(_METHODS))
    islands = []
    for offset, method_index in enumerate(method_indices):
        island_quota = quota + int(offset < extra)
        if island_quota:
            islands.append(_METHODS[method_index](
                search, lower, upper, np.random.default_rng(seeds[method_index]),
                population_size, island_quota,
            ))

    switches = []
    round_number = 0
    while search.nfe < budget:
        full_round = all(island.remaining >= population_size for island in islands)
        for island in islands:
            count = min(population_size, island.remaining)
            if count:
                island.step(count)
                island.remaining -= count

        round_number += 1
        if len(islands) > 1 and full_round and round_number % k == 0:
            # Capture all senders before updating any recipient.
            migrants = [island.best() for island in islands]
            for index, migrant in enumerate(migrants):
                recipient = islands[(index + 1) % len(islands)]
                recipient.receive(*migrant)
            switches.append(search.nfe)

    return {
        "x": search.trajectory[-1].copy(),
        "f": search.best_value,
        "nfe": search.nfe,
        "history": search.history,
        "switches": switches,
        "trajectory": np.asarray(search.trajectory),
    }


def optimize(f, bounds, max_nfe=10000, seed=None, constraints=None, **params):
    """Minimize f with three islands and cyclic migration every k full rounds.

    Pass f as a callable accepting a NumPy vector of shape (2,), and bounds
    as two (lower, upper) pairs. Optional parameters are population_size
    (24) and k (5). The total budget is capped at 10,000 calls.

    The result includes the best x and f, the actual nfe, the running best
    after each call, migration NFE marks and the best-position trajectory.
    """
    return _run(f, bounds, max_nfe, seed, constraints, (0, 1, 2), **params)


def optimize_ga(f, bounds, max_nfe=10000, seed=None, *, population_size=24):
    """Run the genetic algorithm with the full evaluation budget."""
    return _run(f, bounds, max_nfe, seed, None, (0,), population_size=population_size)


def optimize_pso(f, bounds, max_nfe=10000, seed=None, *, population_size=24):
    """Run particle swarm optimization with the full evaluation budget."""
    return _run(f, bounds, max_nfe, seed, None, (1,), population_size=population_size)


def optimize_de(f, bounds, max_nfe=10000, seed=None, *, population_size=24):
    """Run DE/rand/1/bin with the full evaluation budget."""
    return _run(f, bounds, max_nfe, seed, None, (2,), population_size=population_size)
