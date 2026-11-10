from dataclasses import dataclass
from itertools import combinations
import numpy as np

Component = int
State = frozenset[Component]   # set of currently working components


@dataclass(frozen=True)
class PhaseStructure:
    name: str
    path_sets: tuple[frozenset[Component], ...]

    def works(self, state: State) -> bool:
        return any(path <= state for path in self.path_sets)

    def fail_states(self, all_states: tuple[State, ...]) -> tuple[State, ...]:
        return tuple(s for s in all_states if not self.works(s))

    def working_states(self, all_states: tuple[State, ...]) -> tuple[State, ...]:
        return tuple(s for s in all_states if self.works(s))


def all_binary_states(k: int) -> tuple[State, ...]:
    comps = range(1, k + 1)
    states = []
    for r in range(k, -1, -1):
        for c in combinations(comps, r):
            states.append(frozenset(c))
    return tuple(states)

phases = [
    PhaseStructure("phase_1", (frozenset({1, 2}), frozenset({1, 3}))),
    PhaseStructure("phase_2", (frozenset({1, 2}), frozenset({3}))),
    PhaseStructure("phase_3", (frozenset({1, 2, 3}),)),
]

states = all_binary_states(k=3)

for p in phases:
    print(p.name)
    print("working:", [sorted(s) for s in p.working_states(states)])
    print("fail:", [sorted(s) for s in p.fail_states(states)])



lam = np.array([0.1, 0.2, 0.3], dtype=float)
mu  = np.array([0.2, 0.3, 0.4], dtype=float)

