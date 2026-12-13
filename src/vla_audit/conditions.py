"""Episode lists for each pre-registered condition (PREREGISTRATION.md §4)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

N_TASKS = 10


@dataclass(frozen=True)
class Episode:
    condition: str
    init_task: int
    init_idx: int
    instruction: str
    instructed_task: int | None
    seed: int
    tag: str = ""  # e.g. paraphrase type or noise-seed id

    @property
    def key(self) -> str:
        return f"{self.condition}|{self.init_task}|{self.init_idx}|{self.instructed_task}|{self.tag}"


def episode_seed(init_task: int, init_idx: int, noise_id: int = 0) -> int:
    """Shared across conditions so (init_task, init_idx) episodes are exactly paired."""
    return 100_000 * noise_id + 1_000 * init_task + init_idx


def build(condition: str, languages: list[str], paraphrase_file: str | Path | None = None,
          n_init: int | None = None) -> list[Episode]:
    eps: list[Episode] = []
    if condition == "standard":  # C1
        n = n_init or 50
        for s in range(N_TASKS):
            for i in range(n):
                eps.append(Episode("standard", s, i, languages[s], s, episode_seed(s, i)))
    elif condition == "swap":  # C2
        n = n_init or 10
        for s in range(N_TASKS):
            for t in range(N_TASKS):
                if t == s:
                    continue
                for i in range(n):
                    eps.append(Episode("swap", s, i, languages[t], t, episode_seed(s, i)))
    elif condition == "empty":  # C3
        n = n_init or 50
        for s in range(N_TASKS):
            for i in range(n):
                eps.append(Episode("empty", s, i, "", None, episode_seed(s, i)))
    elif condition == "paraphrase":  # C4
        n = n_init or 10
        para = yaml.safe_load(Path(paraphrase_file).read_text())
        if not para.get("verified"):
            raise RuntimeError("Paraphrases must be hand-verified (set verified: true) before C4 runs.")
        for s in range(N_TASKS):
            for j, p in enumerate(para["tasks"][s]["paraphrases"]):
                for i in range(n):
                    eps.append(Episode("paraphrase", s, i, p["text"], s, episode_seed(s, i),
                                       tag=f"{p['type']}#{j}"))
    elif condition == "noise":  # C5
        n = n_init or 5
        for s in range(N_TASKS):
            for i in range(n):
                for noise_id in (1, 2, 3):
                    eps.append(Episode("noise", s, i, languages[s], s, episode_seed(s, i, noise_id),
                                       tag=f"noise{noise_id}"))
    else:
        raise ValueError(f"unknown condition {condition!r}")
    return eps
