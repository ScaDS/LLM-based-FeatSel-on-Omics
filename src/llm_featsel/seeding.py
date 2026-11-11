"""
Deterministic seeds for phase 2b.

Every random decision (CV folds, classifier random_state, random-baseline gene
draws) uses a seed derived from the run seed plus the identity of the task, so
results do not depend on processing order or on parallelisation. The seed is
passed explicitly (no global state) because tasks run in worker processes.

Phase 1 (LLM sampling) is not seedable.
"""

import hashlib
from typing import Optional


def derive_seed(seed: Optional[int], *keys) -> Optional[int]:
    """32-bit seed from the run seed and task keys; None if seed is None (unseeded)."""
    if seed is None:
        return None
    text = "|".join(str(k) for k in (int(seed), *keys))
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big")
