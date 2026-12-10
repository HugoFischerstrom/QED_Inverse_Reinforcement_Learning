"""Model registry. To add a model, subclass ``DriftModel`` (or ``PotentialModel``) and add it to ``MODELS``."""

from typing import Sequence

from .base import DriftModel, PotentialModel
from .log_ou import LogOUModel
from .qed import GMRModel, QEDModel

MODELS: dict[str, type[DriftModel]] = {m.name: m for m in (LogOUModel, GMRModel, QEDModel)}


def make_model(name: str, signal_names: Sequence[str] = ()) -> DriftModel:
    try:
        return MODELS[name](signal_names)
    except KeyError:
        raise ValueError(f"Unknown model {name!r}; choose from {sorted(MODELS)}") from None


__all__ = ["DriftModel", "PotentialModel", "LogOUModel", "GMRModel", "QEDModel", "MODELS", "make_model"]
