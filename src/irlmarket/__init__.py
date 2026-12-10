"""irlmarket: inverse-reinforcement-learning models of market dynamics.

Layers (each usable on its own):

    data/         loaders, signal registry, aligned panel datasets
    models/       drift models: log_ou (baseline), gmr (Course 3 IRL), qed (Course 4)
    estimation/   structured covariances, profile likelihood, MLE with exact gradients
    analysis/     residual diagnostics, predictive metrics, Kramers default rates
    strategies/   drift-to-weights policies and a vectorised backtest
    pipeline      config-driven end-to-end run (see configs/ and experiments/)
"""

from .config import Config
from .data import PanelDataset, SignalSpec, Transitions, build_dataset, load_wide_csv
from .estimation import FitResult, evaluate, fit
from .models import MODELS, make_model

__version__ = "0.1.0"

__all__ = [
    "Config", "PanelDataset", "SignalSpec", "Transitions", "build_dataset", "load_wide_csv",
    "FitResult", "evaluate", "fit", "MODELS", "make_model",
]
