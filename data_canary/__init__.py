"""Data Canary: validate a proposed data change on a slice before it ships."""
from .gate import evaluate, decide, run_checks, GateDecision
from .sprt import BernoulliSPRT, fixed_horizon_n

__all__ = ["evaluate", "decide", "run_checks", "GateDecision",
           "BernoulliSPRT", "fixed_horizon_n"]
