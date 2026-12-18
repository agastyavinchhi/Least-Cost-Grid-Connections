"""Shared helpers: config loading, paths, logging, multiplier lookups."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "costs.yaml"

BLOCKED = "blocked"


@dataclass(frozen=True)
class Paths:
    root: Path = ROOT

    @property
    def raw(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def processed(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def outputs(self) -> Path:
        return self.root / "outputs"

    @property
    def figures(self) -> Path:
        return self.root / "outputs" / "figures"

    @property
    def sources_md(self) -> Path:
        return self.root / "data" / "SOURCES.md"

    def ensure(self) -> "Paths":
        for p in (self.raw, self.processed, self.outputs, self.figures):
            p.mkdir(parents=True, exist_ok=True)
        return self


PATHS = Paths()


def load_config(path: Path | None = None) -> dict:
    with open(path or CONFIG_PATH) as f:
        return yaml.safe_load(f)


def val(entry):
    """Return the value of a config entry that may be {value:..., source:...}."""
    if isinstance(entry, dict) and "value" in entry:
        return entry["value"]
    return entry


def get_logger(name: str) -> logging.Logger:
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
            datefmt="%H:%M:%S",
        )
    return logging.getLogger(name)


def base_cost_per_m(cfg: dict) -> float:
    return float(val(cfg["cost"]["base_cost_per_mile"])) / 1609.344
