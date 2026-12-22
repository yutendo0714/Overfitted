"""Experiment configs: YAML files with optional `_base_` inheritance plus dotlist CLI overrides.

    cfg = load_config("configs/foo.yaml", ["train.steps=500", "data.image_set=kodak"])

A config may name one or more base files (paths relative to itself) in `_base_`; bases are merged
first, in order, and the file's own keys override them.
"""

from collections.abc import Sequence
from pathlib import Path

from omegaconf import DictConfig, OmegaConf


def load_config(path: str | Path, overrides: Sequence[str] | None = None) -> DictConfig:
    cfg = _load_with_bases(Path(path).resolve())
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    OmegaConf.resolve(cfg)
    return cfg


def _load_with_bases(path: Path) -> DictConfig:
    cfg = OmegaConf.load(path)
    bases = cfg.pop("_base_", None)
    if bases is None:
        return cfg
    if isinstance(bases, str):
        bases = [bases]
    merged = OmegaConf.create()
    for base in bases:
        merged = OmegaConf.merge(merged, _load_with_bases((path.parent / base).resolve()))
    return OmegaConf.merge(merged, cfg)
