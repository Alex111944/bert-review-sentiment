"""Explicit configuration with root-relative paths and no import-time writes."""

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    root: Path
    raw_dir: Path
    processed_dir: Path
    model_dir: Path
    log_dir: Path
    seed: int
    log_level: str


def load_settings(root: Path = PROJECT_ROOT) -> Settings:
    """Priority: process environment > .env > configs/default.toml.

    .env supports literal KEY=VALUE lines and paired quotes only; no variable
    expansion, shell evaluation, export prefix or inline comments.
    """
    root = root.resolve()
    with (root / "configs/default.toml").open("rb") as stream:
        config = tomllib.load(stream)
    local = {}
    env_file = root / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            key, separator, value = line.partition("=")
            if not separator or not key.strip().startswith("REVIEW_RISK_"):
                raise ValueError("Invalid .env line; expected REVIEW_RISK_KEY=VALUE")
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            local[key.strip()] = value

    def setting(name, default):
        key = "REVIEW_RISK_" + name.upper()
        return os.environ.get(key, local.get(key, default))

    paths = {}
    for name, default in config["paths"].items():
        value = str(setting(name, default)).strip()
        if not value:
            raise ValueError(f"Empty path: {name}")
        paths[name] = (root / value).resolve()
    if paths["raw_dir"] == paths["processed_dir"] or paths["raw_dir"] in paths["processed_dir"].parents:
        raise ValueError("processed_dir must be outside raw_dir")
    seed = int(setting("seed", config["runtime"]["seed"]))
    if not 0 <= seed < 2**32:
        raise ValueError("seed must be in [0, 2**32)")
    level = str(setting("log_level", config["runtime"]["log_level"])).upper()
    if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        raise ValueError("Invalid log level")
    return Settings(root=root, **paths, seed=seed, log_level=level)
