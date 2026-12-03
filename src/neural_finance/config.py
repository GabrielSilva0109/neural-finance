"""Caminhos do projeto, configs em configs/<mercado>/, segredos do .env e versão do código."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS = PROJECT_ROOT / "configs"


def read_env(name: str, path: Path | None = None) -> str | None:
    """Variável de ambiente ou, se não houver, linha NOME=valor do .env na raiz.

    O .env fica fora do git. O valor pode ser uma chave de API: nunca o imprima.
    """
    if os.environ.get(name):
        return os.environ[name]
    env = path or PROJECT_ROOT / ".env"
    if not env.exists():
        return None
    for raw in env.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip().removeprefix("export ").strip() == name:
            return value.strip().strip("\"'") or None
    return None


def git_version() -> str:
    """Commit atual, com '+mod' se houver mudança não salva em arquivo versionado."""

    def git(*args: str) -> str:
        out = subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True)
        return out.stdout.strip()

    try:
        head = git("rev-parse", "--short", "HEAD") or "?"
        return head + ("+mod" if git("status", "--porcelain", "--untracked-files=no") else "")
    except OSError:
        return "?"


def load_yaml(market: str, name: str) -> dict[str, Any]:
    """Ex.: load_yaml('b3', 'data') lê configs/b3/data.yaml."""
    path = CONFIGS / market / f"{name}.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def resolve(path: Path) -> Path:
    """Caminho relativo à raiz do projeto, se não for absoluto."""
    return path if path.is_absolute() else PROJECT_ROOT / path
