"""Cargador centralizado de configuraciones YAML del proyecto."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = PROJECT_ROOT / "configs"


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Carga un archivo YAML de forma segura y valida que sea un diccionario."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Archivo de configuración no encontrado: {file_path}")
    with file_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"El archivo YAML debe contener un mapeo raíz: {file_path}")
    return data


def load_classes_config(path: str | Path | None = None) -> dict[str, Any]:
    """Carga configs/classes.yaml (Matriz de clases visuales - Anexo C)."""
    return load_yaml(path or CONFIGS_DIR / "classes.yaml")


def load_access_rules_config(path: str | Path | None = None) -> dict[str, Any]:
    """Carga configs/access_rules.yaml (Reglas por punto de acceso - OE2)."""
    return load_yaml(path or CONFIGS_DIR / "access_rules.yaml")


def load_train_config(path: str | Path | None = None) -> dict[str, Any]:
    """Carga configs/train_config.yaml (Hiperparámetros experimentales - OE2)."""
    return load_yaml(path or CONFIGS_DIR / "train_config.yaml")


def load_eval_config(path: str | Path | None = None) -> dict[str, Any]:
    """Carga configs/eval_config.yaml (Criterios de evaluación técnica/operativa - OE3)."""
    return load_yaml(path or CONFIGS_DIR / "eval_config.yaml")
