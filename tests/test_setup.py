"""Phase 0 setup verification tests for CompareBite."""

import importlib
from pathlib import Path
import chromadb


REQUIRED_FOLDERS = [
    "docs",
    "data/raw",
    "data/processed",
    "chroma_db",
    "src",
    "tests",
]

REQUIRED_PACKAGES = [
    "streamlit",
    "pandas",
    "numpy",
    "fastembed",
    "chromadb",
    "groq",
    "dotenv",
    "huggingface_hub",
    "pytest",
]


def test_required_folders_exist() -> None:
    for folder in REQUIRED_FOLDERS:
        assert Path(folder).is_dir(), f"Missing folder: {folder}"


def test_env_example_exists() -> None:
    assert Path(".env.example").is_file()


def test_required_packages_import() -> None:
    for pkg in REQUIRED_PACKAGES:
        importlib.import_module(pkg)


def test_chromadb_temp_collection() -> None:
    client = chromadb.EphemeralClient()
    collection = client.get_or_create_collection("phase0_smoke_test")
    collection.add(ids=["1"], documents=["CompareBite smoke test"])
    assert collection.count() == 1
