"""Helpers for running this project smoothly on Google Colab or local machines."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

DEFAULT_REPO_URL = "https://github.com/yummyrocks/bullying-comments-detection.git"
DEFAULT_COLAB_REPO_DIR = Path("/content/bullying-comments-detection")


def is_colab() -> bool:
    """Return True when executing inside a Google Colab runtime."""
    return "google.colab" in sys.modules or bool(os.environ.get("COLAB_RELEASE_TAG"))


def is_rocm_host() -> bool:
    """Return True when running on a local Linux host with an AMD ROCm device."""
    return not is_colab() and Path("/dev/kfd").exists()


def setup_colab_env(
    repo_url: str = DEFAULT_REPO_URL,
    repo_dir: str | Path = DEFAULT_COLAB_REPO_DIR,
    workdir_subpath: str | Path = "src",
    use_google_drive: bool = False,
    drive_mount_point: str = "/content/drive",
    install_deps: bool = True,
) -> Path:
    """Bootstrap the repository, Python path, and working directory on Google Colab.

    Safe to call locally too: when not on Colab, it simply returns the detected repo root.
    """
    if not is_colab():
        cwd = Path.cwd()
        for candidate in (cwd, *cwd.parents):
            if (candidate / "src" / "ig_comment.csv").is_file():
                return candidate
        return cwd

    if use_google_drive:
        from google.colab import drive  # type: ignore[import-not-found]

        drive.mount(drive_mount_point, force_remount=False)

    repo_path = Path(repo_dir)
    if not (repo_path / "src" / "ig_comment.csv").is_file():
        if not repo_path.exists():
            subprocess.run(["git", "clone", repo_url, str(repo_path)], check=True)
        else:
            subprocess.run(["git", "-C", str(repo_path), "pull", "--ff-only"], check=False)

    src_path = repo_path / "src"
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))

    if install_deps:
        req_file = repo_path / "requirements-colab.txt"
        if req_file.is_file():
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "-r", str(req_file)],
                check=True,
            )

    target_dir = repo_path / workdir_subpath if workdir_subpath else repo_path
    if target_dir.is_dir():
        os.chdir(target_dir)

    return repo_path
