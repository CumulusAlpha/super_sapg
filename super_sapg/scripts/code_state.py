"""Save the Git revision and local changes used by a training run."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from typing import Optional, Union
import warnings


def store_code_state(
    log_dir: Union[str, Path], repo_path: Optional[Union[str, Path]] = None,
) -> Optional[Path]:
    """Save a run-local Git snapshot and retain it if the run directory is reused."""
    destination = Path(log_dir).resolve() / "git"
    if destination.exists():
        return destination

    source = Path(repo_path).resolve() if repo_path is not None else Path(__file__).resolve().parent
    if source.is_file():
        source = source.parent

    def git(*args: str, cwd: Path = source) -> bytes:
        return subprocess.run(
            ["git", "--no-optional-locks", *args], cwd=cwd, check=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60,
        ).stdout

    try:
        root = Path(os.fsdecode(git("rev-parse", "--show-toplevel").rstrip(b"\n")))
        commit = git("rev-parse", "HEAD", cwd=root).decode().strip()
        branch = git("rev-parse", "--abbrev-ref", "HEAD", cwd=root).decode().strip()
        status = git("status", "--porcelain=v1", "--untracked-files=all", cwd=root)
        patch = git(
            "diff", "--binary", "--full-index", "--no-ext-diff", "--no-textconv",
            "--src-prefix=a/", "--dst-prefix=b/", commit, "--", cwd=root,
        )
        untracked = [
            os.fsdecode(name)
            for name in git("ls-files", "--others", "--exclude-standard", "-z", cwd=root).split(b"\0")
            if name and destination.parent not in (root / os.fsdecode(name)).parents
        ]
        metadata = {
            "commit": commit,
            "branch": branch,
            "repository": str(root),
            "captured_at": datetime.now(timezone.utc).isoformat(),
            "command": sys.argv,
            "python": sys.version,
            "untracked_files": untracked,
            "submodules": git("submodule", "status", "--recursive", cwd=root).decode(errors="replace"),
        }

        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".git-state-", dir=destination.parent) as temporary:
            snapshot = Path(temporary) / "git"
            snapshot.mkdir()
            (snapshot / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            (snapshot / "status.txt").write_bytes(status)
            (snapshot / "tracked.patch").write_bytes(patch)
            with tarfile.open(snapshot / "untracked.tar.gz", "w:gz", dereference=False) as archive:
                for name in untracked:
                    archive.add(root / name, arcname=name, recursive=False)
            (snapshot / "README.txt").write_text(
                "Restore in a separate checkout of the original repository.\n\n"
                f"  git checkout --detach {commit}\n"
                "  git apply /absolute/path/to/this/git/tracked.patch  # skip if empty\n"
                "  tar -xzf /absolute/path/to/this/git/untracked.tar.gz -C .\n\n"
                "The patch combines staged and unstaged changes relative to the recorded commit.\n"
                "Keep access to the base commit. The archive excludes Git-ignored files.\n"
                "The metadata records submodule revisions. Restore submodule edits separately.\n",
                encoding="utf-8",
            )
            try:
                snapshot.rename(destination)
            except OSError:
                if destination.is_dir():
                    return destination
                raise
        print(f"Saved Git code state to {destination}", flush=True)
        return destination
    except (OSError, subprocess.SubprocessError, tarfile.TarError) as error:
        warnings.warn(f"Could not save Git code state: {error}", RuntimeWarning, stacklevel=2)
        return None
