"""List the Docker images the CD workflow builds, as a JSON matrix for GitHub Actions.

Every Dockerfile in the repo becomes one GHCR image, so a new service only needs a Dockerfile:

    Dockerfile                -> ghcr.io/<owner>/<repo>             context: repo root
    docker/<name>.Dockerfile  -> ghcr.io/<owner>/<repo>-<name>      context: repo root
    <dir>/Dockerfile          -> ghcr.io/<owner>/<repo>-<dir>       context: <dir>/

(The contexts match docker compose: `context: .` + `dockerfile: docker/x.Dockerfile`, or `build: ./<dir>`.)
The API image is docker/api.Dockerfile, so it is published as ghcr.io/<owner>/<repo>-api.

Usage (inside GitHub Actions): python .github/scripts/docker_images.py >> "$GITHUB_OUTPUT"
Local check:                    GITHUB_REPOSITORY=owner/Repo python .github/scripts/docker_images.py
"""

import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "data", "results", "mlruns", "mlartifacts"}


def slug(text):
    """GHCR names must be lowercase: letters, digits, '.', '_' and '-'."""
    return re.sub(r"[^a-z0-9._-]+", "-", text.lower()).strip("-")


def find_images(root=ROOT, repository=None):
    repository = repository or os.environ.get("GITHUB_REPOSITORY", "owner/repo")
    base = slug(repository.split("/")[0]) + "/" + slug(repository.split("/")[1])
    images = []
    for path in sorted(root.rglob("*Dockerfile")):
        rel = path.relative_to(root)
        if SKIP_DIRS & set(rel.parts[:-1]):
            continue
        if rel.as_posix() == "Dockerfile":
            name, context = "app", "."
            image = base
        elif rel.parent.as_posix() == "docker" and rel.name.endswith(".Dockerfile"):
            name, context = slug(rel.name[: -len(".Dockerfile")]), "."
            image = f"{base}-{name}"
        elif rel.name == "Dockerfile":
            name, context = slug(rel.parent.as_posix().replace("/", "-")), rel.parent.as_posix()
            image = f"{base}-{name}"
        else:
            continue
        images.append({"name": name, "image": f"ghcr.io/{image}", "context": context, "file": rel.as_posix()})
    return images


if __name__ == "__main__":
    print("matrix=" + json.dumps(find_images()))
