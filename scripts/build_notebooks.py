#!/usr/bin/env python3
"""Build Colab and Kaggle notebooks from the AReno notebook sources."""

from __future__ import annotations

import argparse
import base64
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECIPES_DIR = ROOT / "recipes"
NEWS_HEADING = "### What's New"
INSTALL_HEADING = "### Installation"

PLATFORMS = {
    "colab": ("", "In Colab, select an NVIDIA GPU runtime before running the setup cell."),
    "kaggle": ("Kaggle-", "In Kaggle's notebook settings, enable a GPU accelerator and Internet access."),
}

SETUP = """import os
import subprocess
import sys
from pathlib import Path
from sysconfig import get_path

INSTALL_ARENO = True
working_dir = Path.cwd()
REPO_ROOT = next(
    (
        path
        for path in (working_dir, working_dir.parent, working_dir / "AReno")
        if (path / "areno/cli/main.py").is_file()
    ),
    working_dir / "AReno",
)
if not (REPO_ROOT / "areno/cli/main.py").is_file():
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/inclusionAI/AReno.git", str(REPO_ROOT)],
        check=True,
    )

if INSTALL_ARENO:
    subprocess.run(
        ["bash", "scripts/install.sh", "--notebook"],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHON": sys.executable},
        check=True,
    )

os.chdir(REPO_ROOT)
os.environ["PATH"] = os.pathsep.join([get_path("scripts"), os.environ.get("PATH", "")])
areno_cli = [sys.executable, "-m", "areno.cli.main"]
subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, check=True)
subprocess.run([*areno_cli, "env", "--json"], cwd=REPO_ROOT, check=True)
subprocess.run([*areno_cli, "check"], cwd=REPO_ROOT, check=True)"""


def placeholder_index(cells: list[dict], heading: str, cell_type: str, text: str) -> int:
    headings = [
        index
        for index, cell in enumerate(cells)
        if cell["cell_type"] == "markdown" and "".join(cell["source"]).strip() == heading
    ]
    if len(headings) != 1:
        raise ValueError(f"Expected one {heading} heading")
    index = headings[0] + 1
    if index >= len(cells) or cells[index]["cell_type"] != cell_type or "".join(cells[index]["source"]).strip() != text:
        raise ValueError(f"Expected a {cell_type} cell containing {text!r} immediately after {heading}")
    return index


def read_announcement(path: Path) -> str:
    """Embed announcement images so hosted notebooks can load them directly."""

    def embed_image(match: re.Match[str]) -> str:
        image = (path.parent / match[2]).read_bytes()
        encoded = base64.b64encode(image).decode("ascii")
        return f'{match[1]}data:image/png;base64,{encoded}"'

    markdown = path.read_text(encoding="utf-8").strip()
    return re.sub(r'(<img\b[^>]*?\s+src=")(assets/[\w.-]+\.png)"', embed_image, markdown)


def render_notebook(notebook: dict, *, platform: str, whats_new: str, general_announcement: str) -> dict:
    """Fill the common sections and preserve the tutorial cells."""
    _, runtime = PLATFORMS[platform]
    install = f"{INSTALL_HEADING}\n\n{runtime}"
    cells = [dict(cell) for cell in notebook["cells"]]
    news_index = placeholder_index(cells, NEWS_HEADING, "markdown", "Placeholder")
    install_index = placeholder_index(cells, INSTALL_HEADING, "code", "# Placeholder")
    cells[news_index - 1]["source"] = f"{NEWS_HEADING}\n\n{whats_new}".rstrip().splitlines(keepends=True)
    cells[install_index - 1]["source"] = install.splitlines(keepends=True)
    cells[install_index].update(id="areno-install", source=SETUP.splitlines(keepends=True))
    del cells[news_index]
    cells.insert(
        0,
        {
            "cell_type": "markdown",
            "id": "areno-general-announcement",
            "metadata": {},
            "source": general_announcement.splitlines(keepends=True),
        },
    )
    for cell in cells:
        if cell["cell_type"] == "code":
            cell.update(execution_count=None, outputs=[])
    ids = [cell["id"] for cell in cells if "id" in cell]
    if len(ids) != len(set(ids)):
        raise ValueError("Notebook cell IDs must be unique")
    return {**notebook, "cells": cells, "metadata": {**notebook["metadata"], "accelerator": "GPU"}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=("all", *PLATFORMS), default="all")
    parser.add_argument(
        "--whats-new",
        type=Path,
        default=RECIPES_DIR / "new_announcement.md",
        help="Override the shared What's New text from recipes/new_announcement.md.",
    )
    args = parser.parse_args()
    try:
        news = read_announcement(args.whats_new)
        general_announcement = (RECIPES_DIR / "general_announcement.md").read_text(encoding="utf-8")
    except OSError as exc:
        parser.error(str(exc))
    platforms = PLATFORMS if args.platform == "all" else (args.platform,)
    source_dir = RECIPES_DIR / "original"
    output_dir = RECIPES_DIR / "notebook"
    outputs = {}
    for path in sorted(source_dir.glob("*.ipynb")):
        source = json.loads(path.read_text(encoding="utf-8"))
        for platform in platforms:
            prefix, _ = PLATFORMS[platform]
            output = output_dir / (prefix + path.name)
            if output in outputs:
                parser.error(f"More than one source produces {output.relative_to(ROOT)}")
            try:
                outputs[output] = render_notebook(
                    source,
                    platform=platform,
                    whats_new=news,
                    general_announcement=general_announcement,
                )
            except ValueError as exc:
                parser.error(f"{path.relative_to(ROOT)}: {exc}")
    if not outputs:
        parser.error(f"No notebook sources found in {source_dir.relative_to(ROOT)}/")
    output_dir.mkdir(exist_ok=True)
    for path, notebook in outputs.items():
        path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
