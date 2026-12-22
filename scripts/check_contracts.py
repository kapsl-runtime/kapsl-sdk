#!/usr/bin/env python3
"""Check that the crates in crates/contracts depend only on other contracts.

The contracts are what other programs build against: packs, adapters, the
engine. A contract that depended on a building block would tie all of them
to that block's version as well. Dev-dependencies do not count, because they
are not part of what a crate ships.

Run from anywhere in the repository: python3 scripts/check_contracts.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path, PurePath

ROOT = Path(__file__).resolve().parent.parent
CONTRACTS = PurePath("crates", "contracts")


def is_contract(package: dict, workspace_root: PurePath) -> bool:
    relative = PurePath(package["manifest_path"]).relative_to(workspace_root)
    return CONTRACTS in relative.parents


def violations(metadata: dict) -> list[str]:
    """What breaks the rule in `cargo metadata --no-deps` output."""
    workspace_root = PurePath(metadata["workspace_root"])
    members = set(metadata["workspace_members"])
    packages = [package for package in metadata["packages"] if package["id"] in members]
    names = {package["name"] for package in packages}
    contracts = {package["name"] for package in packages if is_contract(package, workspace_root)}
    found = []
    for package in sorted(packages, key=lambda package: package["name"]):
        if package["name"] not in contracts:
            continue
        for dependency in package["dependencies"]:
            if dependency["kind"] == "dev":
                continue
            if dependency["name"] in names and dependency["name"] not in contracts:
                found.append(
                    f"{package['name']} depends on {dependency['name']}, which is not a contract; "
                    "a crate in crates/contracts may depend only on other contracts"
                )
    return found


def main() -> int:
    output = subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--no-deps"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    found = violations(json.loads(output))
    for violation in found:
        print(f"::error title=Contract dependencies::{violation}")
    if not found:
        print("The contracts depend only on other contracts.")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
