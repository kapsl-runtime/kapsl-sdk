#!/usr/bin/env python3
"""Tests for scripts/check_contracts.py."""

import unittest

from check_contracts import violations


def crate(name, folder="crates", deps=()):
    """A package entry shaped like `cargo metadata --no-deps` output."""
    return {
        "id": f"path+file:///repo/{folder}/{name}#1.0.0",
        "name": name,
        "manifest_path": f"/repo/{folder}/{name}/Cargo.toml",
        "dependencies": [
            {"name": dep, "kind": kind}
            for dep, kind in (d if isinstance(d, tuple) else (d, None) for d in deps)
        ],
    }


def metadata(*crates):
    return {
        "workspace_root": "/repo",
        "workspace_members": [c["id"] for c in crates],
        "packages": list(crates),
    }


class ContractDependencyTests(unittest.TestCase):
    def test_contracts_may_use_contracts_and_blocks_may_use_both(self):
        self.assertEqual(
            violations(
                metadata(
                    crate("api", "crates/contracts", deps=["abi"]),
                    crate("abi", "crates/contracts"),
                    crate("hal"),
                    crate("core", deps=["api", "hal"]),
                )
            ),
            [],
        )

    def test_a_contract_on_a_building_block_is_reported(self):
        self.assertEqual(
            violations(
                metadata(
                    crate("api", "crates/contracts", deps=["hal", ("core", "build")]),
                    crate("hal"),
                    crate("core"),
                )
            ),
            [
                "api depends on hal, which is not a contract; "
                "a crate in crates/contracts may depend only on other contracts",
                "api depends on core, which is not a contract; "
                "a crate in crates/contracts may depend only on other contracts",
            ],
        )

    def test_dev_dependencies_and_outside_crates_do_not_count(self):
        self.assertEqual(
            violations(
                metadata(
                    crate("api", "crates/contracts", deps=[("hal", "dev"), "serde"]),
                    crate("hal"),
                )
            ),
            [],
        )


if __name__ == "__main__":
    unittest.main()
