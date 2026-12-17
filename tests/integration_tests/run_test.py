"""CLI entry point for running TorchTurbo integration test suites."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _path_entry in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _path_entry not in sys.path:
        sys.path.insert(0, _path_entry)

from tests.integration_tests.test_suite.test_suite import (
    get_test_suite,
    list_suite_names,
)
from tests.integration_tests.test_suite.workflow import IntegrationTestWorkflow


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for selecting and running an integration suite."""
    parser = argparse.ArgumentParser(
        description="Run end-to-end TorchTurbo integration test suites."
    )
    parser.add_argument(
        "--suite",
        default="default_suite",
        choices=list_suite_names(),
        help="Name of a registered TestSuite in test_suite/test_suite.py (default: %(default)s).",
    )
    parser.add_argument(
        "--platform",
        required=True,
        choices=("cpu", "npu"),
        help="Target hardware platform for this test run.",
    )
    parser.add_argument(
        "--case",
        default=None,
        help="Optional single TestCase name within the selected suite.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Load the requested ``TestSuite`` and execute it through ``IntegrationTestWorkflow``."""
    args = parse_args(argv)
    suite = get_test_suite(args.suite)
    workflow = IntegrationTestWorkflow()
    workflow.run_suite(suite=suite, platform=args.platform, case_name=args.case)


if __name__ == "__main__":
    main()
