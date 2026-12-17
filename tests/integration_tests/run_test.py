"""CLI entry point for running TorchTurbo integration test suites or individual cases."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _path_entry in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _path_entry not in sys.path:
        sys.path.insert(0, _path_entry)

from tests.integration_tests.test_suite.test_suite import (
    get_test_case,
    get_test_suite,
    list_case_names,
    list_suite_names,
)
from tests.integration_tests.test_suite.workflow import IntegrationTestWorkflow


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for selecting either a suite or a single case."""
    parser = argparse.ArgumentParser(
        description="Run end-to-end TorchTurbo integration tests."
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "--suite",
        choices=list_suite_names(),
        help="Run all cases in a registered TestSuite for --platform.",
    )
    target.add_argument(
        "--case",
        choices=list_case_names(),
        help="Run a single registered TestCase directly (mutually exclusive with --suite).",
    )
    parser.add_argument(
        "--platform",
        choices=("cpu", "npu"),
        default=None,
        help="Target hardware platform (required with --suite; optional check with --case).",
    )
    args = parser.parse_args(argv)
    if args.suite is not None and args.platform is None:
        parser.error("--platform is required when specifying --suite")
    return args


def main(argv: list[str] | None = None) -> None:
    """Execute the requested ``TestSuite`` or single ``TestCase``."""
    args = parse_args(argv)
    workflow = IntegrationTestWorkflow()
    if args.suite is not None:
        suite = get_test_suite(args.suite)
        workflow.run_suite(suite=suite, platform=args.platform)
        return

    case = get_test_case(args.case)
    if args.platform is not None and case.platform != args.platform:
        raise ValueError(
            f"Case {case.name!r} targets platform={case.platform!r}, not {args.platform!r}"
        )
    workflow.run_case(case)


if __name__ == "__main__":
    main()
