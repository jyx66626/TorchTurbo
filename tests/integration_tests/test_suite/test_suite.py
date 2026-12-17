"""Integration test case definitions, TestSuite container, and suite registry."""

from __future__ import annotations

from dataclasses import dataclass

from tests.integration_tests.scripts.metrics_comparer import Metrics, MetricTolerance


@dataclass(frozen=True)
class TestCase:
    """Metadata, path, and evaluation criteria for a single integration test case."""

    name: str
    descr: str
    path: str
    framework: str
    mode: str = "train"
    test_type: str = "regular"
    platform: str = "npu"
    compare: bool = True
    metrics: Metrics | None = None


@dataclass(frozen=True)
class TestSuite:
    """Named collection of integration test cases."""

    name: str
    cases: list[TestCase]

    def select_cases(
        self,
        platform: str,
        case_name: str | None = None,
    ) -> list[TestCase]:
        """Select cases from this suite matching ``platform`` and optional ``case_name``."""
        selected: list[TestCase] = []
        for case in self.cases:
            if case_name is not None and case.name != case_name:
                continue
            if case.platform != platform:
                print(
                    f"Skip {case.name}: case platform is {case.platform}, "
                    f"target platform is {platform}",
                    flush=True,
                )
                continue
            selected.append(case)
        return selected


_SUITE_REGISTRY: dict[str, TestSuite] = {}


def register_suite(suite: TestSuite) -> TestSuite:
    """Register ``suite`` by its ``name``."""
    _SUITE_REGISTRY[suite.name] = suite
    return suite


def list_suite_names() -> list[str]:
    """Return sorted names of all registered test suites."""
    return sorted(_SUITE_REGISTRY)


def get_test_suite(name: str) -> TestSuite:
    """Return the registered ``TestSuite`` named ``name``."""
    return _SUITE_REGISTRY[name]


DEFAULT_SUITE_CASES: list[TestCase] = [
    TestCase(
        name="bailing_v3_sft_16npu",
        descr="Bailing V3 tiny SFT on 16 NPUs",
        path="bailing_v3/sft_16npu",
        framework="swift",
        mode="train",
        test_type="frozen-start",
        platform="npu",
        compare=True,
        metrics=Metrics(
            loss=MetricTolerance(atol=1.0e-5, rtol=1.0e-3),
            grad_norm=MetricTolerance(atol=1.0e-5, rtol=0.1),
        ),
    ),
    TestCase(
        name="qwen3_5_moe_sft_2npu",
        descr="Qwen3.5-MoE SFT on 2 NPUs",
        path="qwen3_5_moe/sft_2npu",
        framework="llamafactory",
        mode="train",
        test_type="regular",
        platform="npu",
        compare=True,
        metrics=Metrics(
            loss=MetricTolerance(atol=1.0e-5, rtol=1.0e-3),
            grad_norm=MetricTolerance(atol=1.0e-5, rtol=1.0e-3),
        ),
    ),
    TestCase(
        name="qwen3_5_moe_sft_2cpu",
        descr="Qwen3.5-MoE SFT on 2 CPU ranks",
        path="qwen3_5_moe/sft_2cpu",
        framework="swift",
        mode="train",
        test_type="regular",
        platform="cpu",
        compare=True,
        metrics=Metrics(
            loss=MetricTolerance(atol=0.0, rtol=0.0),
            grad_norm=MetricTolerance(atol=0.0, rtol=0.0),
        ),
    ),
]

register_suite(TestSuite(name="default_suite", cases=DEFAULT_SUITE_CASES))
