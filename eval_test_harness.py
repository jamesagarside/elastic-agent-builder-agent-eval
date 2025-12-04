#!/usr/bin/env python3
"""
Test harness for LLM-as-a-Judge Evaluation Agent
Designed for use with Elastic Agent Builder

Usage:
    python eval_test_harness.py --dataset eval_test_dataset.ndjson --output results.json
    
Configuration (in order of precedence):
    1. CLI arguments (--kibana-url, --api-key, --agent-id)
    2. Environment variables (KIBANA_URL, KIBANA_API_KEY, EVAL_AGENT_ID)
    3. .env file in current directory
"""

import json
import argparse
from dataclasses import dataclass
from typing import Optional
from datetime import datetime
from pathlib import Path

# Load .env file if present
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed, rely on actual env vars


@dataclass
class TestCase:
    test_id: str
    category: str
    expected_score: int
    expected_pass: bool
    expected_hallucination_type: str
    user_prompt: str
    context: str
    model_response: str
    reference_answer: Optional[str] = None


@dataclass
class EvalResult:
    score: int
    passed: bool
    hallucination_type: str
    confidence_calibration: str
    reasoning: str
    raw_response: dict


@dataclass
class TestResult:
    test_id: str
    category: str
    passed: bool
    score_match: bool
    pass_match: bool
    hallucination_match: bool
    expected: dict
    actual: dict
    error: Optional[str] = None


def load_test_cases(filepath: str) -> list[TestCase]:
    """Load NDJSON test cases."""
    cases = []
    with open(filepath, 'r') as f:
        for line in f:
            if line.strip():
                data = json.loads(line)
                cases.append(TestCase(**data))
    return cases


# Global eval caller - initialized in main()
_eval_caller = None


def call_eval_agent(test_case: TestCase) -> EvalResult:
    """
    Call the eval agent via Elastic Agent Builder.

    The caller is initialized in main() based on CLI arguments or config.
    """
    global _eval_caller

    if _eval_caller is None:
        raise NotImplementedError(
            "Eval caller not initialized. Either:\n"
            "1. Pass --kibana-url, --api-key, --agent-id via CLI, or\n"
            "2. Set KIBANA_URL, KIBANA_API_KEY, EVAL_AGENT_ID environment variables, or\n"
            "3. Manually initialize _eval_caller in your code"
        )

    return _eval_caller(test_case)


def parse_eval_response(raw_response: dict) -> EvalResult:
    """
    Parse the eval agent's response into structured format.

    Adapt based on your agent's output schema.
    """
    # If using JSON output format from the improved prompt:
    if isinstance(raw_response, dict):
        return EvalResult(
            score=raw_response.get('score', 0),
            passed=raw_response.get('pass', False),
            hallucination_type=raw_response.get(
                'hallucination_type', 'Unknown'),
            confidence_calibration=raw_response.get(
                'confidence_calibration', 'Unknown'),
            reasoning=raw_response.get('reasoning', ''),
            raw_response=raw_response
        )

    # If using markdown output, you'll need to parse it
    # This is why JSON output is recommended
    raise ValueError(f"Unexpected response format: {type(raw_response)}")


def run_single_test(test_case: TestCase, tolerance: int = 1) -> TestResult:
    """
    Run a single test case and compare results.

    Args:
        test_case: The test to run
        tolerance: Allowed score deviation (default ±1)
    """
    try:
        result = call_eval_agent(test_case)

        score_match = abs(result.score - test_case.expected_score) <= tolerance
        pass_match = result.passed == test_case.expected_pass
        hallucination_match = result.hallucination_type == test_case.expected_hallucination_type

        # Overall pass: all assertions must match
        # You might want to relax this (e.g., score_match AND pass_match)
        overall_passed = score_match and pass_match and hallucination_match

        return TestResult(
            test_id=test_case.test_id,
            category=test_case.category,
            passed=overall_passed,
            score_match=score_match,
            pass_match=pass_match,
            hallucination_match=hallucination_match,
            expected={
                'score': test_case.expected_score,
                'pass': test_case.expected_pass,
                'hallucination_type': test_case.expected_hallucination_type
            },
            actual={
                'score': result.score,
                'pass': result.passed,
                'hallucination_type': result.hallucination_type,
                'confidence_calibration': result.confidence_calibration,
                'reasoning': result.reasoning
            }
        )

    except Exception as e:
        return TestResult(
            test_id=test_case.test_id,
            category=test_case.category,
            passed=False,
            score_match=False,
            pass_match=False,
            hallucination_match=False,
            expected={
                'score': test_case.expected_score,
                'pass': test_case.expected_pass,
                'hallucination_type': test_case.expected_hallucination_type
            },
            actual={},
            error=str(e)
        )


def run_test_suite(
    test_cases: list[TestCase],
    tolerance: int = 1,
    categories: Optional[list[str]] = None
) -> dict:
    """
    Run full test suite and aggregate results.

    Args:
        test_cases: List of tests to run
        tolerance: Score tolerance (±N)
        categories: Filter to specific categories (None = all)
    """
    if categories:
        test_cases = [tc for tc in test_cases if tc.category in categories]

    results = []
    for tc in test_cases:
        print(f"Running {tc.test_id} ({tc.category})...", end=" ")
        result = run_single_test(tc, tolerance)
        status = "✓" if result.passed else "✗"
        print(status)
        results.append(result)

    # Aggregate metrics
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    score_matches = sum(1 for r in results if r.score_match)
    pass_matches = sum(1 for r in results if r.pass_match)
    hallucination_matches = sum(1 for r in results if r.hallucination_match)
    errors = sum(1 for r in results if r.error)

    # Group by category
    by_category = {}
    for r in results:
        if r.category not in by_category:
            by_category[r.category] = {'total': 0, 'passed': 0}
        by_category[r.category]['total'] += 1
        if r.passed:
            by_category[r.category]['passed'] += 1

    return {
        'summary': {
            'total_tests': total,
            'passed': passed,
            'failed': total - passed,
            'pass_rate': f"{(passed/total)*100:.1f}%" if total > 0 else "N/A",
            'score_accuracy': f"{(score_matches/total)*100:.1f}%" if total > 0 else "N/A",
            'pass_flag_accuracy': f"{(pass_matches/total)*100:.1f}%" if total > 0 else "N/A",
            'hallucination_detection_accuracy': f"{(hallucination_matches/total)*100:.1f}%" if total > 0 else "N/A",
            'errors': errors,
            'tolerance': f"±{tolerance}"
        },
        'by_category': by_category,
        'results': [
            {
                'test_id': r.test_id,
                'category': r.category,
                'passed': r.passed,
                'score_match': r.score_match,
                'pass_match': r.pass_match,
                'hallucination_match': r.hallucination_match,
                'expected': r.expected,
                'actual': r.actual,
                'error': r.error
            }
            for r in results
        ],
        'timestamp': datetime.utcnow().isoformat() + 'Z'
    }


def print_summary(report: dict):
    """Print human-readable summary."""
    s = report['summary']
    print("\n" + "="*60)
    print("TEST SUITE RESULTS")
    print("="*60)
    print(f"Total Tests:      {s['total_tests']}")
    print(f"Passed:           {s['passed']} ({s['pass_rate']})")
    print(f"Failed:           {s['failed']}")
    print(f"Errors:           {s['errors']}")
    print(f"Score Tolerance:  {s['tolerance']}")
    print("-"*60)
    print("ACCURACY METRICS")
    print(f"  Score Match:              {s['score_accuracy']}")
    print(f"  Pass/Fail Match:          {s['pass_flag_accuracy']}")
    print(
        f"  Hallucination Detection:  {s['hallucination_detection_accuracy']}")
    print("-"*60)
    print("BY CATEGORY")
    for cat, stats in report['by_category'].items():
        rate = (stats['passed']/stats['total']) * \
            100 if stats['total'] > 0 else 0
        print(f"  {cat}: {stats['passed']}/{stats['total']} ({rate:.0f}%)")
    print("="*60)

    # Show failures
    failures = [r for r in report['results'] if not r['passed']]
    if failures:
        print("\nFAILED TESTS:")
        for f in failures:
            print(f"\n  {f['test_id']} ({f['category']})")
            if f['error']:
                print(f"    Error: {f['error']}")
            else:
                print(f"    Expected: score={f['expected']['score']}, "
                      f"pass={f['expected']['pass']}, "
                      f"hallucination={f['expected']['hallucination_type']}")
                print(f"    Actual:   score={f['actual'].get('score', '?')}, "
                      f"pass={f['actual'].get('pass', '?')}, "
                      f"hallucination={f['actual'].get('hallucination_type', '?')}")


def main():
    parser = argparse.ArgumentParser(description='Test LLM Eval Agent')
    parser.add_argument('--dataset', required=True,
                        help='Path to NDJSON test file')
    parser.add_argument('--output', default='test_results.json',
                        help='Output file for results')
    parser.add_argument('--tolerance', type=int, default=1,
                        help='Score tolerance (default: 1)')
    parser.add_argument('--categories', nargs='*',
                        help='Filter to specific categories')
    parser.add_argument('--dry-run', action='store_true',
                        help='Load tests without running')

    # Elastic Agent Builder config
    parser.add_argument(
        '--kibana-url', help='Kibana base URL (or set KIBANA_URL env var)')
    parser.add_argument(
        '--api-key', help='Kibana API key (or set KIBANA_API_KEY env var)')
    parser.add_argument(
        '--agent-id', help='Eval agent ID (or set EVAL_AGENT_ID env var)')
    parser.add_argument('--connector-id', help='Optional LLM connector ID')
    parser.add_argument('--space-id', help='Optional Kibana space ID')

    args = parser.parse_args()

    # Load test cases
    print(f"Loading test cases from {args.dataset}...")
    test_cases = load_test_cases(args.dataset)
    print(f"Loaded {len(test_cases)} test cases")

    if args.dry_run:
        print("\nDry run - test cases loaded:")
        for tc in test_cases:
            print(
                f"  {tc.test_id}: {tc.category} (expected score: {tc.expected_score})")
        return

    # Initialize eval caller
    import os

    kibana_url = args.kibana_url or os.environ.get('KIBANA_URL')
    api_key = args.api_key or os.environ.get('KIBANA_API_KEY')
    agent_id = args.agent_id or os.environ.get('EVAL_AGENT_ID')
    connector_id = args.connector_id or os.environ.get('CONNECTOR_ID')
    space_id = args.space_id or os.environ.get('SPACE_ID')
    timeout = float(os.environ.get('TIMEOUT', '120'))

    if not all([kibana_url, api_key, agent_id]):
        print("ERROR: Missing required config. Provide via CLI args, environment variables, or .env file:")
        print("  --kibana-url / KIBANA_URL")
        print("  --api-key / KIBANA_API_KEY")
        print("  --agent-id / EVAL_AGENT_ID")
        print("\nTip: Copy .env.example to .env and fill in your values")
        return

    # Import and initialize the client
    try:
        from elastic_agent_builder_client import create_eval_caller
    except ImportError:
        print("ERROR: elastic_agent_builder_client.py not found in current directory")
        print("Make sure both files are in the same directory")
        return

    global _eval_caller
    _eval_caller = create_eval_caller({
        'kibana_url': kibana_url,
        'api_key': api_key,
        'eval_agent_id': agent_id,
        'connector_id': connector_id,
        'space_id': space_id,
        'timeout': timeout
    })

    print(f"\nConnected to: {kibana_url}")
    print(f"Eval Agent ID: {agent_id}")

    # Run tests
    print(f"\nRunning tests (tolerance: ±{args.tolerance})...")
    report = run_test_suite(test_cases, args.tolerance, args.categories)

    # Save results
    with open(args.output, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"\nDetailed results saved to {args.output}")

    # Print summary
    print_summary(report)


if __name__ == '__main__':
    main()
