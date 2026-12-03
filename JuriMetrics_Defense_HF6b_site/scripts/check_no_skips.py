"""Fail a release gate if any test failed, was skipped, or lacked a result.

Usage: python scripts/check_no_skips.py [path/to/summary_windows.json]
Never rewrites test results; an absent official archive cannot be counted as a PASS.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path


def validate(path: Path) -> int:
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        suites = data['suites']
        totals = data['total']
        if not isinstance(suites, list) or len(suites) != 9:
            raise ValueError('Expected all nine test suites')
        if not isinstance(totals, dict):
            raise ValueError('Missing test totals')
        for item in suites:
            for key in ('passed', 'failed', 'skipped'):
                value = item.get(key)
                if type(value) is not int or value < 0:
                    raise ValueError(f"Missing or invalid {key} in {item.get('suite', '?')}")
        for key in ('passed', 'failed', 'skipped'):
            if totals.get(key) != sum(s[key] for s in suites):
                raise ValueError(f'Inconsistent total: {key}')
        fails = totals['failed']
        skips = totals['skipped']
        exit_code = data.get('exit_code', 1)
        if exit_code != 0 or fails or skips:
            print(f'NOT CERTIFIED: {totals["passed"]} PASS, {fails} FAIL, {skips} SKIP. ' 
                  'All nine suites must execute without FAIL or SKIP.')
            if skips:
                print('Enable perf tests and supply the genuine official EDRSR archive via JM_REAL_EDRSR_ZIP.')
            return 1
        print(f'STRICT PASS: {totals["passed"]} tests passed; 0 failed, 0 skipped, all nine suites executed.')
        return 0
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print(f'NOT CERTIFIED: cannot validate summary: {exc}', file=sys.stderr)
        return 2


def main(argv: list[str]) -> int:
    if len(argv) > 1:
        print('Usage: python scripts/check_no_skips.py [summary.json]', file=sys.stderr)
        return 2
    default = 'summary_windows.json' if sys.platform == 'win32' else f'summary_{sys.platform}.json'
    path = Path(argv[0]) if argv else Path(__file__).resolve().parents[1] / 'tests_common' / 'results' / default
    return validate(path)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
