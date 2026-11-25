#!/usr/bin/env python3
"""Run export CPU acceptance, naming checks whose source-only target was dropped."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


class OmittedSourceCheck(unittest.TestCase):
    def __init__(self, identity, reason):
        super().__init__('runTest')
        self.identity, self.reason = identity, reason

    def id(self):
        return self.identity

    def __str__(self):
        return self.identity

    def runTest(self):
        self.skipTest(self.reason)


def tests(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from tests(item)
        else:
            yield item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-q', '--quiet', action='store_true')
    parser.add_argument('--receipt', type=Path)
    parser.add_argument('--start', default='tests')
    parser.add_argument('--failfast', action='store_true')
    args = parser.parse_args()
    # Install the same root import order as unittest discovery.
    sys.path.insert(0, str(ROOT))
    provenance = json.loads((ROOT / 'PROVENANCE.json').read_text())
    excluded = provenance.get('excluded_tests', {})
    discovered = list(tests(unittest.defaultTestLoader.discover(str(ROOT / args.start), top_level_dir=str(ROOT))))
    identities = {test.id() for test in discovered}
    if args.start == 'tests' and set(excluded) - identities:
        parser.error('stale test exclusions: ' + ', '.join(sorted(set(excluded) - identities)))
    selected = unittest.TestSuite(OmittedSourceCheck(test.id(), excluded[test.id()])
                                  if test.id() in excluded else test for test in discovered)
    events = []

    class Result(unittest.TextTestResult):
        def record(self, test, outcome, detail=None):
            events.append(dict(test=test.id(), outcome=outcome, detail=detail))
            if args.receipt:
                args.receipt.write_text(json.dumps(dict(events=events), indent=2) + '\n')

        def addSuccess(self, test):
            super().addSuccess(test)
            self.record(test, 'pass')

        def addFailure(self, test, err):
            super().addFailure(test, err)
            self.record(test, 'failure', self._exc_info_to_string(err, test))

        def addError(self, test, err):
            super().addError(test, err)
            self.record(test, 'error', self._exc_info_to_string(err, test))

        def addSkip(self, test, reason):
            super().addSkip(test, reason)
            self.record(test, 'skip: ' + reason)

    result = unittest.TextTestRunner(verbosity=0 if args.quiet else 1, resultclass=Result, failfast=args.failfast).run(selected)
    if args.receipt:
        args.receipt.write_text(json.dumps(dict(tests=result.testsRun, failures=len(result.failures),
                                              errors=len(result.errors), skipped=len(result.skipped),
                                              events=events), indent=2) + '\n')
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(main())
