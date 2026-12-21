"""Run focused tests from a minimal operator bundle against a frozen task repo."""
import argparse
import json
import os
from pathlib import Path
import sys
import unittest


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',required=True);ap.add_argument('--operator-root',required=True);a=ap.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU-only test runner requires CUDA hidden')
    repo,op=Path(a.repo).resolve(),Path(a.operator_root).resolve()
    sys.path.insert(0,str(repo/'src'))
    import household_state_bench
    # Only the two new operator modules come from OP. All actual public task
    # modules/protocols/builders come from the caller's immutable source checkout.
    household_state_bench.__path__.insert(0,str(op/'src/household_state_bench'))
    suite=unittest.defaultTestLoader.discover(str(op/'tests'),pattern='test_kimi*_v1.py')
    run=unittest.TextTestRunner(verbosity=2).run(suite)
    forbidden=[name for name in ('torch','habitat','habitat_sim')if name in sys.modules]
    if forbidden:raise RuntimeError('Native/model module unexpectedly imported: '+str(forbidden))
    print(json.dumps(dict(status='PASS'if run.wasSuccessful()else'FAIL',tests=run.testsRun,
        python_version=list(sys.version_info[:3]),Env=0,model=0,GPU=0,forbidden_imports=forbidden)))
    return 0 if run.wasSuccessful()else 1


if __name__=='__main__':sys.exit(main())
