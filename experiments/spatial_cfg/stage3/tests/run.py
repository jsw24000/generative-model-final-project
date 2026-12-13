"""Bounded correctness suite with machine-readable results."""
import unittest
from pathlib import Path
from ..common import Session,DEST,dump,torch

if __name__=='__main__':
    with Session('unit_tests'):
        suite=unittest.defaultTestLoader.discover(str(Path(__file__).parent),pattern='test_*.py')
        result=unittest.TextTestRunner(verbosity=2).run(suite)
        dump(DEST/'unit_test_results.json',{'tests_run':result.testsRun,'successful':result.wasSuccessful(),
            'failures':len(result.failures),'errors':len(result.errors),
            'torch_threads':torch.get_num_threads(),'interop_threads':torch.get_num_interop_threads()})
        if not result.wasSuccessful():raise RuntimeError('Correctness suite failed')
