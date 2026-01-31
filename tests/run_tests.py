#!/usr/bin/env python3
"""
Run all SHAM tests

Executes unit tests and integration tests with coverage reporting.

Usage:
    python tests/run_tests.py                 # Run all tests
    python tests/run_tests.py --unit          # Run only unit tests
    python tests/run_tests.py --integration   # Run only integration tests
    python tests/run_tests.py --verbose       # Verbose output
"""

import sys
import unittest
from pathlib import Path
import argparse

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def run_unit_tests(verbosity=1):
    """Run all unit tests"""
    print("\n" + "="*80)
    print("Running Unit Tests")
    print("="*80 + "\n")
    
    loader = unittest.TestLoader()
    suite = loader.discover('tests/unit', pattern='test_*.py')
    
    runner = unittest.TextTestRunner(verbosity=verbosity)
    result = runner.run(suite)
    
    return result.wasSuccessful()


def run_integration_tests(verbosity=1):
    """Run all integration tests"""
    print("\n" + "="*80)
    print("Running Integration Tests")
    print("="*80 + "\n")
    
    loader = unittest.TestLoader()
    suite = loader.discover('tests/integration', pattern='test_*.py')
    
    runner = unittest.TextTestRunner(verbosity=verbosity)
    result = runner.run(suite)
    
    return result.wasSuccessful()


def run_all_tests(verbosity=1):
    """Run all tests"""
    print("\n" + "="*80)
    print("SHAM Test Suite")
    print("="*80 + "\n")
    
    unit_success = run_unit_tests(verbosity)
    integration_success = run_integration_tests(verbosity)
    
    print("\n" + "="*80)
    print("Test Summary")
    print("="*80)
    print(f"Unit Tests:        {'✅ PASS' if unit_success else '❌ FAIL'}")
    print(f"Integration Tests: {'✅ PASS' if integration_success else '❌ FAIL'}")
    print("="*80 + "\n")
    
    return unit_success and integration_success


def main():
    parser = argparse.ArgumentParser(description='Run SHAM tests')
    parser.add_argument('--unit', action='store_true', help='Run only unit tests')
    parser.add_argument('--integration', action='store_true', help='Run only integration tests')
    parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    
    args = parser.parse_args()
    
    verbosity = 2 if args.verbose else 1
    
    try:
        if args.unit:
            success = run_unit_tests(verbosity)
        elif args.integration:
            success = run_integration_tests(verbosity)
        else:
            success = run_all_tests(verbosity)
        
        sys.exit(0 if success else 1)
        
    except KeyboardInterrupt:
        print("\n\nTests interrupted by user")
        sys.exit(1)


if __name__ == '__main__':
    main()
