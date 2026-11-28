"""
test_suite.py -- Automated Test Verification Runner for Topic 02
=================================================================
Runs all tests and prints a colored, formatted test report.
"""

import sys
import subprocess

def run_suite():
    print("=" * 70)
    print("TOPIC 02: BLUETOOTH VOLUME AUTOMATION UTILITY - ENTERPRISE TEST SUITE")
    print("=" * 70)
    cmd = [sys.executable, "-m", "pytest", "-v", "tests/test_api.py"]
    res = subprocess.run(cmd)
    if res.returncode == 0:
        print("\n[SUCCESS] ALL TOPIC 02 ENTERPRISE TEST SUITE CHECKS PASSED.")
    else:
        print("\n[FAILURE] TEST SUITE ENCOUNTERED FAILURES.")
    sys.exit(res.returncode)

if __name__ == "__main__":
    run_suite()
