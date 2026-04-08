#!/usr/bin/env python3
"""
OpenEnv Round 1 — Smart Contract Security Auditor

Root-level inference script for submission.
Required location: project root directory
"""

import sys
from pathlib import Path

# Add project to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Import and run
from smart_contract_auditor.inference import main

if __name__ == "__main__":
    main()
