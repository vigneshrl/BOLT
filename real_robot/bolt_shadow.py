#!/usr/bin/env python3
"""Alias: bolt_run.py --mode shadow (kept for old commands)."""
import os, sys
sys.argv = [sys.argv[0], "--mode", "shadow"] + sys.argv[1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bolt_run
bolt_run.main()
