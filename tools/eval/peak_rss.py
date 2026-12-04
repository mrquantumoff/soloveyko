#!/usr/bin/env python3
"""Runs a command and prints its peak RSS (MB) and wall time to stderr: peak_rss.py <cmd> [args...]"""
import resource, subprocess, sys, time
t = time.time()
code = subprocess.call(sys.argv[1:])
rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss // 1024
print(f"peak_rss_mb={rss} wall_s={time.time() - t:.1f}", file=sys.stderr)
sys.exit(code)
