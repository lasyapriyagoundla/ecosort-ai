"""Fail the load-test job when the service misses its targets.

Targets (demo mode, no GPU in the path):
  * fewer than 1% failed requests
  * 95th percentile under 500 ms for API calls
  * 95th percentile under 5 s from camera photo to result
"""

from __future__ import annotations

import csv
import sys

API_P95_MS = 500
E2E_P95_MS = 5000
MAX_FAIL_RATE = 0.01

rows = list(csv.DictReader(open(sys.argv[1])))
problems = []
for row in rows:
    if row["Name"] == "Aggregated":
        continue
    p95 = float(row["95%"])
    limit = E2E_P95_MS if row["Type"] == "E2E" else API_P95_MS
    status = "ok" if p95 <= limit else "SLOW"
    print(f"{status:4} {row['Type']:5} {row['Name']:32} p95 {p95:7.0f} ms (target {limit}) requests {row['Request Count']}")
    if p95 > limit:
        problems.append(row["Name"])
total = next(r for r in rows if r["Name"] == "Aggregated")
fail_rate = int(total["Failure Count"]) / max(1, int(total["Request Count"]))
print(f"failure rate {100 * fail_rate:.2f}% (target < {100 * MAX_FAIL_RATE:.0f}%)")
if fail_rate >= MAX_FAIL_RATE:
    problems.append("failure rate")
sys.exit(f"targets missed: {problems}" if problems else 0)
