"""Live, read-only run of the hand-off gate against a REAL open PR.

No GitHub write happens here (publish_results is never called) -- this is
for proving/maintaining the gate against real repos, not a CI check.

Run: python evals/kanban_handoff_gate_live.py ROOT OWNER/REPO PR_NUMBER
"""
import json
import sys
import time
from pathlib import Path

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
repo = sys.argv[2]
number = int(sys.argv[3])

from hermes_cli import kanban_handoff_gate as gate

t0 = time.time()
report = gate.run_gate(repo, number)
dt = time.time() - t0
print(json.dumps({"repo": repo, "pr_number": number, "seconds": round(dt, 1),
                   **report.to_metadata()}, indent=2))
if report.covered and not report.ok:
    print(report.render_failure(), file=sys.stderr)
