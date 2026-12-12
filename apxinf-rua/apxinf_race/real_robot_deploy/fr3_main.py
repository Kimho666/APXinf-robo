"""Entry point for FR3 episodes (paper session, 2026-11-21).

Adds our robot-package folder (rpent_fr3/robots_fr3) to the search path of the planner's ``robots`` package, so that
``--robot fr3`` resolves to robots_fr3/fr3, then runs the planner's own command line unchanged. No file is added to or
changed in the planner tree (code_a3b), so it stays identical to the copy the paper's simulation runs use.

Needs PYTHONPATH to contain the planner tree (run_fr3_task.sh sets it). Arguments are the planner's own.
"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if sys.path and os.path.abspath(sys.path[0] or os.getcwd()) == HERE:
    sys.path.pop(0)                      # our folder must not shadow planner modules

import robots  # noqa: E402  (the planner's package, found through PYTHONPATH)

EXTRA = os.environ.get("FR3_ROBOTS_DIR") or os.path.join(HERE, "robots_fr3")
if not os.path.isdir(os.path.join(EXTRA, "fr3")):
    sys.exit(f"fr3_main: no fr3 package under {EXTRA}")
if EXTRA not in robots.__path__:
    robots.__path__.append(EXTRA)

# A cloud request that times out ("Request timed out.", seen 2026-11-25: it ended an episode with a letter in the gripper) is
# retried by the planner's own retry policy like a 5xx or a dropped connection (same back-off, up to RPENT_API_RETRIES times).
# The planner tree is not changed: its list of retryable connection errors is extended here, at start-up. FR3_RETRY_TIMEOUTS=0
# turns this off.
if os.environ.get("FR3_RETRY_TIMEOUTS", "1") != "0":
    import rpent.planner.retry as _retry  # noqa: E402

    if "Request timed out" not in _retry.RETRYABLE_STREAM_CODES:
        _retry.RETRYABLE_STREAM_CODES = (*_retry.RETRYABLE_STREAM_CODES, "Request timed out")

runpy.run_module("rpent.cli.main", run_name="__main__", alter_sys=True)
