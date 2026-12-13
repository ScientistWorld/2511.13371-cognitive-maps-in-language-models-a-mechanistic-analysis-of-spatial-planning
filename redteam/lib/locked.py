"""Run a command while holding an exclusive fcntl lock: locked.py LOCKFILE -- CMD..."""
import fcntl
import subprocess
import sys

lock_path = sys.argv[1]
cmd = sys.argv[sys.argv.index("--") + 1 :]
with open(lock_path, "w") as handle:
    fcntl.flock(handle, fcntl.LOCK_EX)
    rc = subprocess.call(cmd)
sys.exit(rc)
