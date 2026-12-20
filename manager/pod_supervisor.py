"""Linux-only subreaper. Executed by path with -I -S; stdlib imports only."""
import ctypes
import os
import signal
import subprocess
import sys


def supervise(command):
    # This process has exactly one launch and no other children. Never change
    # the Manager's adoption rules, signal dispositions or wait queue.
    if sys.platform != "linux" or os.getsid(0) != os.getpid():
        return 1
    signal.signal(signal.SIGCHLD, signal.SIG_DFL)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        return 1
    enabled = ctypes.c_int()
    if libc.prctl(37, ctypes.byref(enabled), 0, 0, 0) != 0 or enabled.value != 1:
        return 1  # PR_GET_CHILD_SUBREAPER

    # fd 2 is a private status pipe, never inherited by the server. The
    # bootstrap and readiness pipes go directly between Manager and server.
    child = subprocess.Popen(command, stderr=subprocess.DEVNULL, close_fds=True)
    os.close(0)
    os.close(1)
    try:
        os.write(2, f"PID {child.pid}\n".encode("ascii"))
    except OSError:
        pass  # Manager gone: still reap every descendant.

    while True:
        try:
            pid, status = os.waitpid(-1, 0x40000000)  # Linux __WALL includes clone children.
        except ChildProcessError:
            break
        if pid == child.pid and child.returncode is None:
            child.returncode = os.waitstatus_to_exitcode(status)
    # ECHILD is the only success path. The server may have failed startup;
    # proof that the tree exited is independent of request success.
    os.write(2, f"EMPTY\nEXIT {child.returncode}\n".encode("ascii"))
    return 0


if __name__ == "__main__":
    sys.exit(supervise([sys.executable, "-B", "-m", "wdv3_server.standalone", "local"]))
