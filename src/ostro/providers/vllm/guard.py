"""Runs a command for as long as the process that started this one lives.

    python guard.py FOLDER COMMAND ...

What starts it holds its standard input open. When that closes, as it also does when the holder is
killed, the command is stopped and FOLDER deleted. When the command ends, so does all it started.
This runs on its own, so it imports nothing of Ostro's.
"""

import os
import select
import shutil
import signal
import subprocess
import sys

if __name__ == "__main__":
    folder, *command = sys.argv[1:]
    running = subprocess.Popen(command, stdin=subprocess.DEVNULL)
    closed: list[int] = []
    while running.poll() is None and not closed:
        closed = select.select([0], [], [], 0.2)[0]
    running.terminate()
    try:
        running.wait(15)
    except subprocess.TimeoutExpired:
        pass
    if closed:
        shutil.rmtree(folder, ignore_errors=True)
    os.killpg(0, signal.SIGKILL)
