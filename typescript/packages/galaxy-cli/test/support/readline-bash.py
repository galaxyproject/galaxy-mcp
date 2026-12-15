"""
Type a command line into a real interactive bash (readline, in a pseudo-terminal), press TAB where
the line has a TAB, and print what is in the readline buffer afterwards. This is the only way to
see what readline does with COMPREPLY (where it starts replacing the word, what it appends), which
a test that calls the completion function directly can't show.

    readline-bash.py <directory> <setup commands> <typed line, with \t for TAB>
"""

import os
import pty
import re
import select
import sys
import time

cwd, setup, typed = sys.argv[1], sys.argv[2], sys.argv[3]

pid, fd = pty.fork()
if pid == 0:
    os.chdir(cwd)
    env = dict(os.environ, TERM="dumb", PS1="$ ", INPUTRC="/dev/null")
    os.execvpe("bash", ["bash", "--norc", "--noprofile", "-i"], env)


def drain(quiet=0.5, limit=8.0):
    """Read until the terminal has been silent for `quiet` seconds."""
    out = b""
    start = last = time.time()
    while time.time() - last < quiet and time.time() - start < limit:
        ready, _, _ = select.select([fd], [], [], 0.05)
        if ready:
            try:
                data = os.read(fd, 4096)
            except OSError:
                break
            if not data:
                break
            out += data
            last = time.time()
    return out


drain(0.5)
# Ctrl-X Ctrl-P prints the buffer between markers, which is easier to read back than the screen.
os.write(
    fd,
    (
        setup + '; bind -x \'"\\C-x\\C-p": printf "\\n[[%s]]\\n" "$READLINE_LINE"\'\n'
    ).encode(),
)
drain(0.3)
for i, chunk in enumerate(typed.split("\\t")):
    if i > 0:
        os.write(fd, b"\t")
        drain(0.5)
    if chunk:
        os.write(fd, chunk.encode())
        drain(0.1)
os.write(fd, b"\x18\x10")
out = drain(0.3)
match = re.search(rb"\[\[(.*?)\]\]", out, re.S)
print(match.group(1).decode() if match else "NO MARKER: " + repr(out))
os.write(fd, b"\x15exit\n")
