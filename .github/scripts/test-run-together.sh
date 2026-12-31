#!/usr/bin/env bash
# Tests of run-together.sh.
set -euo pipefail
run="$(dirname "$0")/run-together.sh"
fail() { echo "test-run-together: $1"; exit 1; }
folder="$(mktemp -d)"
trap 'rm -rf "$folder"' EXIT
# Each waits for the other, so one after the other would never end.
meet() { echo "touch '$folder/$1'; for i in {1..100}; do [[ -e '$folder/$2' ]] && exit 0; sleep 0.1; done; exit 1"; }
"$run" one "$(meet a b)" two "$(meet b a)" >/dev/null || fail "the commands do not run at the same time"
said="$("$run" good "echo fine" bad "echo wrong >&2; exit 3" last "echo end")" && fail "a failure was not passed on"
[[ "$said" == *"Failed: bad"* && "$said" != *"Failed: good"* ]] || fail "it does not say which failed: $said"
[[ "$said" == *fine*wrong*end* ]] || fail "what the commands print is lost or out of order: $said"
said="$(TOGETHER_LIMIT=2 "$run" quick "echo fine" stuck "trap '' TERM; echo begun; sleep 5; touch '$folder/late'" 2>&1)" && fail "a stuck command was not a failure"
[[ "$said" == *fine*begun*"stopped after 2 s"*"Failed: stuck"* && "$said" != *"Failed: quick"* ]] ||
  fail "what a stuck command printed is lost: $said"
sleep 5
[[ ! -e "$folder/late" ]] || fail "a stuck command goes on after it is stopped"
# In a terminal of its own: Ctrl-C, signals, and commands that ask for the terminal.
python3 - "$run" "$folder" <<'PYTHON' || fail "it does not end as it should in a terminal"
import os, pathlib, pty, signal, sys, time
run, folder = sys.argv[1], pathlib.Path(sys.argv[2])
os.environ["TOGETHER_LIMIT"] = "2"
def start(command):
    pid, terminal = pty.fork()
    if pid == 0:
        for name in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
            signal.signal(name, signal.SIG_DFL)
        os.execv(run, [run, "one", command])
    os.set_blocking(terminal, False)
    return pid, terminal
def code(pid, terminal):
    for _ in range(100):
        try:
            os.read(terminal, 10000)  # or macOS does not let it end
        except OSError:
            pass
        ended, status = os.waitpid(pid, os.WNOHANG)
        if ended:
            return os.WEXITSTATUS(status)
        time.sleep(0.05)
    os.kill(pid, signal.SIGKILL)
    return "never ended"
scripts = {n: start(f"touch '{folder}/begun-{n}'; sleep 4; touch '{folder}/late-{n}'") for n in ("Ctrl-C", "SIGHUP", "SIGTERM")}
scripts["asks"] = start("read answer; stty sane </dev/tty")
for name, (pid, terminal) in scripts.items():
    while name != "asks" and not (folder / f"begun-{name}").exists():
        time.sleep(0.05)
    if name == "Ctrl-C":
        os.write(terminal, b"\x03")
    elif name != "asks":
        os.kill(pid, getattr(signal, name))
codes = {name: code(*script) for name, script in scripts.items()}
print(codes)
sys.exit(codes != {"Ctrl-C": 130, "SIGHUP": 129, "SIGTERM": 143, "asks": 1})
PYTHON
sleep 4
late=("$folder"/late-*)
[[ ! -e "${late[0]}" ]] || fail "the commands go on after it is interrupted: ${late[*]##*/late-}"
TOGETHER_LIMIT=soon "$run" one "exit 3" >/dev/null 2>&1 && fail "it accepts a limit that is not a number"
for wrong in 0 1 3; do
  arguments=(one "echo fine" two)
  "$run" ${arguments[@]+"${arguments[@]:0:wrong}"} >/dev/null 2>&1 && fail "it accepts $wrong arguments"
done
echo "test-run-together: passed"
