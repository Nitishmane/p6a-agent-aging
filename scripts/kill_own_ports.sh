#!/bin/bash
# Stop leftovers on P6a's private ports, but only processes that are ours (ollama serve,
# mlx_lm.server, p6a python modules). Never kill a process just because it holds a port.
for port in "$@"; do
  for pid in $(lsof -nP -iTCP:$port -sTCP:LISTEN -t 2>/dev/null); do
    cmd=$(ps -p "$pid" -o command= 2>/dev/null)
    case "$cmd" in
      *"ollama serve"*|*mlx_lm.server*|*p6a.*|*stub_server*) echo "kill $pid on :$port ($cmd)"; kill "$pid" ;;
      *) echo "NOT killing $pid on :$port, not ours: $cmd" ;;
    esac
  done
done
