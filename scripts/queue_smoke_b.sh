#!/bin/bash
# Wait for the MLX weights, verify sha256 against the HF blob id, then queue smoke part B.
cd "$(dirname "$0")/.."
B=~/.cache/huggingface/hub/models--mlx-community--Qwen3-8B-4bit/blobs/f2d29621aab300336ad645567ff38c42aac755513006ef4e8a579cf7ef5256d8
while pgrep -f "hf download mlx-community/Qwen3-8B-4bit" >/dev/null; do sleep 20; done
got=$(shasum -a 256 "$B" | cut -d' ' -f1)
if [ "$got" != "f2d29621aab300336ad645567ff38c42aac755513006ef4e8a579cf7ef5256d8" ]; then
  echo "MLX weights sha256 mismatch ($got, size $(stat -f%z "$B")); not queuing part B"; exit 1
fi
echo "MLX weights verified $(stat -f%z "$B") bytes; queuing part B $(date)"
../../paper-lab-shared/bin/with-slot heavy --label "p6a smoke B: think check + R2 capacity/soak (<=30 min)" -- scripts/smoke.sh B
echo "part B exit $?"
