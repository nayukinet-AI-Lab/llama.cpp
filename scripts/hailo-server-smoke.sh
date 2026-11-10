#!/bin/sh
# Smoke test for llama-server on the Hailo backend (server must already be running, -np 1 -c 2048).
# usage: scripts/hailo-server-smoke.sh [http://127.0.0.1:8081]
URL="${1:-http://127.0.0.1:8081}"
Q() { curl -s -m 200 "$URL/v1/chat/completions" -H 'Content-Type: application/json' -d "$1"; }
P='import sys,json;d=json.load(sys.stdin);print(repr(d["choices"][0]["message"]["content"]),{k:d["timings"][k] for k in ("cache_n","prompt_n")})'
SYS='{"role":"system","content":"You are a helpful assistant. Reply briefly."}'
echo "== first";  Q '{"messages":['"$SYS"',{"role":"user","content":"My name is Yohei. Say hi."}],"max_tokens":40,"temperature":0}' | python3 -I -c "$P"
echo "== continuation (expect cache_n > 0)"
Q '{"messages":['"$SYS"',{"role":"user","content":"My name is Yohei. Say hi."},{"role":"assistant","content":"Hi Yohei!"},{"role":"user","content":"What is my name?"}],"max_tokens":40,"temperature":0}' | python3 -I -c "$P"
echo "== concurrent x3 (queued behind the single slot)"
for w in Paris Tokyo Rome; do
  ( Q '{"messages":[{"role":"user","content":"What country is the city '$w' in? One word."}],"max_tokens":8,"temperature":0}' | python3 -I -c "$P" ) &
done; wait
echo "== too long prompt (expect 400 exceed_context_size_error)"
python3 -I -c "
import json;t=' '.join(['The quick brown fox jumps over the lazy dog.']*260)
print(json.dumps({'messages':[{'role':'user','content':t}],'max_tokens':8}))" | curl -s -m 120 "$URL/v1/chat/completions" -H 'Content-Type: application/json' -d @- | cut -c1-160; echo
echo "== health"; curl -s -m 5 "$URL/health"; echo
