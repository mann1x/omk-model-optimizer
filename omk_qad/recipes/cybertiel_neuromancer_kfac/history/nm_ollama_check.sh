#!/bin/bash
# nm_ollama_check.sh TIER -- bm-911 ollama gate (ct_publish.sh holds ollama until ladder/.ollama_ok): the first Neuromancer tier's tag
#   must use the GGUF's EMBEDDED chat template (owner: Sharp template, no TEMPLATE/RENDERER/PARSER) and produce a parsed tool call.
#   Builds the Modelfile exactly as ct_publish.sh does, creates a throwaway check tag on bs2 xollama (:22434, GPU1 = our claim), prints
#   the template head, runs a greedy tool-call chat + a plain chat, removes the check tag. Does NOT touch .ollama_ok (I decide).
set -u; T=${1:-Q4_K_M}; R=/mnt/sdc/omk-model-optimizer/runs/ct_neuromancer_qad; PUB=$R/ladder/pub
G=$PUB/Cyber-Tiel-Neuromancer-27B-A3B-$T.gguf; TAG=ctcheck-neuromancer:$(echo $T | tr A-Z a-z)
XO=$(readlink /proc/$(ss -ltnp | awk '/127.0.0.1:22434/' | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2)/exe); export OLLAMA_HOST=127.0.0.1:22434
echo "xollama $($XO --version 2>&1 | tail -1)"
printf 'FROM %s\nPARAMETER temperature 0.8\nPARAMETER top_k 45\nPARAMETER top_p 0.95\nPARAMETER min_p 0\nPARAMETER repeat_last_n 96\nPARAMETER repeat_penalty 1.045\nPARAMETER presence_penalty 0\nPARAMETER draft_num_predict 3\n' $G > $PUB/Modelfile.check-$T
$XO create $TAG -f $PUB/Modelfile.check-$T 2>&1 | tail -1
echo "--- template head / tail:"; $XO show --template $TAG | head -6 | cut -c1-160; echo ...; $XO show --template $TAG | tail -3 | cut -c1-160
echo "--- modelfile directives:"; $XO show --modelfile $TAG | grep -E "^(FROM|TEMPLATE|RENDERER|PARSER|PARAMETER)" | cut -c1-120
python3 - "$TAG" <<'PY'
import json, sys, urllib.request
tag = sys.argv[1]
def chat(body):
    req = urllib.request.Request("http://127.0.0.1:22434/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))
tools = [{"type": "function", "function": {"name": "read_file", "description": "Read a text file from the workspace",
          "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "file path"}}, "required": ["path"]}}}]
r = chat({"model": tag, "stream": False, "think": False, "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 512},
          "tools": tools, "messages": [{"role": "user", "content": "Open the file src/main.py and tell me what it does."}]})
m = r.get("message", {}); tc = m.get("tool_calls")
print("TOOL_CALL", json.dumps(tc)[:300] if tc else "NONE", "| content:", repr((m.get("content") or "")[:200]))
r2 = chat({"model": tag, "stream": False, "think": False, "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 64},
           "messages": [{"role": "user", "content": "What is 17*23? Answer with the number only."}]})
print("PLAIN", repr(r2.get("message", {}).get("content", "")[:120]), "tok/s %.1f" % (r2.get("eval_count", 0) / max(r2.get("eval_duration", 1), 1) * 1e9))
PY
$XO stop $TAG >/dev/null 2>&1; $XO rm $TAG 2>&1 | tail -1
