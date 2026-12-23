#!/bin/bash
# start llama-server for the given model alias if not already up. Usage: ./run_llm_server.sh 3b|7b|14b|q35-9b|q36-35b|gemma4-26b
M=${1:-3b}
EXTRA=""
if [ "$M" = gemma4-26b ]; then F=/tmp/models/gemma-4-26B-A4B-it-UD-IQ4_XS.gguf; A=gemma-4-26b-a4b-it-ud-iq4_xs; EXTRA="--reasoning off"
elif [ "$M" = q36-35b ]; then F=/tmp/models/Qwen3.6-35B-A3B-UD-IQ3_S.gguf; A=qwen3.6-35b-a3b-ud-iq3_s; EXTRA="--reasoning off"
elif [ "$M" = q35-9b ]; then F=/tmp/models/Qwen3.5-9B-Q8_0.gguf; A=qwen3.5-9b-q8_0; EXTRA="--reasoning off"
elif [ "$M" = 14b ]; then F=/tmp/models/qwen2.5-14b-instruct-q4_k_m-00001-of-00003.gguf; A=qwen2.5-14b-instruct-q4_k_m
elif [ "$M" = 7b ]; then F=/tmp/models/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf; A=qwen2.5-7b-instruct-q4_k_m
else F=/tmp/models/qwen2.5-3b-instruct-q4_k_m.gguf; A=qwen2.5-3b-instruct-q4_k_m; fi
curl -s 127.0.0.1:8080/health | grep -q ok && exit 0
nohup /tmp/dl/llama.cpp/build/bin/llama-server -m $F --alias $A -t 4 -c 4096 --cache-ram 0 -np 1 --host 127.0.0.1 --port 8080 $EXTRA >> logs/llama_server_$M.log 2>&1 &
for i in $(seq 200); do sleep 3; curl -s 127.0.0.1:8080/health | grep -q ok && exit 0; done; exit 1
