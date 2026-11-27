#!/usr/bin/env bash
# Stops both GPU queues and any running polyp_hpo.py started from this folder.
cd "$(dirname "$0")"
[ -f logs/pids ] && while read p; do pkill -TERM -P "$p" 2>/dev/null; kill "$p" 2>/dev/null; done < logs/pids
pkill -f "polyp_hpo.py --method" 2>/dev/null || true
echo "stopped"
