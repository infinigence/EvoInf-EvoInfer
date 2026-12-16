#!/bin/bash
# usage: [CLIENT_HOME_K3=...] scripts/exec_client_k3.sh <command...>
# scripts/exec_client.sh with Kimi-K3's AgentX dataset cache directory (override via CLIENT_HOME_K3 or CLIENT_HOME).
export CLIENT_HOME=${CLIENT_HOME_K3:-${CLIENT_HOME:-$HOME}}
exec "$(cd "$(dirname "$0")" && pwd)/exec_client.sh" "$@"
