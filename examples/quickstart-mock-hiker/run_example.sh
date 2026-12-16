#!/usr/bin/env bash
# End-to-end zero-GPU open-source quickstart for EvoInf-EvoInfer with Mock Hiker.
#
# Usage:
#   bash examples/quickstart-mock-hiker/run_example.sh [external-workspace-dir]
#
# Creates a standalone external workspace OUTSIDE this repository (default:
# /tmp/e2e-opt-quickstart), initializes git repos for mock_model/ and mock_hiker/,
# validates the config, previews the flow, runs the REAL controller end-to-end
# (`simulate=False`, strict contracts + negative controls), and prints the live
# progress dashboard and generated Mermaid report path.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
EXT_DIR="${1:-/tmp/e2e-opt-quickstart}"
EXT_DIR="$(python3 -c 'import pathlib, sys; print(pathlib.Path(sys.argv[1]).expanduser().resolve())' "${EXT_DIR}")"

case "${EXT_DIR}" in
  "${REPO_ROOT}"|"${REPO_ROOT}"/*)
    echo "ERROR: External workspace must be outside the repository (${REPO_ROOT})." >&2
    exit 2
    ;;
esac

echo "==> Preparing external quickstart workspace at: ${EXT_DIR}"
rm -rf "${EXT_DIR}"
mkdir -p "${EXT_DIR}/agents" "${EXT_DIR}/scripts" "${EXT_DIR}/weights" "${EXT_DIR}/gpu-locks" "${EXT_DIR}/runs"

# 1. Initialize clean git repos for the mock serving plugin and mock Hiker optimizer
cp -r "${SCRIPT_DIR}/mock_model" "${EXT_DIR}/mock_model"
cp -r "${SCRIPT_DIR}/mock_hiker" "${EXT_DIR}/mock_hiker"
echo '{"model_type": "mock", "num_hidden_layers": 64}' > "${EXT_DIR}/weights/config.json"

for repo in "${EXT_DIR}/mock_model" "${EXT_DIR}/mock_hiker"; do
  git -C "${repo}" init -q
  git -C "${repo}" add -A
  git -C "${repo}" -c user.name="Quickstart" -c user.email="quickstart@e2e-opt.local" commit -qm "Initial mock snapshot"
done

# 2. Copy executable wrappers and cell AGENTS template into the external workspace
cp "${SCRIPT_DIR}/mock_hardware.py" "${EXT_DIR}/scripts/mock_hardware.py"
cp "${SCRIPT_DIR}/mock_agent.py" "${EXT_DIR}/scripts/mock_agent.py"
chmod +x "${EXT_DIR}/scripts/mock_hardware.py" "${EXT_DIR}/scripts/mock_agent.py"

cat > "${EXT_DIR}/agents/AGENTS.md.in" <<'EOF'
# Cell Operating Rules — {{task_id}}

- Environment: {{environment}}
- Mounts: {{mounts}}
- Network: {{network}}
- GPU lease: {{gpu_lease}}
- Official bench: `{{bench_command}}`
- Keep threshold: {{keep_threshold}}
- Provenance: {{workload_provenance}}
- Profiling focus: {{profile_focus}}
- Suggested topics: {{attempt_topics}}
EOF

# 3. Write external campaign.json connecting real EvoInf-EvoInfer -> mock_hiker + mock_model
python3 - "${REPO_ROOT}" "${EXT_DIR}" <<'PY'
import json, pathlib, sys

repo = pathlib.Path(sys.argv[1]).resolve()
ext = pathlib.Path(sys.argv[2]).resolve()
skills = repo / "skills"

campaign = {
    "workflow": "staged",
    "hardware": {
        "kind": "command",
        "name": "mock-gpu",
        "inventory_argv": [sys.executable, str(ext / "scripts" / "mock_hardware.py")],
        "environment": {"MOCK_VISIBLE_DEVICES": "{devices}"},
    },
    "model": {
        "repo": str(ext / "mock_model"),
        "weights": str(ext / "weights"),
    },
    "optimizer": {
        "repo": str(ext / "mock_hiker"),
        "kind": f"plugin:{ext / 'mock_hiker' / 'plugin.py'}:MockHikerOptimizer",
        "python": sys.executable,
        "platforms": ["mock-gpu"],
        "managed_devices": True,
        "registration_paths": ["ops/"],
    },
    "agent": {
        "argv": [sys.executable, str(ext / "scripts" / "mock_agent.py"), "{request}"],
    },
    "batch_sizes": [1, 8],
    "batch_scope": "global_requests",
    "parallel": [
        {
            "name": "tp4",
            "world_size": 4,
            "tp": 4,
            "dp": 1,
            "ep": 1,
            "dcp": 1,
            "pp": 1,
            "rank_mapping": "4-way tensor parallel across mock devices 0..3",
            "speculation": "none",
            "routes": [],
        }
    ],
    "gpu_pool": {
        "ids": [0, 1, 2, 3],
        "groups": [[0, 1, 2, 3], [0], [1], [2], [3]],
        "reservation_dir": str(ext / "reservations"),
        "lock_dirs": [str(ext / "gpu-locks")],
    },
    "lengths": [
        {"name": "uniform_short", "distribution": "uniform_short", "input_tokens": [1024, 2048], "output_tokens": 128},
        {"name": "uniform_mid_short", "distribution": "uniform_mid_short", "input_tokens": [4096, 8192], "output_tokens": 128},
        {"name": "one_long_rest_short", "distribution": "1_long_rest_short", "input_tokens": [1024, 32768], "output_tokens": 128},
        {"name": "two_long_rest_short", "distribution": "2_long_rest_short", "input_tokens": [1024, 32768], "output_tokens": 128},
        {"name": "mixed_bimodal", "distribution": "bimodal", "input_tokens": [2048, 16384], "output_tokens": 128},
    ],
    "budget": {
        "wall_seconds": 3600,
        "stage_seconds": 600,
        "queue_seconds": 120,
        "attempts": 1,
        "rounds": 1,
        "workers": 4,
        "serving_opt_enabled": False,
        "reprofile_between_rounds": False,
        "parallel_tracks": False,
    },
    "decomposition": {"strategy": "blocks", "max_blocks": 8},
    "selection": {"min_e2e_share": 0.05, "max_blocks": 4},
    "gates": {"min_speedup": 1.01, "correctness_mode": "strict", "contract_mode": "strict", "repeats": 3},
    "cell": {"agents_template": "agents/AGENTS.md.in"},
    "skills": {
        "cell": [
            {"id": "kernel-task-tuning", "path": str(skills / "kernel-task-tuning")},
            {"id": "serving-plugin-port", "path": str(skills / "serving-plugin-port")},
            {"id": "hiker-e2e", "path": str(skills / "hiker-e2e")},
        ],
        "task_build": {
            "task": [{"id": "kernel-task-tuning-task", "path": str(skills / "kernel-task-tuning")}],
            "precision": [{"id": "serving-plugin-testing-precision", "path": str(skills / "serving-plugin-testing")}],
            "workload": [{"id": "kernel-task-tuning-workload", "path": str(skills / "kernel-task-tuning")}],
            "dump": [{"id": "serving-plugin-port-dump", "path": str(skills / "serving-plugin-port")}],
        },
    },
}
(ext / "campaign.json").write_text(json.dumps(campaign, indent=2) + "\n")
PY

export PYTHONPATH="${REPO_ROOT}/harness"
RUN_DIR="${EXT_DIR}/runs/demo-run"

echo ""
echo "==> Step 1/4: Validate external campaign config (check)"
python3 "${REPO_ROOT}/harness/run.py" check "${EXT_DIR}/campaign.json"

echo ""
echo "==> Step 2/4: Preview planned optimization flow (plan --pretty)"
python3 "${REPO_ROOT}/harness/run.py" plan "${EXT_DIR}/campaign.json" --pretty

echo ""
echo "==> Step 3/4: Run the full real controller flow (discover -> baseline -> capture -> block.* -> layer -> integrate -> round -> e2e)"
python3 "${REPO_ROOT}/harness/run.py" run "${EXT_DIR}/campaign.json" --run-dir "${RUN_DIR}"

echo ""
echo "==> Step 4/4: Display formatted flow progress dashboard (progress)"
python3 "${REPO_ROOT}/harness/run.py" progress "${RUN_DIR}"

echo ""
echo "Done! Inspect the generated artifacts:"
echo "  - Markdown flow report (with Mermaid DAG): ${RUN_DIR}/report.md"
echo "  - Selected winner manifest:                ${RUN_DIR}/winner.json"
echo "  - Frozen mock Hiker tasks & receipts:      ${RUN_DIR}/jobs/"
