"""Independent hardware and KernelAgent adapters; no dependency on the controller.

Custom factories are ``plugin:/absolute/file.py:Factory`` or ``module:Factory``.
They receive the relevant configuration dict and implement the same duck-typed API.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

from .cell_driver import CELL_STAGES


def load_factory(reference, config):
    reference = reference.removeprefix("plugin:")
    module_name, factory = reference.rsplit(":", 1)
    if module_name.endswith(".py"):
        path = Path(module_name).resolve()
        name = "e2etool_plugin_" + hashlib.sha256(str(path).encode()).hexdigest()[:16]
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ValueError(f"cannot load plugin {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(module_name)
    return getattr(module, factory)(config)


def check_methods(adapter, names):
    for name in names:
        if not callable(getattr(adapter, name, None)):
            raise ValueError(f"adapter is missing method {name}")
    return adapter


class NvidiaHardware:
    name = "nvidia"

    def __init__(self, config):
        self.config = config

    def inventory(self):
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=15,
        )
        devices = []
        for line in out.strip().splitlines():
            idx, uuid, name, memory = (v.strip() for v in line.split(",", 3))
            devices.append(
                {
                    "id": int(idx),
                    "uuid": uuid,
                    "name": name,
                    "memory_used_mib": float(memory),
                    "busy_pids": [],
                    "available": True,
                }
            )
        apps = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
            text=True,
            timeout=15,
        )
        by_uuid = {d["uuid"]: d for d in devices}
        for line in apps.strip().splitlines():
            uuid, pid = (v.strip() for v in line.split(",", 1))
            if uuid in by_uuid:
                by_uuid[uuid]["busy_pids"].append(int(pid))
        for device in devices:
            device["available"] = not device["busy_pids"]
        return devices

    def environment(self, ids, managed=False):
        return {"CUDA_VISIBLE_DEVICES": "" if managed else ",".join(map(str, ids))}

    def container_args(self, ids):
        return ["--gpus", '"device=' + ",".join(map(str, ids)) + '"'] if ids else []

    def instructions(self):
        return (
            "NVIDIA/CUDA. Physical IDs are host indices; use provided environment/container args."
        )


class CommandHardware:
    """External inventory JSON supports ROCm, XPU, NPU, DCU, or remote allocations.

    The probe must prove id/available/busy_pids. No CUDA or Docker assumptions here.
    """

    def __init__(self, config):
        self.config = config
        self.name = config.get("name", "command")
        if not config.get("inventory_argv"):
            raise ValueError("command hardware needs inventory_argv")

    def inventory(self):
        result = subprocess.run(
            self.config["inventory_argv"],
            check=True,
            capture_output=True,
            text=True,
            timeout=self.config.get("probe_timeout_seconds", 15),
        )
        devices = json.loads(result.stdout)["devices"]
        if not isinstance(devices, list) or not devices:
            raise ValueError("inventory must contain a nonempty devices array")
        ids = []
        for device in devices:
            ids.append(str(device["id"]))
            if type(device.get("available")) is not bool or not isinstance(
                device.get("busy_pids"), list
            ):
                raise ValueError("inventory must explicitly declare availability and busy_pids")
            if device["available"] and device["busy_pids"]:
                raise ValueError("busy device cannot be available")
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate device ID in inventory")
        return devices

    def environment(self, ids, managed=False):
        values = "" if managed else ",".join(map(str, ids))
        return {
            name: value.replace("{devices}", values)
            for name, value in self.config.get("environment", {}).items()
        }

    def container_args(self, ids):
        return (
            [
                arg.replace("{devices}", ",".join(map(str, ids)))
                for arg in self.config.get("container_argv", [])
            ]
            if ids
            else []
        )

    def instructions(self):
        return self.config.get(
            "instructions", "Use only the provided device environment and runtime arguments."
        )


def get_hardware(config):
    kind = config.get("kind")
    if not kind:
        raise ValueError("hardware.kind is required: nvidia, command, or a plugin factory")
    if kind == "nvidia":
        adapter = NvidiaHardware(config)
    elif kind == "command":
        adapter = CommandHardware(config)
    else:
        adapter = load_factory(kind, config)
    return check_methods(adapter, ("inventory", "environment", "container_args", "instructions"))


class GenericOptimizer:
    """KernelAgent-independent authoritative receipt, without ledger CSV/tar conventions."""

    name = "generic"

    def __init__(self, config):
        self.config = config
        self.managed_gpus = bool(config.get("managed_devices", False))
        self.registration_paths = tuple(config.get("registration_paths", ()))
        stages = config.get("unconfirmed_stages", [])
        if not isinstance(stages, list) or not set(stages) <= set(CELL_STAGES):
            raise ValueError(f"optimizer.unconfirmed_stages must be a list drawn from {CELL_STAGES}")
        self.unconfirmed_stages = frozenset(stages)

    def request_fields(self):
        return {"optimizer_python": self.config["python"]} if "python" in self.config else {}

    def check_platform(self, hardware):
        supported = self.config.get("platforms")
        if not supported or hardware.name not in supported:
            raise ValueError(f"optimizer must explicitly support platform {hardware.name}")

    def instructions(self):
        return self.config.get(
            "instructions",
            (
                "Inspect this KernelAgent's native task, launch, judge and export APIs. Automatically "
                "build the model/task adapter in the private checkout. Use its independent evaluator "
                "and normalize the evaluator's real results to the generic receipt contract. "
                "Do not fabricate evaluator output. Honor assigned devices and managed_devices ownership."
            ),
        )

    def result_contract(self):
        return (
            "Generic: evaluations=[{task_id,receipt:{path,sha256}}], kernel_exports=[{path,sha256}]. "
            "Each immutable receipt from the independent evaluator has schema_version=1, "
            "source='authoritative', task_id, submission_id, benchmarks_sha, precision_sha "
            "(canonical digest of the frozen precision_contract), workload_results="
            "[{workload_id,passed:true,baseline_ms,kernel_ms}], and exports=[{path,sha256}]. "
            "Keep the native evaluator output as a hashed raw artifact as well."
        )

    def validate(self, result, request, base):
        from .config import digest, read_json
        from .evidence import artifact_path, number, require

        if "evaluations" not in result and request["stage"] in self.unconfirmed_stages:
            # integrate and the e2e accept gate confirm these patches instead of an evaluator.
            verdict = str((result.get("best") or {}).get("verdict", ""))
            require(
                verdict.startswith("unconfirmed"),
                f"generic {request['stage']} result has neither evaluator receipts nor an "
                "unconfirmed verdict",
            )
            require(result.get("kernel_exports"), "generic kernel exports missing")
            for export in result["kernel_exports"]:
                artifact_path(export, base)
            return
        require(
            "evaluations" in result,
            f"generic {request['stage']} result has no evaluations; list the stage in "
            "optimizer.unconfirmed_stages if integrate and e2e confirm its patches",
        )
        evaluations = result["evaluations"]
        contracts = {c["task_id"]: c for c in request["task_contracts"]}
        require(len(evaluations) == len(contracts), "missing generic task evaluations")
        require({e["task_id"] for e in evaluations} == set(contracts), "wrong generic task IDs")
        hashes = set()
        for evaluation in evaluations:
            receipt_path = artifact_path(evaluation["receipt"], base)
            receipt = read_json(receipt_path)
            require(
                receipt.get("simulated", False) is request["simulate"],
                "generic receipt simulation mismatch",
            )
            contract = contracts[evaluation["task_id"]]
            require(
                receipt.get("schema_version") == 1 and receipt.get("source") == "authoritative",
                "generic result must come from an independent evaluator",
            )
            require(
                receipt.get("task_id") == contract["task_id"] and receipt.get("submission_id"),
                "generic submission identity missing or mismatched",
            )
            require(
                receipt.get("benchmarks_sha") == contract["benchmarks_sha"],
                "generic benchmark changed",
            )
            require(
                receipt.get("precision_sha") == digest(contract["precision_contract"]),
                "generic precision changed",
            )
            rows = receipt["workload_results"]
            require(
                len(rows) == len(contract["workload_ids"])
                and {r["workload_id"] for r in rows} == set(contract["workload_ids"]),
                "generic workload coverage incomplete or duplicated",
            )
            for row in rows:
                require(row.get("passed") is True, "generic correctness failed")
                number(row["baseline_ms"], "baseline_ms", strict=True)
                number(row["kernel_ms"], "kernel_ms", strict=True)
            for export in receipt["exports"]:
                artifact_path(export, receipt_path.parent)
                hashes.add(export["sha256"])
        require(result.get("kernel_exports"), "generic kernel exports missing")
        for export in result["kernel_exports"]:
            artifact_path(export, base)
            require(export["sha256"] in hashes, "unjudged generic export")


def get_optimizer(config):
    kind = config.get("kind")
    if not kind:
        raise ValueError("optimizer.kind is required: kda, hiker, generic, or a plugin factory")
    if kind == "kda":
        try:
            from .kda import KdaOptimizer
        except ModuleNotFoundError as exc:
            raise ValueError(
                "built-in kda optimizer adapter is not bundled; use hiker, generic, "
                "or a plugin:/path/file.py:Factory"
            ) from exc

        adapter = KdaOptimizer(config)
    elif kind == "hiker":
        from .hiker import HikerOptimizer

        adapter = HikerOptimizer(config)
    elif kind == "generic":
        adapter = GenericOptimizer(config)
    else:
        adapter = load_factory(kind, config)
    if type(getattr(adapter, "managed_gpus", None)) is not bool:
        raise ValueError("optimizer must explicitly declare managed_gpus ownership")
    paths = getattr(adapter, "registration_paths", None)
    if not isinstance(paths, (list, tuple)) or not all(isinstance(p, str) and p for p in paths):
        raise ValueError("optimizer must declare registration_paths a tuning commit may touch")
    return check_methods(
        adapter, ("check_platform", "instructions", "result_contract", "validate", "request_fields")
    )
