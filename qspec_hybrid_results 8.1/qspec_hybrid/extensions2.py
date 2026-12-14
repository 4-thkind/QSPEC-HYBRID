"""Two more model families with native MTP, run after the revision study.

Gemma 4 12B (Google, dense, sliding plus global attention, official MTP assistant drafter)
EXAONE 4.5 33B (LG, dense, sliding plus global attention, built in MTP layer)

Same tasks, frozen inputs, calibration images, recipe rules, audits and timing protocol
as the Qwen runs. Neither model has gated linear attention, so the groups are D and A.
PROTOCOL is untouched. Every new policy lives here under its own name.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path

from . import extensions as ext
from . import quant, runtime
from .core import TASKS, atomic_json, read_json

FAMILIES = {
    "gemma": {
        "id": "google/gemma-4-12B-it", "revision": "43c9d014b231474fa7212dbb48a762566c2b255d",
        "assistant": ("google/gemma-4-12B-it-assistant", "46d4c6f13f0ac0ad827b915669b8df9b81c64c51"),
        "pixels": False, "need_gib": 60, "eval_per_task": 200,
        # Every layer is ordinary attention, so 16k context needs about 3.1 GiB of KV cache.
        "kv_gib": 8, "gpu_util": 0.85,
    },
    "exaone": {
        "id": "LGAI-EXAONE/EXAONE-4.5-33B", "revision": "570aa4b15a4f45ba1133072b45f50198f6e3b4fd",
        "assistant": None, "pixels": True, "need_gib": 120, "eval_per_task": 100,
        # 64 GiB of BF16 weights plus cache; a higher cap leaves room for activations and graphs.
        "kv_gib": 8, "gpu_util": 0.90,
    },
}
NEW_POLICIES = {"G0": (), "G1": ("D",), "G4": ("D", "A"), "X0": (), "X1": ("D",)}
FAMILY_OF = {"G": "gemma", "X": "exaone"}
RECIPE_OF = {"G1": "P1", "G4": "P4", "X1": "P1"}
ext.ALL_POLICIES.update(NEW_POLICIES)  # same dict object as quant.POLICIES
ext.EXPORT_MODULE = "qspec_hybrid.extensions2"
_ext_recipe = ext.ext_recipe


def recipe2(policy):
    if policy not in RECIPE_OF:
        return _ext_recipe(policy)
    value = quant.recipe(RECIPE_OF[policy])
    value["quantize"]["quant_cfg"].append({"quantizer_name": "*audio*", "enable": False})
    value["metadata"]["description"] = f"QSpec family run {policy} ({'+'.join(NEW_POLICIES[policy])})"
    return value


ext.ext_recipe = recipe2


def validate2(audits, policy, k):
    """ext.validate_runtime, but a family without gated linear attention has no G group."""
    needed = ("D", "A") if policy[0] in FAMILY_OF else ("D", "A", "G")
    if not audits:
        raise RuntimeError("No GPU precision audit returned")
    for audit in audits:
        if audit.get("kv_cache_dtype") != "torch.bfloat16":
            raise RuntimeError(f"KV storage is not BF16: {audit.get('kv_cache_dtype')}")
        if k and not audit["mtp_found"]:
            raise RuntimeError("MTP requested but no drafter model found")
        counts = {g: 0 for g in ("D", "A", "G")}
        for module in audit["modules"]:
            group = module["group"]
            if group in counts and module["scope"] == "target":
                counts[group] += 1
                if module["quantized"] != (group in ext.ALL_POLICIES[policy]):
                    raise RuntimeError(f"Wrong runtime precision: {module}")
                if module["quantized"]:
                    kernel = module.get("kernel", "NoneType")
                    if kernel == "NoneType" or any(x in kernel.lower() for x in ("emulation", "marlin")):
                        raise RuntimeError(f"Native low-bit kernel not established: {module}")
            elif module["quantized"]:
                raise RuntimeError(f"Protected module was quantized: {module}")
        if not all(counts[g] for g in needed):
            raise RuntimeError(f"Cannot establish runtime projection groups: {counts}")


runtime.validate_runtime = validate2
_command = ext.command
CURRENT = {"family": None, "assistant": None, "kv_gib": None}
LEARNED_KV = {}  # family -> budget that a retry proved necessary, reused by later sessions


def kv_needed(message):
    """GiB of KV cache vLLM said it needs, from its startup error, or None."""
    match = re.search(r"([0-9.]+) GiB KV cache is needed", message or "")
    return float(match.group(1)) if match else None


def command2(model, port, k, eager=False, smoke=False):
    args = _command(model, port, k, eager, smoke=smoke)
    family = CURRENT["family"]
    if family and not FAMILIES[family]["pixels"]:
        i = args.index("--mm-processor-kwargs")
        del args[i:i + 2]
    if family:
        # Qwen keeps the frozen 2 GiB budget. These families need a larger reservation, which
        # changes reserved memory only, not the work done per token.
        i = args.index("--kv-cache-memory-bytes")
        args[i + 1] = str(int((CURRENT["kv_gib"] or FAMILIES[family]["kv_gib"]) * 2**30))
        i = args.index("--gpu-memory-utilization")
        args[i + 1] = str(FAMILIES[family]["gpu_util"])
    if k and CURRENT["assistant"]:
        i = args.index("--speculative-config")
        args[i + 1] = json.dumps({"method": "mtp", "model": str(CURRENT["assistant"]), "num_speculative_tokens": k})
    return args


runtime.command = command2


PATTERNS = ["*.safetensors", "*.json", "*.txt", "*.model", "*.jinja", "*.tiktoken"]


def download(repo, revision, need_gib=0, root=None):
    from huggingface_hub import snapshot_download

    try:  # already complete in the cache: no disk check, no network
        return Path(snapshot_download(repo, revision=revision, allow_patterns=PATTERNS, local_files_only=True))
    except Exception:
        pass
    free = shutil.disk_usage(root or Path.home()).free / 2**30
    print(f"downloading {repo}", flush=True)
    if free < need_gib:
        raise RuntimeError(f"Only {free:.0f} GiB free; {repo} needs about {need_gib} GiB with its exports")
    try:
        return Path(snapshot_download(repo, revision=revision, allow_patterns=PATTERNS))
    except BaseException:
        # A failed (for example disk full) download must not keep its partial blobs, or there is
        # no room left to bundle the results that already finished.
        from huggingface_hub.constants import HF_HUB_CACHE

        shutil.rmtree(Path(HF_HUB_CACHE) / ("models--" + repo.replace("/", "--")), ignore_errors=True)
        raise


def family_base(root, family):
    spec = FAMILIES[family]
    path = download(spec["id"], spec["revision"], spec["need_gib"], root)
    if family == "exaone" and not any("mtp" in key.lower() for key in quant.tensor_index(path)):
        raise RuntimeError("EXAONE checkpoint has no MTP weights")
    assistant = download(*spec["assistant"]) if spec["assistant"] else None
    return path, assistant


class Families(ext.Extension):
    mode = "extend2"
    def plan(self):
        p = [("G0", ext.K), ("G0", 0), ("G1", 0), ("G1", ext.K), ("G4", ext.K), ("G4", 0),
             ("X0", 0), ("X0", ext.K), ("X1", ext.K), ("X1", 0)]
        return [f"{pol}:K{k}:fam" for pol, k in p]

    def model_for(self, policy):
        family = FAMILY_OF[policy[0]]
        spec = FAMILIES[family]
        base, assistant = family_base(self.root, family)
        CURRENT.update(family=family, assistant=assistant,
                       kv_gib=max(spec["kv_gib"], LEARNED_KV.get(family, 0)))
        if spec["pixels"]:
            os.environ.pop("QSPEC_NO_PIXEL_KWARGS", None)
        else:
            os.environ["QSPEC_NO_PIXEL_KWARGS"] = "1"
        return base if policy[1] == "0" else ext.ext_export(self.root, base, policy, spec["revision"])

    def start(self, model, policy, k):
        """ext.Extension.start, plus one automatic resize if vLLM reports the KV budget is short."""
        family = FAMILY_OF[policy[0]]
        for attempt in range(3):
            try:
                return super().start(model, policy, k)
            except ext.ServerStartError as error:
                need = kv_needed(str(error))
                if need is None or attempt == 2:
                    raise
                CURRENT["kv_gib"] = max(CURRENT["kv_gib"] * 2, math.ceil(need * 1.5) + 1)
                LEARNED_KV[family] = CURRENT["kv_gib"]
                print(f"{policy} K={k}: KV cache needs {need:.2f} GiB; retrying with {CURRENT['kv_gib']} GiB",
                      flush=True)

    def fam(self, server):
        family = FAMILY_OF[server.policy[0]]
        n = FAMILIES[family]["eval_per_task"]
        cohort = [c for t in TASKS for c in [x for x in self.prepared["evaluation"] if x["task"] == t][:n]]
        cohort_ids = {c["id"] for c in cohort}
        cohort += [c for c in self.timing if c["id"] not in cohort_ids]
        for rep in range(3):
            for case in (cohort if rep == 0 else self.timing):
                self.record(server, case, "fam", rep)
        ocr = [c for c in self.timing if c["task"] == "omnidoc_ocr"][:8]
        for case in ocr:  # forced length for per token and per step costs
            self.record(server, {**case, "max_tokens": 512}, "fam_forced", tag="L512",
                        extra={"ignore_eos": True, "min_tokens": 512})
        self.profile(server, "fam_ocr128", {**ocr[0], "max_tokens": 128})


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--export":
        quant.exporter_main(*(Path(x).resolve() for x in sys.argv[2:6]))
        return
    import argparse
    import signal
    import traceback

    from .core import PROTOCOL
    from .data import prepare
    from .runner import baseline, environment

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--mode", default="extend2")
    args = parser.parse_args()
    root = args.root.resolve()

    def interrupted(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    worker = None
    try:
        atomic_json(root / "protocol.json", PROTOCOL)
        identity = environment(root)
        atomic_json(root / "status.json", {"state": "running", "mode": "extend2", "stage": "checking frozen inputs"})
        prepared = prepare(root)
        base = baseline(root)  # Qwen tokenizer only feeds image token counting in shared helpers
        worker = Families(root, identity, prepared, base)
        worker.run()
    except KeyboardInterrupt:
        atomic_json(root / "status.json", {"state": "stopped", "mode": "extend2",
                                           "stage": "Stopped; completed requests retained"})
    except Exception as error:
        atomic_json(root / "status.json", {"state": "failed", "mode": "extend2", "stage": str(error)})
        traceback.print_exc()
        raise
    finally:
        if worker:
            worker.db.close()


if __name__ == "__main__":
    main()
