"""CPU checks for the two extra model families."""
import json

from qspec_hybrid import core, quant


def test_family_policies_do_not_touch_protocol():
    from qspec_hybrid import extensions as ext
    from qspec_hybrid import extensions2 as e2

    assert core.digest(core.PROTOCOL) == "9a6daff6ec06e087424c47d32d78420fa26de81c4de6735b5d7cdfa399f3ca6a"
    assert "G1" in quant.POLICIES and "G1" not in core.POLICIES
    for policy in core.POLICIES:
        assert ext.ext_recipe(policy)["quantize"] == quant.recipe(policy)["quantize"]
    g4 = ext.ext_recipe("G4")["quantize"]["quant_cfg"]
    assert g4[:-1] == quant.recipe("P4")["quantize"]["quant_cfg"]
    assert g4[-1] == {"quantizer_name": "*audio*", "enable": False}
    assert ext.EXPORT_MODULE == "qspec_hybrid.extensions2"


def test_classify_family_names():
    assert quant.classify("model.language_model.layers.0.mlp.gate_proj.weight") == "D"
    assert quant.classify("model.language_model.layers.3.self_attn.q_proj.weight") == "A"
    assert quant.classify("model.visual.blocks.0.mlp.gate_proj.weight") == "protected"
    assert quant.classify("model.audio_tower.layers.0.mlp.gate_proj.weight") == "protected"
    assert quant.classify("language_model.model.layers.0.mlp.gate_up_proj") == "D"


def test_validate_without_linear_attention():
    from qspec_hybrid import extensions2 as e2

    def module(group, quantized):
        return {"scope": "target", "group": group, "quantized": quantized, "kernel": "CutlassFp8"}
    audit = {"kv_cache_dtype": "torch.bfloat16", "mtp_found": True,
             "modules": [module("D", True), module("A", False), module("protected", False)]}
    e2.validate2([audit], "G1", 2)
    try:
        e2.validate2([audit], "G4", 2)
        raise AssertionError("A should be quantized under G4")
    except RuntimeError:
        pass


def test_command_for_gemma_and_exaone():
    from qspec_hybrid import extensions2 as e2

    e2.CURRENT.update(family="gemma", assistant="/x/assistant")
    args = e2.runtime.command("/m", 8000, 2)
    assert "--mm-processor-kwargs" not in args
    spec = json.loads(args[args.index("--speculative-config") + 1])
    assert spec == {"method": "mtp", "model": "/x/assistant", "num_speculative_tokens": 2}
    e2.CURRENT.update(family="exaone", assistant=None)
    args = e2.runtime.command("/m", 8000, 2)
    assert "--mm-processor-kwargs" in args
    assert json.loads(args[args.index("--speculative-config") + 1]) == {"method": "mtp", "num_speculative_tokens": 2}
    e2.CURRENT.update(family=None, assistant=None)


def test_external_drafter_only_for_gemma():
    assert {"G0", "G1", "G4"} == quant.EXTERNAL_DRAFTER_POLICIES
    assert not ({"P0", "P1", "P7", "S1", "X1"} & quant.EXTERNAL_DRAFTER_POLICIES)


REAL_LOG = """(EngineCore pid=3775) ERROR 11-10 07:13:18 [core.py:1433]   File "kv_cache_utils.py", line 925, in _check_enough_kv_cache_memory
(EngineCore pid=3775) ERROR 11-10 07:13:18 [core.py:1433]     raise ValueError(
(EngineCore pid=3775) ERROR 11-10 07:13:18 [core.py:1433] ValueError: To serve at least one request with the model's max seq len (16384), (3.07 GiB KV cache is needed, which is larger than the available KV cache memory (2.0 GiB). Based on the available memory, the estimated maximum model length is 6208.
Process EngineCore:
RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {}
"""


def test_root_cause_finds_real_error_not_wrapper(tmp_path):
    from qspec_hybrid import extensions as ext

    log = tmp_path / "server.log"
    log.write_text(REAL_LOG)
    cause = ext.root_cause(log)
    assert cause.startswith("ValueError: To serve at least one request")
    assert "Engine core initialization failed" not in cause
    assert ext.root_cause(tmp_path / "missing.log") is None


def test_kv_needed_parses_vllm_message():
    from qspec_hybrid import extensions2 as e2

    assert e2.kv_needed(REAL_LOG) == 3.07
    assert e2.kv_needed("NotImplementedError: something else") is None


def test_family_kv_budget_and_qwen_untouched():
    from qspec_hybrid import core
    from qspec_hybrid import extensions2 as e2

    def value(args, flag):
        return args[args.index(flag) + 1]

    e2.CURRENT.update(family=None, assistant=None, kv_gib=None)
    qwen = e2.runtime.command("/m", 8000, 2)
    assert value(qwen, "--kv-cache-memory-bytes") == str(core.PROTOCOL["kv_cache_bytes"])
    assert value(qwen, "--gpu-memory-utilization") == "0.85"
    for family, util in (("gemma", "0.85"), ("exaone", "0.9")):
        e2.CURRENT.update(family=family, assistant=None, kv_gib=e2.FAMILIES[family]["kv_gib"])
        args = e2.runtime.command("/m", 8000, 0)
        assert int(value(args, "--kv-cache-memory-bytes")) == 8 * 2**30 > 3.07 * 2**30
        assert value(args, "--gpu-memory-utilization") == util
    e2.CURRENT.update(family=None, assistant=None, kv_gib=None)


def test_failed_export_leaves_no_partial_directory(tmp_path, monkeypatch):
    import subprocess

    from qspec_hybrid import extensions as ext
    from qspec_hybrid.core import atomic_json

    (tmp_path / "data").mkdir()
    atomic_json(tmp_path / "data" / "prepared.json", {"calibration": []})

    def boom(*a, **k):
        raise subprocess.CalledProcessError(1, "export")

    monkeypatch.setattr(ext.subprocess, "run", boom)
    monkeypatch.setattr(ext.shutil, "disk_usage", lambda p: type("U", (), {"free": 10**13})())
    try:
        ext.ext_export(tmp_path, tmp_path / "base", "G1", "rev")
        raise AssertionError("export should have failed")
    except subprocess.CalledProcessError:
        pass
    assert not [p for p in (tmp_path / "models").iterdir()], "partial export directory left behind"
