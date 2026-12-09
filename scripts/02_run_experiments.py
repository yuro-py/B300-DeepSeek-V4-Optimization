import os
import json
import time
import subprocess
import requests
from pathlib import Path

import modal

from modal_common import (
    APP_NAME,
    MODEL_ID,
    WEIGHTS_PATH,
    WEIGHTS_MOUNT,
    ARTIFACTS_MOUNT,
    weights_vol,
    artifacts_vol,
    b300_trtllm_image,
    B300_GUARDRAILS,
)

app = modal.App(f"{APP_NAME}-experiments")

MODEL_NAME = "DeepSeek-V4-Flash-NVFP4"
PORT = 8000
SERVER_URL = f"http://127.0.0.1:{PORT}"


def run(cmd, *, check=True, log=None, timeout=None):
    print("\nCOMMAND:", " ".join(map(str, cmd)), flush=True)
    result = subprocess.run(
        cmd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
    )
    output = result.stdout or ""
    print(output[-12000:], flush=True)

    if log:
        Path(log).write_text(output)

    if check and result.returncode:
        raise RuntimeError(
            f"Command failed ({result.returncode}): {' '.join(map(str, cmd))}"
        )
    return result


def wait_server(timeout=900):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = requests.get(f"{SERVER_URL}/v1/models", timeout=5)
            if r.ok:
                print("[OK] TRT-LLM server ready", flush=True)
                return
        except requests.RequestException:
            pass
        time.sleep(5)
    raise TimeoutError("TRT-LLM server did not become ready.")


def aiprof(isl, osl, concurrency, label, artifact_dir):
    cmd = [
        "aiperf", "profile",
        "--model", WEIGHTS_PATH,
        "--tokenizer", WEIGHTS_PATH,
        "--endpoint-type", "chat",
        "--endpoint", "/v1/chat/completions",
        "--url", SERVER_URL,
        "--streaming",
        "--synthetic-input-tokens-mean", str(isl),
        "--synthetic-input-tokens-stddev", "0",
        "--output-tokens-mean", str(osl),
        "--output-tokens-stddev", "0",
        "--concurrency", str(concurrency),
        "--request-count", str(max(12, concurrency * 3)),
        "--warmup-request-count", "2",
        "--random-seed", "42",
        "--artifact-dir", artifact_dir,
        "--export-level", "records",
        "--ui", "simple",
    ]

    return run(cmd, log=f"{artifact_dir}/{label}.log", timeout=600)


def serve_config(block_size, topk, gvr, config_path):
    config = {
        "kv_cache_config": {
            "tokens_per_block": block_size,
            "free_gpu_memory_fraction": 0.55,
        },
        "max_batch_size": 32,
        "max_num_tokens": 8192,
        "sparse_attention_config": {
            "algorithm": "deepseek_v4",
            "index_topk": topk,
            "enable_heuristic_topk": gvr,
            "use_self_sampling_topk": True,
        },
    }
    Path(config_path).write_text(
        __import__("yaml").safe_dump(config, sort_keys=False)
    )


@app.function(
    image=b300_trtllm_image,
    volumes={
        WEIGHTS_MOUNT: weights_vol,
        ARTIFACTS_MOUNT: artifacts_vol,
    },
    **B300_GUARDRAILS,
)
def b300_smoke():
    """Experiment 2A: bare B300 smoke test, no model loading."""
    import torch

    out = Path(f"{ARTIFACTS_MOUNT}/exp2/smoke")
    out.mkdir(parents=True, exist_ok=True)

    print("[SMOKE] GPU information")
    run(["nvidia-smi"])

    script = "/tmp/b300_gemm_smoke.py"
    Path(script).write_text("""
import torch
assert torch.cuda.is_available()
device = "cuda"
a = torch.randn((4096,4096), device=device, dtype=torch.float16)
b = torch.randn((4096,4096), device=device, dtype=torch.float16)
for _ in range(5):
    c = a @ b
torch.cuda.synchronize()
print("GEMM OK", c.shape, c.dtype)
""")

    nsys = subprocess.run(
        [
            "nsys", "profile",
            "--trace=cuda,nvtx,osrt",
            "--gpu-metrics-device=all",
            "--force-overwrite=true",
            "-o", str(out / "b300_smoke"),
            "python", script,
        ],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    (out / "nsys_smoke.log").write_text(nsys.stdout or "")
    print(nsys.stdout[-8000:] if nsys.stdout else "")

    ncu = subprocess.run(
        [
            "ncu",
            "--metrics",
            "sm__throughput.avg.pct_of_peak_sustained_elapsed,"
            "dram__throughput.avg.pct_of_peak_sustained_elapsed",
            "--launch-count", "1",
            "--force-overwrite",
            "-o", str(out / "b300_smoke_ncu"),
            "python", script,
        ],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    (out / "ncu_smoke.log").write_text(ncu.stdout or "")
    print(ncu.stdout[-8000:] if ncu.stdout else "")

    if "ERR_NVGPUCTRPERM" in (ncu.stdout or ""):
        print("[FALLBACK] NCU hardware counters unavailable.")
        print("[FALLBACK] Continue with Nsight Systems and analytical analysis.")

    artifacts_vol.commit()
    print("[OK] B300 smoke artifacts committed.")


@app.function(
    image=b300_trtllm_image,
    volumes={
        WEIGHTS_MOUNT: weights_vol,
        ARTIFACTS_MOUNT: artifacts_vol,
    },
    **B300_GUARDRAILS,
)
def run_exp1_configuration(block_size: int, topk: int, gvr: bool):
    """Experiment 1: one bounded configuration per Modal GPU invocation."""
    import torch

    if not Path(f"{WEIGHTS_PATH}/config.json").exists():
        raise RuntimeError("Model checkpoint config.json missing.")

    tag = f"block{block_size}_topk{topk}_{'gvr' if gvr else 'default'}"
    out = Path(f"{ARTIFACTS_MOUNT}/exp1/{tag}")
    out.mkdir(parents=True, exist_ok=True)

    print(f"[EXP1] {tag}")
    print("[EXP1] GPU:", torch.cuda.get_device_name(0))

    config_path = "/tmp/trtllm_config.yaml"
    serve_config(block_size, topk, gvr, config_path)

    serve_cmd = [
        "trtllm-serve", WEIGHTS_PATH,
        "--backend", "pytorch",
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "--tp_size", "1",
        "--ep_size", "1",
        "--max_seq_len", "32768",
        "--custom_tokenizer", "deepseek_v4",
        "--config", config_path,
    ]

    server_log = open(out / "server.log", "w")
    server = subprocess.Popen(
        serve_cmd,
        stdout=server_log,
        stderr=subprocess.STDOUT,
    )

    try:
        wait_server()

        # Prefill: OSL=1, stddev=0; concurrency 1 and 4.
        for isl in (2048, 8192, 16384, 32768):
            for concurrency in (1, 4):
                label = f"prefill_isl{isl}_c{concurrency}"
                aiprof(
                    isl, 1, concurrency, label,
                    str(out / label),
                )

        # Decode: fixed ISL, OSL=256; concurrency 1, 8 and 32.
        for isl in (2048, 8192, 32768):
            for concurrency in (1, 8, 32):
                label = f"decode_isl{isl}_c{concurrency}"
                aiprof(
                    isl, 256, concurrency, label,
                    str(out / label),
                )

        # Record runtime configuration.
        (out / "configuration.json").write_text(json.dumps({
            "model": MODEL_ID,
            "gpu": "B300",
            "tensor_parallel_size": 1,
            "expert_parallel_size": 1,
            "max_seq_len": 32768,
            "tokens_per_block": block_size,
            "index_topk": topk,
            "enable_heuristic_topk": gvr,
            "use_self_sampling_topk": True,
        }, indent=2))

    finally:
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
        server_log.close()
        artifacts_vol.commit()
        print(f"[OK] Committed {tag}", flush=True)


@app.local_entrypoint()
def main():
    print("Starting Experiment 2A: B300 smoke test")
    b300_smoke.remote()

    # Billing checkpoint after smoke test.
    print("\n========== BILLING CHECKPOINT: SMOKE ==========")
    subprocess.run(["modal", "billing", "summary"], check=False)

    # Experiment 1: exact requested block sizes, Top-K widths,
    # default dispatcher and GVR dispatcher.
    configurations = [
        (block, topk, gvr)
        for block in (128, 256)
        for topk in (512, 1024, 2048)
        for gvr in (False, True)
    ]

    for block, topk, gvr in configurations:
        tag = f"block{block}_topk{topk}_gvr{gvr}"
        print(f"\n========== RUNNING {tag} ==========")

        run_exp1_configuration.remote(block, topk, gvr)

        print(f"\n========== BILLING CHECKPOINT: {tag} ==========")
        subprocess.run(["modal", "billing", "summary"], check=False)

    print("\n[COMPLETE] Experiment 1 configurations and smoke test finished.")
    print("Artifacts persisted in b300-exp-artifacts.")


@app.local_entrypoint()
def validate_first_attention_config():
    """Retry only the first attention configuration; no smoke test or sweep."""
    print("[VALIDATE] block128_topk512_default", flush=True)
    run_exp1_configuration.remote(128, 512, False)
    print("[VALIDATE] First attention configuration completed.", flush=True)
