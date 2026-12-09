import os
import json
import time
import shutil
import subprocess
from pathlib import Path
import modal
from modal_common import (
    APP_NAME,
    MODEL_ID,
    WEIGHTS_MOUNT,
    WEIGHTS_PATH,
    ARTIFACTS_MOUNT,
    b300_trtllm_image,
    weights_vol,
    artifacts_vol,
    B300_GUARDRAILS,
)

app = modal.App(f"{APP_NAME}-lab")
PORT = 8000

CORRECTNESS_PROMPTS = [
    "Prove that sqrt(2) is irrational in 4 concise bullet points.",
    "Explain why paged KV caching reduces memory fragmentation compared to contiguous allocation in 3 sentences.",
]


def prepare_clean_tokenizer_dir(
    src: str = WEIGHTS_PATH, dst: str = "/tmp/deepseek_v4_tokenizer"
) -> str:
    dst_path = Path(dst)
    if dst_path.exists():
        shutil.rmtree(dst_path)
    dst_path.mkdir(parents=True, exist_ok=True)
    for item in Path(src).iterdir():
        if (
            item.name == "config.json"
            or item.suffix == ".safetensors"
            or item.name.endswith(".safetensors.index.json")
        ):
            continue
        os.symlink(item, dst_path / item.name)
    return str(dst_path)


def build_cache_env() -> dict:
    cache_root = Path(f"{ARTIFACTS_MOUNT}/.cache")
    for sub in ("flashinfer", "triton", "nv"):
        (cache_root / sub).mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["FLASHINFER_WORKSPACE_BASE"] = str(cache_root / "flashinfer")
    env["TRITON_CACHE_DIR"] = str(cache_root / "triton")
    env["CUDA_CACHE_PATH"] = str(cache_root / "nv")
    return env


def build_trtllm_config(block_size: int, topk: int, gvr: bool) -> dict:
    return {
        "kv_cache_config": {
            "tokens_per_block": block_size,
            "free_gpu_memory_fraction": 0.70,
        },
        "max_batch_size": 32,
        "max_num_tokens": 33792,
        "enable_chunked_prefill": False,
        "cuda_graph_config": {
            "batch_sizes": [1, 4, 8, 16, 32],
            "enable_padding": True,
        },
        "sparse_attention_config": {
            "algorithm": "deepseek_v4",
            "index_topk": topk,
            "enable_heuristic_topk": gvr,
            "use_self_sampling_topk": True,
        },
    }


def wait_server_or_die(
    proc: subprocess.Popen,
    timeout_s: int = 900,
    log_path: Path | None = None,
) -> str:
    import requests

    start = time.time()
    deadline = start + timeout_s
    last_heartbeat = start
    while time.time() < deadline:
        rc = proc.poll()
        if rc is not None:
            raise RuntimeError(f"trtllm-serve exited early with code {rc}. Check server.log.")
        try:
            m = requests.get(f"http://127.0.0.1:{PORT}/v1/models", timeout=5)
            if m.ok:
                data = m.json().get("data", [])
                elapsed = int(time.time() - start)
                print(f"[OK] TRT-LLM server ready in {elapsed}s", flush=True)
                return data[0]["id"] if data else WEIGHTS_PATH
        except requests.RequestException:
            pass
        now = time.time()
        if now - last_heartbeat >= 30:
            elapsed = int(now - start)
            tail_line = ""
            if log_path and log_path.is_file():
                lines = [ln.strip() for ln in log_path.read_text(errors="ignore").splitlines() if ln.strip()]
                if lines:
                    tail_line = f" | {lines[-1][-120:]}"
            print(f"[WAIT {elapsed}s/{timeout_s}s] Waiting for trtllm-serve...{tail_line}", flush=True)
            last_heartbeat = now
        time.sleep(5)
    raise TimeoutError(f"trtllm-serve did not become ready within {timeout_s}s.")


# ---------------------------------------------------------------------------
# 1. EXPERIMENT 1 — Single bounded attention configuration per B300 call
# ---------------------------------------------------------------------------
@app.function(
    image=b300_trtllm_image,
    volumes={WEIGHTS_MOUNT: weights_vol, ARTIFACTS_MOUNT: artifacts_vol},
    **B300_GUARDRAILS,
)
def run_exp1(block_size: int, topk: int, gvr: bool, full_isl_sweep: bool):
    import yaml
    import torch
    import requests
    from aiperf.common.tokenizer import Tokenizer

    tag = f"block{block_size}_topk{topk}_{'gvr' if gvr else 'default'}"
    out_dir = Path(f"{ARTIFACTS_MOUNT}/exp1/{tag}")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[EXP1] Starting {tag} | GPU={torch.cuda.get_device_name(0)}", flush=True)

    tok_dir = prepare_clean_tokenizer_dir()
    _ = Tokenizer.from_pretrained(tok_dir)
    print(f"[EXP1] Tokenizer preflight OK: {tok_dir}", flush=True)

    srv_env = build_cache_env()
    cfg = build_trtllm_config(block_size, topk, gvr)
    cfg_path = "/tmp/trtllm_config.yaml"
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    server_log = open(out_dir / "server.log", "w")
    dmon_log = open(out_dir / "nvidia_smi_dmon.log", "w")

    dmon_proc = subprocess.Popen(
        ["nvidia-smi", "dmon", "-s", "pucm", "-d", "1"],
        stdout=dmon_log,
        stderr=subprocess.STDOUT,
    )
    server_proc = subprocess.Popen(
        [
            "trtllm-serve", WEIGHTS_PATH,
            "--backend", "pytorch",
            "--host", "127.0.0.1",
            "--port", str(PORT),
            "--tp_size", "1",
            "--ep_size", "1",
            "--max_seq_len", "33792",
            "--custom_tokenizer", "deepseek_v4",
            "--config", cfg_path,
        ],
        env=srv_env,
        stdout=server_log,
        stderr=subprocess.STDOUT,
    )

    try:
        served_model = wait_server_or_die(server_proc, timeout_s=900, log_path=out_dir / "server.log")
        # Persist freshly built JIT caches immediately
        artifacts_vol.commit()
        print(f"[EXP1] TRT-LLM server ready for {tag} (model={served_model})", flush=True)

        # 1. Deterministic correctness / quality regression check
        correctness = []
        for prompt in CORRECTNESS_PROMPTS:
            r = requests.post(
                f"http://127.0.0.1:{PORT}/v1/chat/completions",
                json={
                    "model": served_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                    "max_tokens": 128,
                },
                timeout=120,
            )
            r.raise_for_status()
            correctness.append({"prompt": prompt, "response": r.json()})
        (out_dir / "correctness.json").write_text(json.dumps(correctness, indent=2))
        print("[EXP1] Correctness check saved.", flush=True)

        def run_aiperf(isl: int, osl: int, conc: int, reqs: int, warmup: int, label: str):
            sub_dir = out_dir / label
            sub_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                "aiperf", "profile",
                "--model", served_model,
                "--tokenizer", tok_dir,
                "--endpoint-type", "chat",
                "--endpoint", "/v1/chat/completions",
                "--url", f"http://127.0.0.1:{PORT}",
                "--streaming",
                "--no-server-metrics",
                "--synthetic-input-tokens-mean", str(isl),
                "--synthetic-input-tokens-stddev", "0",
                "--output-tokens-mean", str(osl),
                "--output-tokens-stddev", "0",
                "--concurrency", str(conc),
                "--request-count", str(reqs),
                "--warmup-request-count", str(warmup),
                "--random-seed", "42",
                "--artifact-dir", str(sub_dir),
                "--export-level", "records",
                "--ui", "simple",
            ]
            if osl > 1:
                cmd.extend(["--extra-inputs", "ignore_eos:true"])
            print(f"[EXP1] Running {label} (ISL={isl}, OSL={osl}, c={conc})...", flush=True)
            with open(sub_dir / f"{label}.log", "w") as lf:
                proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=600)
            if proc.returncode != 0:
                tail = (sub_dir / f"{label}.log").read_text()[-2000:]
                raise RuntimeError(f"AIPerf failed on {label} (rc={proc.returncode}):\n{tail}")

        # 2. Pure Prefill sweep (OSL=1)
        prefill_isls = (2048, 8192, 16384, 32768) if full_isl_sweep else (8192, 16384)
        for isl in prefill_isls:
            run_aiperf(isl, 1, 1, 6, 2, f"prefill_isl{isl}_c1")
            run_aiperf(isl, 1, 4, 8, 2, f"prefill_isl{isl}_c4")

        # 3. Pure Decode sweep (OSL=256)
        decode_isls = (2048, 8192, 32768) if full_isl_sweep else (8192,)
        for isl in decode_isls:
            run_aiperf(isl, 256, 1, 4, 1, f"decode_isl{isl}_c1")
            run_aiperf(isl, 256, 8, 16, 2, f"decode_isl{isl}_c8")
            run_aiperf(isl, 256, 32, 32, 4, f"decode_isl{isl}_c32")

        (out_dir / "configuration.json").write_text(
            json.dumps(
                {
                    "model": MODEL_ID,
                    "served_model": served_model,
                    "gpu": torch.cuda.get_device_name(0),
                    "max_seq_len": 33792,
                    "full_isl_sweep": full_isl_sweep,
                    **cfg,
                },
                indent=2,
            )
        )
        print(f"[OK] Completed Experiment 1: {tag}", flush=True)
    finally:
        for p in (server_proc, dmon_proc):
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
        server_log.close()
        dmon_log.close()
        artifacts_vol.commit()


# ---------------------------------------------------------------------------
# 2. CPU-ONLY EXP2 VERIFICATION (0 GPU HOURS, ~$0.001)
# ---------------------------------------------------------------------------
@app.function(
    image=b300_trtllm_image,
    cpu=2.0,
    memory=8192,
    timeout=180,
    scaledown_window=5,
    volumes={WEIGHTS_MOUNT: weights_vol},
)
def verify_exp2_cpu():
    import sys, glob
    stubs = glob.glob("/usr/local/cuda*/targets/*/lib/stubs/libcuda.so")
    assert stubs, "No CUDA stub libcuda.so found"
    stub_dir = Path("/tmp/cuda_stub")
    stub_dir.mkdir(parents=True, exist_ok=True)
    link = stub_dir / "libcuda.so.1"
    if link.exists() or link.is_symlink():
        link.unlink()
    os.symlink(stubs[0], link)

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{stub_dir}:{env.get('LD_LIBRARY_PATH', '')}"

    # Verify nsys & ncu flags exist
    nsys_help = subprocess.check_output(["nsys", "profile", "--help"], text=True)
    for flg in ("--trace-fork-before-exec", "--cuda-graph-trace", "--capture-range-end"):
        assert flg in nsys_help, f"Missing nsys flag: {flg}"
    ncu_help = subprocess.check_output(["ncu", "--help"], text=True)
    for flg in ("--profile-from-start", "--target-processes", "--replay-mode", "--set"):
        assert flg in ncu_help, f"Missing ncu flag: {flg}"
    print("[OK] nsys & ncu CLI flags verified.", flush=True)

    # Verify TensorRT-LLM /start_profile, TLLM_PROFILE_START_STOP, and Exp2 TorchLlmArgs
    tok_dir = prepare_clean_tokenizer_dir()
    code = f"""
import pathlib
import tensorrt_llm
from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
from tensorrt_llm.llmapi import KvCacheConfig

pkg = pathlib.Path(tensorrt_llm.__file__).parent
has_start = any("/start_profile" in f.read_text(errors="ignore") for f in pkg.rglob("*.py"))
has_env = any("TLLM_PROFILE_START_STOP" in f.read_text(errors="ignore") for f in pkg.rglob("*.py"))
print(f"[OK] trtllm-serve /start_profile found={{has_start}}, TLLM_PROFILE_START_STOP found={{has_env}}")
assert has_start, "/start_profile endpoint not found in tensorrt_llm"
assert has_env, "TLLM_PROFILE_START_STOP not found in tensorrt_llm"

_ = TorchLlmArgs(
    model={WEIGHTS_PATH!r},
    tokenizer={tok_dir!r},
    backend="pytorch",
    trust_remote_code=True,
    max_seq_len=8192,
    max_batch_size=1,
    enable_autotuner=False,
    kv_cache_config=KvCacheConfig(tokens_per_block=128, free_gpu_memory_fraction=0.70),
    cuda_graph_config=None,
    custom_tokenizer="deepseek_v4",
    sparse_attention_config={{
        "algorithm": "deepseek_v4",
        "index_topk": 1024,
        "enable_heuristic_topk": True,
        "use_self_sampling_topk": True,
    }},
)
print("[OK] Exp2 offline TorchLlmArgs (enable_autotuner=False) validated.")
"""
    subprocess.run([sys.executable, "-c", code], env=env, check=True)
    print("[PASS] EXP2 CPU VERIFICATION PASSED (0 GPU HOURS).", flush=True)


# ---------------------------------------------------------------------------
# 3. EXPERIMENT 2A — 45-second Bare B300 Profiler Smoke Test (~$0.15)
# ---------------------------------------------------------------------------
@app.function(
    image=b300_trtllm_image,
    volumes={ARTIFACTS_MOUNT: artifacts_vol},
    **{**B300_GUARDRAILS, "timeout": 300},
)
def run_exp2_smoke():
    out_dir = Path(f"{ARTIFACTS_MOUNT}/smoke")
    out_dir.mkdir(parents=True, exist_ok=True)
    gemm_py = Path("/tmp/smoke_gemm.py")
    gemm_py.write_text(
        "import torch\n"
        "print('GPU:', torch.cuda.get_device_name(0), 'CC:', torch.cuda.get_device_capability(0))\n"
        "a = torch.randn((4096, 4096), device='cuda', dtype=torch.bfloat16)\n"
        "b = torch.randn((4096, 4096), device='cuda', dtype=torch.bfloat16)\n"
        "for _ in range(3):\n"
        "    c = torch.matmul(a, b)\n"
        "torch.cuda.synchronize()\n"
        "print('Checksum:', float(c[0, 0]))\n"
    )

    subprocess.run(
        [
            "nsys", "profile",
            "--trace=cuda,nvtx,osrt",
            "--force-overwrite=true",
            "-o", str(out_dir / "smoke_nsys"),
            "python3", str(gemm_py),
        ],
        check=True,
    )
    print("[NSYS_OK] Basic nsys CUDA/NVTX timeline works on Modal B300.", flush=True)

    ncu_res = subprocess.run(
        [
            "ncu",
            "--metrics", "sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed",
            "--launch-count", "1",
            "--csv",
            "python3", str(gemm_py),
        ],
        capture_output=True,
        text=True,
    )
    combined = ncu_res.stdout + "\n" + ncu_res.stderr
    (out_dir / "smoke_ncu.csv").write_text(combined)
    print(combined, flush=True)
    artifacts_vol.commit()

    if ncu_res.returncode == 0 and "ERR_NVGPUCTRPERM" not in combined:
        print("[NCU_OK] B300 hardware PMU counters accessible — cleared to run exp2_ncu.", flush=True)
    else:
        print("[NCU_BLOCKED] PMU access restricted (ERR_NVGPUCTRPERM) — run exp2_nsys only and skip exp2_ncu.", flush=True)


# ---------------------------------------------------------------------------
# 4. EXPERIMENT 2B — Nsight Systems Timeline via /start_profile (CUDA_PROFILER)
# ---------------------------------------------------------------------------
@app.function(
    image=b300_trtllm_image,
    volumes={WEIGHTS_MOUNT: weights_vol, ARTIFACTS_MOUNT: artifacts_vol},
    **B300_GUARDRAILS,
)
def run_exp2_nsys(block_size: int = 128, topk: int = 1024, gvr: bool = True):
    import yaml
    import requests
    from concurrent.futures import ThreadPoolExecutor

    out_dir = Path(f"{ARTIFACTS_MOUNT}/exp2/nsys")
    out_dir.mkdir(parents=True, exist_ok=True)
    srv_env = build_cache_env()

    cfg = build_trtllm_config(block_size, topk, gvr)
    cfg["max_num_tokens"] = 8192
    cfg["cuda_graph_config"] = {"batch_sizes": [1, 4], "enable_padding": True}
    cfg_path = "/tmp/exp2_nsys_cfg.yaml"
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    server_log = open(out_dir / "nsys_server.log", "w")
    dmon_log = open(out_dir / "nvidia_smi_dmon.log", "w")
    rep_base = str(out_dir / "exp2_deepseek_v4")

    dmon_proc = subprocess.Popen(
        ["nvidia-smi", "dmon", "-s", "pucm", "-d", "1"],
        stdout=dmon_log,
        stderr=subprocess.STDOUT,
    )
    server_proc = subprocess.Popen(
        [
            "nsys", "profile",
            "--trace=cuda,nvtx,osrt",
            "--trace-fork-before-exec=true",
            "--cuda-graph-trace=node",
            "--capture-range=cudaProfilerApi",
            "--capture-range-end=stop-shutdown",
            "--force-overwrite=true",
            "-o", rep_base,
            "trtllm-serve", WEIGHTS_PATH,
            "--backend", "pytorch",
            "--host", "127.0.0.1",
            "--port", str(PORT),
            "--tp_size", "1",
            "--ep_size", "1",
            "--num_serve_frontends", "1",
            "--max_seq_len", "8192",
            "--custom_tokenizer", "deepseek_v4",
            "--config", cfg_path,
        ],
        env=srv_env,
        stdout=server_log,
        stderr=subprocess.STDOUT,
    )

    try:
        served_model = wait_server_or_die(server_proc, timeout_s=900, log_path=out_dir / "nsys_server.log")
        print(f"[EXP2-NSYS] Server ready (model={served_model}). Running warmup...", flush=True)

        # Warmup (excluded from nsys capture)
        for _ in range(2):
            requests.post(
                f"http://127.0.0.1:{PORT}/v1/chat/completions",
                json={
                    "model": served_model,
                    "messages": [{"role": "user", "content": "Warmup Blackwell SM103."}],
                    "max_tokens": 16,
                    "temperature": 0.0,
                },
                timeout=120,
            ).raise_for_status()

        # Trigger CUDA_PROFILER-only capture (no Kineto CUPTI conflict)
        print("[EXP2-NSYS] Triggering POST /start_profile (activities=['CUDA_PROFILER'])...", flush=True)
        r_start = requests.post(
            f"http://127.0.0.1:{PORT}/start_profile",
            json={"activities": ["CUDA_PROFILER"]},
            timeout=60,
        )
        r_start.raise_for_status()
        print("[EXP2-NSYS] /start_profile response:", r_start.text, flush=True)

        # Phase 1: Single-stream long prefill (~2.5K tokens) + 15 decode tokens (x2)
        long_prompt = "Blackwell SM103 DeepSeek-V4 sparse attention profiling token. " * 256
        for i in range(2):
            requests.post(
                f"http://127.0.0.1:{PORT}/v1/chat/completions",
                json={
                    "model": served_model,
                    "messages": [{"role": "user", "content": f"[single-{i}] " + long_prompt}],
                    "max_tokens": 15,
                    "temperature": 0.0,
                },
                timeout=180,
            ).raise_for_status()

        # Phase 2: Batch=4 concurrent decode to capture CUDA graph replay density
        med_prompt = "DeepSeek-V4 Blackwell batched decode profiling token. " * 128
        def send_batch_req(idx: int):
            r = requests.post(
                f"http://127.0.0.1:{PORT}/v1/chat/completions",
                json={
                    "model": served_model,
                    "messages": [{"role": "user", "content": f"[batch-{idx}] " + med_prompt}],
                    "max_tokens": 20,
                    "temperature": 0.0,
                },
                timeout=180,
            )
            r.raise_for_status()

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(send_batch_req, range(4)))

        print("[EXP2-NSYS] Triggering POST /stop_profile...", flush=True)
        try:
            r_stop = requests.post(f"http://127.0.0.1:{PORT}/stop_profile", timeout=60)
            print("[EXP2-NSYS] /stop_profile response:", r_stop.status_code, r_stop.text, flush=True)
        except requests.RequestException as exc:
            print(f"[EXP2-NSYS] /stop_profile closed as nsys stop-shutdown finalized target: {exc}", flush=True)

        print("[EXP2-NSYS] Waiting for nsys to flush .nsys-rep...", flush=True)
        try:
            server_proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            server_proc.terminate()
            server_proc.wait(timeout=60)
    finally:
        for proc in (server_proc, dmon_proc):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        server_log.close()
        dmon_log.close()

    reps = sorted(out_dir.glob("exp2_deepseek_v4*.nsys-rep"))
    if not reps or reps[0].stat().st_size == 0:
        artifacts_vol.commit()
        raise RuntimeError(f"No non-empty .nsys-rep found in {out_dir}. Check nsys_server.log.")
    rep_file = str(reps[0])
    print(f"[EXP2-NSYS] Found report: {rep_file} ({reps[0].stat().st_size / 1e6:.2f} MB)", flush=True)

    for report, required in (("cuda_gpu_kern_sum", True), ("cuda_api_sum", True), ("nvtx_sum", False)):
        res = subprocess.run(
            ["nsys", "stats", "--report", report, "--format", "csv", rep_file],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and res.stdout.strip():
            (out_dir / f"{report}.csv").write_text(res.stdout)
            print(f"[OK] Exported {report}.csv", flush=True)
        elif required:
            artifacts_vol.commit()
            raise RuntimeError(f"nsys stats {report} failed (rc={res.returncode}): {res.stderr}")

    artifacts_vol.commit()
    print(f"[OK] Saved nsys timeline & CSVs to {out_dir}", flush=True)


# ---------------------------------------------------------------------------
# 5. EXPERIMENT 2C — Scoped Offline Nsight Compute (ncu) Roofline (Prefill + Decode)
# ---------------------------------------------------------------------------
@app.function(
    image=b300_trtllm_image,
    volumes={WEIGHTS_MOUNT: weights_vol, ARTIFACTS_MOUNT: artifacts_vol},
    **B300_GUARDRAILS,
)
def run_exp2_ncu(kernel_regex: str = "", launch_count: int = 12):
    out_dir = Path(f"{ARTIFACTS_MOUNT}/exp2/ncu")
    out_dir.mkdir(parents=True, exist_ok=True)
    srv_env = build_cache_env()

    driver_template = """
import sys
from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm.llmapi import KvCacheConfig


def main():
    max_tokens = int(sys.argv[1])
    llm = LLM(
        model="{weights_path}",
        backend="pytorch",
        trust_remote_code=True,
        max_seq_len=8192,
        max_batch_size=1,
        enable_autotuner=False,
        kv_cache_config=KvCacheConfig(tokens_per_block=128, free_gpu_memory_fraction=0.70),
        cuda_graph_config=None,
        custom_tokenizer="deepseek_v4",
        sparse_attention_config={{
            "algorithm": "deepseek_v4",
            "index_topk": 1024,
            "enable_heuristic_topk": True,
            "use_self_sampling_topk": True,
        }},
    )
    try:
        # Warmup pass outside CUDA profiler window
        _ = llm.generate(["Warmup pass."], SamplingParams(max_tokens=2, temperature=0.0))

        # Scoped CUDA_PROFILER window
        prompt = "Blackwell SM103 DeepSeek-V4 roofline profiling token. " * 256
        llm.start_profile(activities=["CUDA_PROFILER"])
        out = llm.generate([prompt], SamplingParams(max_tokens=max_tokens, temperature=0.0))
        llm.stop_profile()
        print(f"[OK] Generated {{len(out[0].outputs[0].token_ids)}} tokens (max_tokens={{max_tokens}})", flush=True)
    finally:
        llm.shutdown()


if __name__ == "__main__":
    main()
""".format(weights_path=WEIGHTS_PATH)

    driver_path = Path("/tmp/exp2_ncu_driver.py")
    driver_path.write_text(driver_template)

    passes = [
        (
            "prefill",
            1,
            "bmm_E2m1|bmm_Bfloat16|fmhaSm100fKernel|Sm100BlockwiseGemm|deepseekV4QNorm|inverseRopeFp8Quant",
            20,
        ),
        (
            "decode",
            3,
            "t128x8x|MultiCtasKvGmemSep|LowMFp8Mma|finalizeKernel",
            5,
        ),
    ]

    for phase, max_toks, regex, skip in passes:
        rep_base = str(out_dir / f"exp2_roofline_{phase}")
        cmd = [
            "ncu",
            "--clock-control", "none",
            "--target-processes", "all",
            "--profile-from-start", "off",
            "--replay-mode", "kernel",
            "--set", "roofline",
            "--kernel-name-base", "demangled",
            "--kernel-name", f"regex:{regex}",
            "--launch-skip", str(skip),
            "--launch-count", str(launch_count),
            "--force-overwrite",
            "-o", rep_base,
            "python3", str(driver_path), str(max_toks),
        ]
        print(f"[EXP2-NCU:{phase.upper()}] Running:", " ".join(cmd), flush=True)
        subprocess.run(cmd, env=srv_env, check=True)

        rep_file = Path(f"{rep_base}.ncu-rep")
        if not rep_file.is_file() or rep_file.stat().st_size == 0:
            artifacts_vol.commit()
            raise RuntimeError(f"Expected non-empty ncu report {rep_file} was not created.")

        csv_out = subprocess.check_output(
            ["ncu", "--import", str(rep_file), "--csv"],
            text=True,
        )
        (out_dir / f"exp2_roofline_{phase}.csv").write_text(csv_out)
        artifacts_vol.commit()
        print(
            f"[OK] Saved {phase} ncu Roofline ({rep_file.stat().st_size / 1e6:.2f} MB) to {out_dir}",
            flush=True,
        )

@app.local_entrypoint()
def main(
    stage: str = "exp2_nsys",
    block: int = 128,
    topk: int = 1024,
    gvr: int = 1,
    full_sweep: int = 0,
    kernel_regex: str = "fmha|topk|moe|gemm|rmsnorm",
    launch_count: int = 12,
):
    if stage == "exp1":
        run_exp1.remote(block, topk, bool(gvr), bool(full_sweep))
    elif stage == "exp2_cpu_check":
        verify_exp2_cpu.remote()
    elif stage == "exp2_smoke":
        run_exp2_smoke.remote()
    elif stage == "exp2_nsys":
        run_exp2_nsys.remote(block, topk, bool(gvr))
    elif stage == "exp2_ncu":
        run_exp2_ncu.remote(kernel_regex, launch_count)
    else:
        raise ValueError(f"Unknown stage: {stage}")
