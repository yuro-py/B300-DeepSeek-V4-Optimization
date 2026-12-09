import os
import sys
import glob
import subprocess
from pathlib import Path
import modal
from modal_common import APP_NAME, WEIGHTS_MOUNT, WEIGHTS_PATH, b300_trtllm_image, weights_vol

app = modal.App(f"{APP_NAME}-inspect")

@app.function(
    image=b300_trtllm_image,
    cpu=2.0,
    memory=8192,
    timeout=180,
    scaledown_window=5,
    volumes={WEIGHTS_MOUNT: weights_vol},
)
def inspect_trtllm():
    stubs = glob.glob("/usr/local/cuda*/targets/*/lib/stubs/libcuda.so")
    stub_dir = Path("/tmp/cuda_stub")
    stub_dir.mkdir(parents=True, exist_ok=True)
    link = stub_dir / "libcuda.so.1"
    if link.exists() or link.is_symlink():
        link.unlink()
    os.symlink(stubs[0], link)

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{stub_dir}:{env.get('LD_LIBRARY_PATH', '')}"

    code = f"""
import inspect, pathlib, re
import tensorrt_llm
from tensorrt_llm.llmapi.llm_args import TorchLlmArgs, CudaGraphConfig

pkg = pathlib.Path(tensorrt_llm.__file__).parent
print("=== 1. RELEVANT TorchLlmArgs FIELDS ===")
for k, v in TorchLlmArgs.model_fields.items():
    if any(w in k for w in ("chunk", "autotun", "graph", "perf", "metric", "max_num", "cache")):
        print(f"  {{k}}: {{v.annotation}} (default={{v.default!r}})")

print("\\n=== 2. CudaGraphConfig FIELDS ===")
for k, v in CudaGraphConfig.model_fields.items():
    print(f"  {{k}}: {{v.annotation}} (default={{v.default!r}})")

print("\\n=== 3. DEEPSEEK_V4 CHUNKED PREFILL CHECK IN SOURCE ===")
for p in sorted(pkg.rglob("*.py")):
    txt = p.read_text(errors="ignore")
    if "deepseek_v4" in txt and ("chunked" in txt or "max_num_tokens" in txt):
        for i, ln in enumerate(txt.splitlines(), 1):
            if any(w in ln.lower() for w in ("chunked", "deepseek_v4", "max_num_tokens")):
                if "chunked" in ln.lower():
                    print(f"  {{p.relative_to(pkg)}}:{{i}}: {{ln.strip()[:120]}}")

print("\\n=== 4. AUTOTUNER CACHE ENV VARS / FLAGS IN SOURCE ===")
for p in sorted(pkg.rglob("*autotun*.py")):
    txt = p.read_text(errors="ignore")
    for i, ln in enumerate(txt.splitlines(), 1):
        if any(w in ln.lower() for w in ("cache", "getenv", "environ", "save", "load")):
            if "cache" in ln.lower() or "environ" in ln.lower() or "getenv" in ln.lower():
                print(f"  {{p.relative_to(pkg)}}:{{i}}: {{ln.strip()[:120]}}")

print("\\n=== 5. TEST TorchLlmArgs WITH CHUNKED PREFILL & CUSTOM GRAPH BATCH SIZES ===")
for mode, extra in [
    ("chunked_8192", {{"max_num_tokens": 8192, "enable_chunked_prefill": True}}),
    ("full_33792", {{"max_num_tokens": 33792, "enable_chunked_prefill": False}}),
]:
    try:
        args = TorchLlmArgs(
            model={WEIGHTS_PATH!r},
            backend="pytorch",
            tensor_parallel_size=1,
            moe_expert_parallel_size=1,
            max_seq_len=33792,
            max_batch_size=32,
            custom_tokenizer="deepseek_v4",
            kv_cache_config={{"tokens_per_block": 128, "free_gpu_memory_fraction": 0.55}},
            cuda_graph_config={{"batch_sizes": [1, 4, 8, 16, 32], "enable_padding": True}},
            sparse_attention_config={{
                "algorithm": "deepseek_v4",
                "index_topk": 512,
                "enable_heuristic_topk": False,
                "use_self_sampling_topk": True,
            }},
            **extra,
        )
        print(f"  [OK] {{mode}}: max_num_tokens={{args.max_num_tokens}}, enable_chunked_prefill={{args.enable_chunked_prefill}}")
    except Exception as e:
        print(f"  [FAIL] {{mode}}: {{e}}")
"""
    subprocess.run([sys.executable, "-c", code], env=env, check=True)

@app.local_entrypoint()
def main():
    inspect_trtllm.remote()
