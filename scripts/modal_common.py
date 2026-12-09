import os
import modal

APP_NAME = "b300-deepseek-v4-optimization"
MODEL_ID = "nvidia/DeepSeek-V4-Flash-NVFP4"
WEIGHTS_MOUNT = "/weights"
WEIGHTS_PATH = f"{WEIGHTS_MOUNT}/DeepSeek-V4-Flash-NVFP4"
ARTIFACTS_MOUNT = "/artifacts"

# Official NVIDIA NGC TensorRT-LLM Blackwell-capable release container
TRTLLM_NGC_IMAGE = "nvcr.io/nvidia/tensorrt-llm/release:1.4.0rc6.dev202612020016"

LOCAL_COMMON_FILE = os.path.abspath(__file__)

weights_vol = modal.Volume.from_name("b300-deepseek-weights", create_if_missing=False)
artifacts_vol = modal.Volume.from_name("b300-exp-artifacts", create_if_missing=False)

# CPU-only image for $0-GPU-hour weight download (uses modern hf-xet transfer)
cpu_download_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface-hub>=0.29.0")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_file(LOCAL_COMMON_FILE, remote_path="/root/modal_common.py")
)

# CPU-only image for Dynamo mocker + AIPerf dry-run
cpu_mocker_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "git")
    .pip_install("ai-dynamo", "aiperf", "requests", "pyyaml")
    .add_local_file(LOCAL_COMMON_FILE, remote_path="/root/modal_common.py")
)

# B300 GPU image: NGC TensorRT-LLM + AIPerf + YAML/HTTP utilities
b300_trtllm_image = (
    modal.Image.from_registry(TRTLLM_NGC_IMAGE)
    .pip_install("aiperf", "requests", "pyyaml", "pandas")
    .env({
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "PYTHONUNBUFFERED": "1",
        "OMPI_MCA_pml": "ob1",
        "OMPI_MCA_btl": "self,tcp",
        "OMPI_MCA_oob_tcp_if_include": "eth0",
        "OMPI_MCA_btl_tcp_if_include": "eth0",
    })
    .add_local_file(LOCAL_COMMON_FILE, remote_path="/root/modal_common.py")
)

# Hard spend guardrails applied to every B300 @app.function
B300_GUARDRAILS = dict(
    gpu="B300",
    cpu=8.0,
    memory=65536,
    timeout=1800,         # 30-minute hard cutoff
    scaledown_window=5,   # Override 60s idle billing default
)
