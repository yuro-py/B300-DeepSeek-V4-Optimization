import os
import glob
import modal
from modal_common import (
    APP_NAME,
    MODEL_ID,
    WEIGHTS_MOUNT,
    WEIGHTS_PATH,
    cpu_download_image,
    weights_vol,
)

app = modal.App(f"{APP_NAME}-download")

@app.function(
    image=cpu_download_image,
    cpu=4.0,
    memory=16384,
    timeout=3600,
    scaledown_window=5,
    volumes={WEIGHTS_MOUNT: weights_vol},
)
def download_deepseek_v4_weights():
    from huggingface_hub import snapshot_download

    os.makedirs(WEIGHTS_PATH, exist_ok=True)
    print(f"[CPU-ONLY] Downloading {MODEL_ID} -> {WEIGHTS_PATH}")
    snapshot_download(
        repo_id=MODEL_ID,
        local_dir=WEIGHTS_PATH,
    )
    config_file = os.path.join(WEIGHTS_PATH, "config.json")
    shards = glob.glob(os.path.join(WEIGHTS_PATH, "*.safetensors"))
    if not os.path.isfile(config_file):
        raise RuntimeError(f"Verification failed: {config_file} not found.")
    if len(shards) == 0:
        raise RuntimeError(f"Verification failed: no .safetensors shards in {WEIGHTS_PATH}.")
    total_gb = sum(os.path.getsize(f) for f in shards) / (1024**3)
    weights_vol.commit()
    print(f"[OK] Verified config.json + {len(shards)} safetensors shards ({total_gb:.2f} GiB). Volume committed.")

@app.local_entrypoint()
def main():
    download_deepseek_v4_weights.remote()
