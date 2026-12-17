"""Launch tuned Tiny AutoScientist Run 2 (all-linear LoRA, 4 epochs, batch_size=32, lr=2e-4) and prepare HF-ready adapter."""
import json
import os
import shutil
import tarfile
from pathlib import Path
import zstandard
from safetensors.torch import load_file, save_file
from dotenv import load_dotenv
from adaption import Adaption

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
client = Adaption(api_key=os.environ["ADAPTION_API_KEY"])

DATASET_ID = "407fb10e-4803-4872-b0e1-b275732f028c"
STATE_PATH = ROOT / "data" / "processed" / "autoscientist_v2_state.json"
TGZ_PATH = ROOT / "weights" / "arogya_edge_lora_v2.tar.zst"
RAW_DIR = ROOT / "weights" / "arogya-edge-lora-v2-raw"
HF_DIR = ROOT / "weights" / "arogya-edge-lora-v2-hf"


def load_state() -> dict:
    return json.loads(STATE_PATH.read_text()) if STATE_PATH.exists() else {}


def save_state(state: dict) -> None:
    STATE_PATH.write_text(json.dumps(state, indent=2, default=str))


def main() -> None:
    state = load_state()

    if not state.get("experiment_id"):
        print("Launching Tiny AutoScientist v2 (all-linear LoRA, 4 epochs, batch=32, lr=2e-4)...")
        run = client.autoscientist.create(
            dataset_id=DATASET_ID,
            model="Qwen/Qwen3.5-4B",
            training_method="instruction",
            data_format="chat",
            column_mapping={"prompt": "original_prompt", "completion": "original_completion"},
            hyperparams={
                "training_type": "lora",
                "n_epochs": 4,
                "learning_rate": 2e-4,
                "batch_size": 8,
                "lora_r": 32,
                "lora_alpha": 64,
                "lora_dropout": 0.05,
                "lora_trainable_modules": "all-linear",
                "lr_scheduler_type": "cosine",
                "warmup_ratio": 0.05,
            },
            max_iterations=2,
            target_win_rate=0.85,
            idempotency_key="arogya-edge-qwen35-4b-v2",
        )
        rd = run.model_dump()
        print("AutoScientist v2 created:", json.dumps(rd, indent=2, default=str))
        state["experiment_id"] = rd.get("experiment_id") or rd.get("id")
        state["create_response"] = rd
        save_state(state)

    exp_id = state["experiment_id"]
    print(f"Waiting for AutoScientist v2 ({exp_id})...")
    final_run = client.autoscientist.wait_for_completion(exp_id, timeout=14400).model_dump()
    state["final_run"] = final_run
    save_state(state)
    print("AutoScientist v2 terminal:", json.dumps(final_run, indent=2, default=str))

    if final_run.get("status") != "succeeded":
        raise RuntimeError(f"AutoScientist v2 failed: {final_run.get('status')}")

    TGZ_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(RAW_DIR, ignore_errors=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading v2 weights to {TGZ_PATH}...")
    with client.autoscientist.with_streaming_response.download(exp_id) as resp:
        resp.stream_to_file(TGZ_PATH)

    # Handle zstd or gzip transparently
    magic = TGZ_PATH.read_bytes()[:2]
    if magic == b"\x28\xb5":
        with TGZ_PATH.open("rb") as f:
            with zstandard.ZstdDecompressor().stream_reader(f) as reader:
                with tarfile.open(fileobj=reader, mode="r|*") as tf:
                    tf.extractall(RAW_DIR)
    else:
        with tarfile.open(TGZ_PATH, "r:gz") as tf:
            tf.extractall(RAW_DIR)

    # Normalize keys for AutoModelForCausalLM
    shutil.rmtree(HF_DIR, ignore_errors=True)
    shutil.copytree(RAW_DIR, HF_DIR)
    tensors = load_file(str(RAW_DIR / "adapter_model.safetensors"))
    remapped = {
        k.replace("base_model.model.model.language_model.", "base_model.model.model."): v
        for k, v in tensors.items()
    }
    save_file(remapped, str(HF_DIR / "adapter_model.safetensors"))
    ac = json.loads((RAW_DIR / "adapter_config.json").read_text())
    ac["base_model_name_or_path"] = "Qwen/Qwen3.5-4B"
    ac.pop("exclude_modules", None)
    (HF_DIR / "adapter_config.json").write_text(json.dumps(ac, indent=2))
    print("Prepared HF-ready v2 adapter at:", HF_DIR)


if __name__ == "__main__":
    main()
