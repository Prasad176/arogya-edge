"""Upload master JSONL corpus, run Tiny AutoScientist on Qwen/Qwen3.5-4B, and extract open-weight LoRA."""
import json
import os
import tarfile
import time
from pathlib import Path
from dotenv import load_dotenv
from adaption import Adaption

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
client = Adaption(api_key=os.environ["ADAPTION_API_KEY"])

MASTER_JSONL = ROOT / "data" / "processed" / "arogya_edge_master_v1.jsonl"
STATE_PATH = ROOT / "data" / "processed" / "autoscientist_state.json"
TGZ_PATH = ROOT / "weights" / "arogya_edge_lora.tgz"
EXTRACT_DIR = ROOT / "weights" / "arogya-edge-lora"


def load_state() -> dict:
    return json.loads(STATE_PATH.read_text()) if STATE_PATH.exists() else {}


def save_state(state: dict) -> None:
    STATE_PATH.write_text(json.dumps(state, indent=2, default=str))


def main() -> None:
    state = load_state()

    if not state.get("master_dataset_id"):
        print("1) Uploading master corpus as raw prompt+completion dataset...")
        up = client.datasets.upload_file(
            MASTER_JSONL,
            name="arogya_edge_master_v1",
            processing_mode="raw",
            column_mapping={"prompt": "prompt", "completion": "completion"},
        )
        ds_id = up.dataset_id
        for _ in range(40):
            st = client.datasets.get_status(ds_id)
            if st.status in ("failed", "cancelled"):
                raise RuntimeError(f"Master upload failed: {st.model_dump()}")
            if st.status == "succeeded" or st.row_count is not None:
                print(f"   Master dataset ready: {ds_id} (status={st.status}, rows={st.row_count})")
                if st.status == "succeeded":
                    break
            time.sleep(2)
        state["master_dataset_id"] = ds_id
        save_state(state)

    ds_id = state["master_dataset_id"]
    if not state.get("hyperparams"):
        hp = client.autoscientist.recommend_hyperparams(dataset_id=ds_id, model="Qwen/Qwen3.5-4B").model_dump()
        print("2) Recommended hyperparams:", json.dumps(hp, indent=2))
        state["hyperparams"] = hp
        save_state(state)

    if not state.get("experiment_id"):
        print("3) Launching Tiny AutoScientist on Qwen/Qwen3.5-4B (max_iterations=3, target_win_rate=0.80)...")
        run = client.autoscientist.create(
            dataset_id=ds_id,
            model="Qwen/Qwen3.5-4B",
            training_method="instruction",
            data_format="chat",
            column_mapping={"prompt": "original_prompt", "completion": "original_completion"},
            max_iterations=3,
            target_win_rate=0.80,
            idempotency_key="arogya-edge-qwen35-4b-v1",
        )
        rd = run.model_dump()
        print("   AutoScientist created:", json.dumps(rd, indent=2, default=str))
        state["experiment_id"] = rd.get("experiment_id") or rd.get("id")
        state["create_response"] = rd
        save_state(state)

    exp_id = state["experiment_id"]
    print(f"4) Waiting for AutoScientist run {exp_id}...")
    final_run = client.autoscientist.wait_for_completion(exp_id, timeout=14400).model_dump()
    state["final_run"] = final_run
    save_state(state)
    print("   AutoScientist terminal state:", json.dumps(final_run, indent=2, default=str))

    if final_run.get("status") != "succeeded":
        raise RuntimeError(f"AutoScientist did not succeed: {final_run.get('status')}")

    TGZ_PATH.parent.mkdir(parents=True, exist_ok=True)
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"5) Downloading trained LoRA weights to {TGZ_PATH}...")
    with client.autoscientist.with_streaming_response.download(exp_id) as resp:
        resp.stream_to_file(TGZ_PATH)
    with tarfile.open(TGZ_PATH, "r:gz") as tf:
        tf.extractall(EXTRACT_DIR)
    print("   Extracted weights files:", [p.name for p in EXTRACT_DIR.iterdir()])


if __name__ == "__main__":
    main()
