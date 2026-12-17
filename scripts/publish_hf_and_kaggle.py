"""Publish ArogyaPulse open-weight LoRA model and curated multilingual NHSRC dataset to Hugging Face and Kaggle."""
import argparse
import json
import os
import re
import shutil
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
os.environ["HF_HUB_DISABLE_XET"] = "1"
if os.environ.get("KAGGLE_KEY", "").startswith("KGAT_") and not os.environ.get("KAGGLE_API_TOKEN"):
    os.environ["KAGGLE_API_TOKEN"] = os.environ["KAGGLE_KEY"]

from huggingface_hub import HfApi
from kaggle.api.kaggle_api_extended import KaggleApi

MODEL_SLUG = "arogya-edge-4b-clinical-triage"
DATASET_SLUG = "arogya-edge-nhsrc-triage-data"


def publish_huggingface_dataset(hf_token: str, dataset_dir: Path) -> str:
    api = HfApi(token=hf_token)
    user = api.whoami()["name"]
    ds_repo = f"{user}/{DATASET_SLUG}"
    print(f"Publishing Hugging Face Dataset: {ds_repo}")
    api.create_repo(repo_id=ds_repo, repo_type="dataset", exist_ok=True, private=False)
    api.upload_folder(
        folder_path=str(dataset_dir),
        repo_id=ds_repo,
        repo_type="dataset",
        commit_message="Upload ArogyaPulse NHSRC multilingual clinical triage dataset & benchmark",
    )
    return f"https://huggingface.co/datasets/{ds_repo}"


def publish_huggingface_model(hf_token: str, model_dir: Path) -> str:
    api = HfApi(token=hf_token)
    user = api.whoami()["name"]
    model_repo = f"{user}/{MODEL_SLUG}"
    print(f"Publishing Hugging Face Model: {model_repo}")
    api.create_repo(repo_id=model_repo, repo_type="model", exist_ok=True, private=False)
    api.upload_folder(
        folder_path=str(model_dir),
        repo_id=model_repo,
        repo_type="model",
        commit_message="Upload ArogyaPulse-4B LoRA open weights, evaluation results, and model card",
    )
    return f"https://huggingface.co/{model_repo}"


def publish_kaggle_dataset(dataset_dir: Path) -> str:
    k = KaggleApi()
    k.authenticate()
    owner = os.environ["KAGGLE_USERNAME"]

    ds_stage = ROOT / "release" / "kaggle_dataset_stage"
    shutil.rmtree(ds_stage, ignore_errors=True)
    shutil.copytree(dataset_dir, ds_stage)

    raw_card = (dataset_dir / "README.md").read_text(encoding="utf-8") if (dataset_dir / "README.md").exists() else ""
    kaggle_ds_md = _prepare_kaggle_markdown(raw_card)
    (ds_stage / "README.md").write_text(kaggle_ds_md, encoding="utf-8")

    ds_meta = {
        "title": "ArogyaPulse NHSRC Clinical Triage Data",
        "subtitle": "3,619 safety-gated multilingual clinical triage cases grounded in India NHSRC guidelines",
        "description": kaggle_ds_md,
        "id": f"{owner}/{DATASET_SLUG}",
        "isPrivate": False,
        "licenses": [{"name": "CC-BY-SA-4.0"}],
        "resources": [
            {
                "path": "arogya_edge_master_v1.jsonl",
                "description": "3,619 pure-JSON training rows across English, Hinglish, Hindi, Telugu, Tamil, Bengali, and Marathi.",
            },
            {
                "path": "arogya_seed_train.jsonl",
                "description": "400 balanced English and Hinglish seed scenarios (100 per triage class).",
            },
            {
                "path": "arogya_eval_bench.jsonl",
                "description": "Strictly disjoint 80-case held-out benchmark across 6 language modes.",
            },
        ],
    }
    (ds_stage / "dataset-metadata.json").write_text(json.dumps(ds_meta, indent=2), encoding="utf-8")
    print(f"Publishing Kaggle Dataset: {owner}/{DATASET_SLUG}")
    try:
        res = k.dataset_create_new(str(ds_stage), public=True, quiet=False, convert_to_csv=False, dir_mode="zip")
        if getattr(res, "error", None):
            raise RuntimeError(res.error)
    except Exception as e:
        print("dataset_create_new note (trying version update):", e)
        k.dataset_create_version(
            str(ds_stage),
            version_notes="Update dataset card to ArogyaPulse NHSRC Clinical Triage Data",
            quiet=False,
            convert_to_csv=False,
            dir_mode="zip",
        )
    k.dataset_metadata_update(f"{owner}/{DATASET_SLUG}", str(ds_stage))
    return f"https://www.kaggle.com/datasets/{owner}/{DATASET_SLUG}"


def _prepare_kaggle_markdown(model_card_md: str) -> str:
    """Strip HF YAML frontmatter and point chart links to GitHub raw assets so Kaggle renders cleanly."""
    clean = re.sub(r"\A---\n.*?\n---\n+", "", model_card_md, flags=re.S).strip()
    raw_base = "https://raw.githubusercontent.com/Prasad176/arogya-edge/main/assets"
    return re.sub(r"!\[([^\]]*)\]\(([A-Za-z0-9_.-]+\.png)\)", rf"![\1]({raw_base}/\2)", clean)


def publish_kaggle_model(model_dir: Path, model_card_md: str) -> str:
    k = KaggleApi()
    k.authenticate()
    owner = os.environ["KAGGLE_USERNAME"]
    kaggle_md = _prepare_kaggle_markdown(model_card_md)

    mdl_meta_dir = ROOT / "release" / "kaggle_model_meta"
    shutil.rmtree(mdl_meta_dir, ignore_errors=True)
    mdl_meta_dir.mkdir(parents=True, exist_ok=True)
    model_meta = {
        "ownerSlug": owner,
        "title": "ArogyaPulse-4B Clinical Triage",
        "slug": MODEL_SLUG,
        "subtitle": "Offline Qwen3.5-4B LoRA tuned on India NHSRC guidelines via Adaption Forge, Blueprint & AutoScientist",
        "isPrivate": False,
        "description": kaggle_md,
        "publishTime": "",
        "provenanceSources": "NHSRC India Standard Treatment Guidelines (qps.nhsrcindia.org), Qwen/Qwen3.5-4B",
    }
    (mdl_meta_dir / "model-metadata.json").write_text(json.dumps(model_meta, indent=2), encoding="utf-8")
    print(f"Creating/Updating Kaggle Model: {owner}/{MODEL_SLUG}")
    create_res = k.model_create_new(str(mdl_meta_dir))
    print("model_create_new result:", create_res)
    upd_res = k.model_update(str(mdl_meta_dir))
    print("model_update result:", upd_res)

    inst_stage = ROOT / "release" / "kaggle_instance_stage"
    shutil.rmtree(inst_stage, ignore_errors=True)
    shutil.copytree(model_dir, inst_stage)
    instance_slug = "qwen3-5-4b-lora"
    inst_meta = {
        "ownerSlug": owner,
        "modelSlug": MODEL_SLUG,
        "instanceSlug": instance_slug,
        "framework": "transformers",
        "overview": "ArogyaPulse-4B LoRA adapter weights for Qwen/Qwen3.5-4B trained via Adaption Tiny AutoScientist on NHSRC India clinical triage workflows across 7 Indian languages.",
        "usage": kaggle_md,
        "licenseName": "Apache 2.0",
        "fineTunable": True,
        "trainingData": [f"{owner}/{DATASET_SLUG}"],
        "modelInstanceType": "ExternalVariant",
        "externalBaseModelUrl": "https://huggingface.co/Qwen/Qwen3.5-4B",
    }
    (inst_stage / "model-instance-metadata.json").write_text(json.dumps(inst_meta, indent=2), encoding="utf-8")
    print(f"Publishing Kaggle Model Instance: {owner}/{MODEL_SLUG}/transformers/{instance_slug}")
    inst_res = k.model_instance_create(str(inst_stage), quiet=False, dir_mode="zip")
    print("model_instance_create result:", inst_res)
    if getattr(inst_res, "error", None):
        err_msg = str(inst_res.error)
        if "already exists" in err_msg.lower() or "already used" in err_msg.lower():
            ver_res = k.model_instance_version_create(
                f"{owner}/{MODEL_SLUG}/transformers/{instance_slug}",
                str(inst_stage),
                version_notes="Updated ArogyaPulse-4B AutoScientist LoRA weights and benchmark results",
                quiet=False,
                dir_mode="zip",
            )
            print("model_instance_version_create result:", ver_res)
        else:
            raise RuntimeError(f"Kaggle model_instance_create failed: {err_msg}")
    return f"https://www.kaggle.com/models/{owner}/{MODEL_SLUG}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-only", action="store_true")
    ap.add_argument("--model-only", action="store_true")
    args = ap.parse_args()

    model_dir = ROOT / "release" / "model"
    dataset_dir = ROOT / "release" / "dataset"
    urls_path = ROOT / "release" / "published_urls.json"
    out = json.loads(urls_path.read_text()) if urls_path.exists() else {}

    if not args.model_only:
        out["hf_dataset_url"] = publish_huggingface_dataset(os.environ["HF_TOKEN"], dataset_dir)
        out["kaggle_dataset_url"] = publish_kaggle_dataset(dataset_dir)

    if not args.dataset_only:
        model_card = (model_dir / "README.md").read_text(encoding="utf-8")
        out["hf_model_url"] = publish_huggingface_model(os.environ["HF_TOKEN"], model_dir)
        out["kaggle_model_url"] = publish_kaggle_model(model_dir, model_card)

    urls_path.write_text(json.dumps(out, indent=2))
    print("\n=== PUBLISHED URLS ===")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
