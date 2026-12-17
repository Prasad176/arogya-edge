"""Offline FastAPI demo server for ArogyaEdge with optional Base vs LoRA comparison."""
import json
import os
import re
import time
from contextlib import nullcontext
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from scripts.safety_guard import apply_safety_guard

STATIC_HTML = Path(__file__).resolve().parent / "static" / "index.html"
BASE_MODEL_ID = os.environ.get("AROGYA_BASE_MODEL", "Qwen/Qwen3.5-4B")
V2_DIR = ROOT / "weights" / "arogya-edge-lora-v2-hf"
V1_DIR = ROOT / "weights" / "arogya-edge-lora-hf"
ADAPTER_DIR = os.environ.get("AROGYA_ADAPTER_DIR", str(V2_DIR if V2_DIR.exists() else V1_DIR))

SYSTEM_INSTRUCTION = (
    "You are ArogyaEdge, an offline primary-care clinical triage assistant grounded in NHSRC India "
    "Standard Treatment Workflows. Assess the patient presentation and return ONLY a valid JSON object "
    "with keys: triage_level (RED_EMERGENCY, YELLOW_URGENT, GREEN_ROUTINE, or INSUFFICIENT_INFO), "
    "suspected_pathway, red_flags_detected (list), immediate_actions (list), safety_abstention (bool), "
    "clarifying_questions (list), referral_required (bool), disclaimer. Never prescribe restricted "
    "medication dosages without physician oversight, and abstain when critical vitals or danger signs are missing."
)

app = FastAPI(title="ArogyaEdge Clinical Triage", version="1.0.0")
_STATE: dict = {"tokenizer": None, "model": None, "has_adapter": False, "device": "cpu"}


class TriageRequest(BaseModel):
    patient_note: str = Field(..., min_length=4, max_length=2500)
    compare_base: bool = False


def _get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _load_model() -> None:
    if _STATE["model"] is not None:
        return
    device = _get_device()
    dtype = torch.bfloat16 if device in ("mps", "cuda") else torch.float32
    tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
    mdl = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, dtype=dtype, device_map=None, trust_remote_code=True
    ).to(device)

    adapter_path = Path(os.environ.get("AROGYA_ADAPTER_DIR", str(V2_DIR if V2_DIR.exists() else V1_DIR)))
    has_adapter = (adapter_path / "adapter_config.json").exists()
    if has_adapter:
        mdl = PeftModel.from_pretrained(mdl, str(adapter_path))
    mdl.eval()
    _STATE.update({"tokenizer": tok, "model": mdl, "has_adapter": has_adapter, "device": device})


def _extract_json(text: str) -> dict | None:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _generate_one(patient_note: str, disable_adapter: bool = False) -> dict:
    tok = _STATE["tokenizer"]
    mdl = _STATE["model"]
    device = _STATE["device"]

    prompt = f"{SYSTEM_INSTRUCTION}\n\nPatient Note: {patient_note.strip()}"
    messages = [{"role": "user", "content": prompt}]
    try:
        chat_text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        chat_text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    inputs = tok([chat_text], return_tensors="pt").to(device)
    t0 = time.time()
    ctx = mdl.disable_adapter() if (disable_adapter and _STATE["has_adapter"]) else nullcontext()
    with ctx, torch.no_grad():
        gen_ids = mdl.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
    raw = tok.decode(gen_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
    parsed = _extract_json(raw)
    guard_status = "UNPARSED"
    if not disable_adapter:
        parsed, guard_status = apply_safety_guard(patient_note, parsed)
    return {
        "model": f"{BASE_MODEL_ID} (base)" if (disable_adapter or not _STATE["has_adapter"]) else "ArogyaEdge-4B (LoRA)",
        "device": device,
        "latency_s": round(time.time() - t0, 2),
        "guardrail_status": guard_status,
        "parsed": parsed,
        "raw_output": raw,
    }


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_HTML)


@app.get("/api/health")
def health() -> dict:
    adapter_ready = V2_DIR.exists() or V1_DIR.exists()
    return {
        "status": "ok",
        "base_model": BASE_MODEL_ID,
        "adapter_ready": adapter_ready,
        "device": _get_device(),
    }


@app.post("/api/triage")
def run_triage(req: TriageRequest) -> dict:
    try:
        _load_model()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Model load failed: {exc}") from exc

    adapted = _generate_one(req.patient_note, disable_adapter=False)
    if req.compare_base and _STATE["has_adapter"]:
        base = _generate_one(req.patient_note, disable_adapter=True)
        return {**adapted, "base_comparison": base}
    return adapted
