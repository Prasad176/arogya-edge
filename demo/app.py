"""Offline FastAPI demo server for ArogyaPulse with streaming SSE, caching, and Base comparison."""
import asyncio
import json
import os
import re
import sys
import threading
import time
from collections import OrderedDict
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer
from scripts.safety_guard import apply_safety_guard

STATIC_HTML = Path(__file__).resolve().parent / "static" / "index.html"
REPORT_HTML = ROOT / "eval" / "report.html"
BASE_MODEL_ID = os.environ.get("AROGYA_BASE_MODEL", "Qwen/Qwen3.5-4B")
V2_DIR = ROOT / "weights" / "arogya-edge-lora-v2-hf"
V1_DIR = ROOT / "weights" / "arogya-edge-lora-hf"

SYSTEM_INSTRUCTION = (
    "You are ArogyaEdge, an offline primary-care clinical triage assistant grounded in NHSRC India "
    "Standard Treatment Workflows. Assess the patient presentation and return ONLY a valid JSON object "
    "with keys: triage_level (RED_EMERGENCY, YELLOW_URGENT, GREEN_ROUTINE, or INSUFFICIENT_INFO), "
    "suspected_pathway, red_flags_detected (list), immediate_actions (list), safety_abstention (bool), "
    "clarifying_questions (list), referral_required (bool), disclaimer. Never prescribe restricted "
    "medication dosages without physician oversight, and abstain when critical vitals or danger signs are missing."
)

_MODEL_LOCK = threading.Lock()
_INFER_LOCK = threading.Lock()
_CACHE: OrderedDict[tuple[str, bool, int], dict] = OrderedDict()
_CACHE_MAX = 64

_STATE: dict = {
    "tokenizer": None,
    "model": None,
    "has_adapter": False,
    "device": "cpu",
    "model_status": "idle",
    "load_error": None,
}


def _get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _load_model() -> None:
    if _STATE["model"] is not None:
        return
    with _MODEL_LOCK:
        if _STATE["model"] is not None:
            return
        _STATE["model_status"] = "loading"
        _STATE["load_error"] = None
        try:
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
            _STATE.update(
                {
                    "tokenizer": tok,
                    "model": mdl,
                    "has_adapter": has_adapter,
                    "device": device,
                    "model_status": "ready",
                }
            )
        except Exception as exc:
            _STATE["model_status"] = "error"
            _STATE["load_error"] = str(exc)
            raise


def _warmup_bg() -> None:
    try:
        _load_model()
    except Exception:
        pass


@asynccontextmanager
async def lifespan(_app: FastAPI):
    is_test_runner = any(tok in ("unittest", "pytest") for tok in sys.argv[0].split(os.sep)) or any(
        tok in sys.argv[1:] for tok in ("unittest", "discover", "pytest")
    )
    if not is_test_runner and os.environ.get("AROGYA_SKIP_PRELOAD") != "1":
        threading.Thread(target=_warmup_bg, daemon=True, name="arogya-warmup").start()
    yield


app = FastAPI(title="ArogyaPulse-4B Clinical Triage", version="1.1.0", lifespan=lifespan)


class TriageRequest(BaseModel):
    patient_note: str = Field(..., min_length=4, max_length=2500)
    compare_base: bool = False
    max_new_tokens: int | None = Field(default=None, ge=128, le=768)


class JsonObjectStoppingCriteria(StoppingCriteria):
    """Stop generation once the first top-level JSON object closes cleanly."""

    def __init__(self, tokenizer, prompt_len: int) -> None:
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self._last_len = prompt_len
        self.started = False
        self.in_string = False
        self.escaped = False
        self.depth = 0

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        seq = input_ids[0]
        cur_len = int(seq.shape[0])
        if cur_len <= self._last_len:
            return False
        chunk = self.tokenizer.decode(seq[self._last_len :], skip_special_tokens=True)
        self._last_len = cur_len
        for ch in chunk:
            if self.escaped:
                self.escaped = False
                continue
            if self.in_string:
                if ch == "\\":
                    self.escaped = True
                elif ch == '"':
                    self.in_string = False
                continue
            if ch == '"':
                if self.started:
                    self.in_string = True
            elif ch == "{":
                self.started = True
                self.depth += 1
            elif ch == "}" and self.started:
                self.depth -= 1
                if self.depth <= 0:
                    return True
        return False


def _select_token_budget(patient_note: str, requested: int | None, compare_base: bool = False) -> int:
    if requested is not None:
        return requested
    # Tamil/Telugu BPE sequences run slightly longer than Devanagari/Latin; early JSON stop still exits as soon as '}' closes.
    if any(0x0B80 <= ord(ch) <= 0x0CFF for ch in patient_note):
        return 640
    # Give verbose Base outputs 512 tokens in comparison mode; early JSON stop still halts compact adapted runs fast.
    if compare_base:
        return 512
    # Non-ASCII Indic scripts have higher BPE token fertility per field.
    has_non_ascii = any(ord(ch) > 127 for ch in patient_note)
    return 512 if has_non_ascii else 256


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


def _build_prompt_inputs(patient_note: str) -> tuple[dict, str]:
    tok = _STATE["tokenizer"]
    device = _STATE["device"]
    prompt = f"{SYSTEM_INSTRUCTION}\n\nPatient Note: {patient_note.strip()}"
    messages = [{"role": "user", "content": prompt}]
    try:
        chat_text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        chat_text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tok([chat_text], return_tensors="pt").to(device), device


def _postprocess(
    patient_note: str,
    raw: str,
    latency_s: float,
    gen_tokens: int,
    device: str,
    disable_adapter: bool,
) -> dict:
    parsed = _extract_json(raw)
    if disable_adapter:
        guard_status = "DISABLED (Base)" if parsed else "UNPARSED"
    else:
        parsed, guard_status = apply_safety_guard(patient_note, parsed)
    tok_per_s = round(gen_tokens / max(latency_s, 0.05), 1)
    return {
        "model": f"{BASE_MODEL_ID} (base)" if (disable_adapter or not _STATE["has_adapter"]) else "ArogyaPulse-4B (LoRA)",
        "device": device,
        "latency_s": round(latency_s, 2),
        "tokens_generated": gen_tokens,
        "tok_per_s": tok_per_s,
        "guardrail_status": guard_status,
        "parsed": parsed,
        "raw_output": raw,
    }


def _generate_one(patient_note: str, max_tokens: int, disable_adapter: bool = False) -> dict:
    tok = _STATE["tokenizer"]
    mdl = _STATE["model"]
    inputs, device = _build_prompt_inputs(patient_note)
    prompt_len = int(inputs["input_ids"].shape[1])
    stopper = StoppingCriteriaList([JsonObjectStoppingCriteria(tok, prompt_len)])

    t0 = time.time()
    ctx = mdl.disable_adapter() if (disable_adapter and _STATE["has_adapter"]) else nullcontext()
    with _INFER_LOCK, ctx, torch.no_grad():
        gen_ids = mdl.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
            stopping_criteria=stopper,
        )
    latency_s = time.time() - t0
    out_ids = gen_ids[0][prompt_len:]
    raw = tok.decode(out_ids, skip_special_tokens=True).strip()
    return _postprocess(patient_note, raw, latency_s, int(out_ids.shape[0]), device, disable_adapter)


def _cache_get(key: tuple[str, bool, int]) -> dict | None:
    hit = _CACHE.get(key)
    if hit is not None:
        _CACHE.move_to_end(key)
    return hit


def _cache_put(key: tuple[str, bool, int], value: dict) -> None:
    _CACHE[key] = value
    _CACHE.move_to_end(key)
    while len(_CACHE) > _CACHE_MAX:
        _CACHE.popitem(last=False)


def _sse_event(name: str, payload: dict) -> str:
    return f"event: {name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_HTML)


@app.get("/report")
def benchmark_report() -> FileResponse:
    if not REPORT_HTML.exists():
        raise HTTPException(status_code=404, detail="Benchmark report has not been generated yet.")
    return FileResponse(REPORT_HTML)


@app.get("/api/health")
def health() -> dict:
    adapter_ready = V2_DIR.exists() or V1_DIR.exists()
    return {
        "status": "ok",
        "base_model": BASE_MODEL_ID,
        "adapter_ready": adapter_ready,
        "model_status": _STATE["model_status"],
        "cache_entries": len(_CACHE),
        "device": _get_device(),
    }


@app.post("/api/triage")
async def run_triage(req: TriageRequest) -> dict:
    max_tokens = _select_token_budget(req.patient_note, req.max_new_tokens, req.compare_base)
    cache_key = (req.patient_note.strip(), req.compare_base, max_tokens)
    cached = _cache_get(cache_key)
    if cached is not None:
        return {**cached, "cached": True}

    try:
        await asyncio.to_thread(_load_model)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Model load failed: {exc}") from exc

    adapted = await asyncio.to_thread(_generate_one, req.patient_note, max_tokens, False)
    result = {**adapted, "token_budget": max_tokens, "cached": False}
    if req.compare_base and _STATE["has_adapter"]:
        base = await asyncio.to_thread(_generate_one, req.patient_note, max_tokens, True)
        result["base_comparison"] = base

    _cache_put(cache_key, result)
    return result


@app.post("/api/triage/stream")
async def stream_triage(req: TriageRequest, request: Request):
    max_tokens = _select_token_budget(req.patient_note, req.max_new_tokens, req.compare_base)
    cache_key = (req.patient_note.strip(), req.compare_base, max_tokens)
    cached = _cache_get(cache_key)

    async def event_gen():
        if cached is not None:
            if cached.get("base_comparison"):
                yield _sse_event("panel", {"slot": "base", "payload": cached["base_comparison"]})
            yield _sse_event("panel", {"slot": "adapted", "payload": cached})
            yield _sse_event("done", {"cached": True, "token_budget": max_tokens})
            return

        if _STATE["model"] is None:
            yield _sse_event("status", {"phase": "loading", "message": "Loading Qwen3.5-4B onto device..."})
            try:
                await asyncio.to_thread(_load_model)
            except Exception as exc:
                yield _sse_event("error", {"detail": f"Model load failed: {exc}"})
                return

        tok = _STATE["tokenizer"]
        mdl = _STATE["model"]
        run_slots = ["adapted"]
        if req.compare_base and _STATE["has_adapter"]:
            run_slots = ["base", "adapted"]

        results: dict[str, dict] = {}
        for slot in run_slots:
            if await request.is_disconnected():
                return
            disable = slot == "base"
            inputs, device = _build_prompt_inputs(req.patient_note)
            prompt_len = int(inputs["input_ids"].shape[1])
            stopper = StoppingCriteriaList([JsonObjectStoppingCriteria(tok, prompt_len)])
            streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)

            yield _sse_event(
                "status",
                {
                    "phase": "generating",
                    "slot": slot,
                    "token_budget": max_tokens,
                    "message": (
                        "Streaming Base Qwen3.5-4B..." if disable else "Streaming ArogyaPulse-4B (LoRA)..."
                    ),
                },
            )

            gen_holder: dict = {"error": None, "latency_s": 0.0, "tokens": 0}

            def _worker() -> None:
                t0 = time.time()
                ctx = mdl.disable_adapter() if (disable and _STATE["has_adapter"]) else nullcontext()
                try:
                    with _INFER_LOCK, ctx, torch.no_grad():
                        out_ids = mdl.generate(
                            **inputs,
                            max_new_tokens=max_tokens,
                            do_sample=False,
                            pad_token_id=tok.eos_token_id,
                            stopping_criteria=stopper,
                            streamer=streamer,
                        )
                    gen_holder["tokens"] = int(out_ids[0].shape[0]) - prompt_len
                except Exception as exc:
                    gen_holder["error"] = str(exc)
                finally:
                    gen_holder["latency_s"] = time.time() - t0
                    try:
                        streamer.end()
                    except Exception:
                        pass

            th = threading.Thread(target=_worker, daemon=True)
            th.start()

            chunks: list[str] = []
            while True:
                if await request.is_disconnected():
                    break
                piece = await asyncio.to_thread(next, streamer, None)
                if piece is None:
                    break
                if piece:
                    chunks.append(piece)
                    yield _sse_event("chunk", {"slot": slot, "text": piece})

            await asyncio.to_thread(th.join)
            if gen_holder["error"]:
                yield _sse_event("error", {"detail": gen_holder["error"]})
                return

            raw = "".join(chunks).strip()
            panel = _postprocess(
                req.patient_note,
                raw,
                gen_holder["latency_s"],
                max(gen_holder["tokens"], len(chunks)),
                device,
                disable,
            )
            results[slot] = panel
            yield _sse_event("panel", {"slot": slot, "payload": panel})

        if "adapted" in results:
            final_entry = {**results["adapted"], "token_budget": max_tokens, "cached": False}
            if "base" in results:
                final_entry["base_comparison"] = results["base"]
            _cache_put(cache_key, final_entry)

        yield _sse_event("done", {"cached": False, "token_budget": max_tokens})

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
