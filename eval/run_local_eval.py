"""Run local inference on Apple Silicon MPS / CUDA / CPU for ArogyaPulse held-out evaluation."""
import argparse
import json
import os
import time
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_BENCH = Path(__file__).resolve().parent / "arogya_eval_bench.jsonl"


def get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--adapter", default=None, help="Optional LoRA adapter directory")
    ap.add_argument("--bench", default=str(DEFAULT_BENCH))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=320)
    ap.add_argument("--disable-thinking", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", default=None, help="Comma-separated case IDs to run")
    args = ap.parse_args()

    device = get_device()
    dtype = torch.bfloat16 if device in ("mps", "cuda") else torch.float32
    print(f"Loading {args.model} on device={device} dtype={dtype}...")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dtype,
        device_map=None,
        trust_remote_code=True,
    ).to(device)

    if args.adapter:
        print(f"Applying LoRA adapter from {args.adapter}...")
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    cases = [json.loads(line) for line in Path(args.bench).open(encoding="utf-8")]
    if args.ids:
        wanted = {x.strip() for x in args.ids.split(",") if x.strip()}
        cases = [c for c in cases if c["id"] in wanted]
    if args.limit > 0:
        cases = cases[: args.limit]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids = set()
    if out_path.exists():
        for line in out_path.open(encoding="utf-8"):
            line = line.strip()
            if line:
                try:
                    done_ids.add(json.loads(line)["id"])
                except Exception:
                    pass
    if done_ids:
        print(f"Resuming: {len(done_ids)}/{len(cases)} cases already completed in {out_path}")

    t0 = time.time()
    with out_path.open("a", encoding="utf-8") as fout:
        for i, c in enumerate(cases, 1):
            if c["id"] in done_ids:
                continue
            messages = [{"role": "user", "content": c["prompt"]}]
            try:
                text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    **({"enable_thinking": False} if args.disable_thinking else {}),
                )
            except TypeError:
                text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )

            inputs = tokenizer([text], return_tensors="pt").to(device)
            t_case = time.time()
            with torch.no_grad():
                gen_ids = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            new_tokens = gen_ids[0][inputs["input_ids"].shape[1] :]
            pred = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            dt = round(time.time() - t_case, 2)
            rec = {
                "id": c["id"],
                "language": c["language"],
                "gold_triage_level": c["gold_triage_level"],
                "latency_s": dt,
                "prediction": pred,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            if i % 5 == 0 or i == len(cases):
                print(f"[{i}/{len(cases)}] {c['id']} ({c['language']}) {dt}s | {pred[:90].replace(chr(10), ' ')}")

    print(f"Finished {len(cases)} cases in {time.time() - t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
