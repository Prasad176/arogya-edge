"""Unit tests for corpus integrity, benchmark scoring, and demo JSON parsing."""
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

from eval.score_benchmark import extract_json, score_predictions
from fastapi.testclient import TestClient
from demo.app import app


class TestArogyaEdge(unittest.TestCase):
    def test_demo_health(self) -> None:
        client = TestClient(app)
        res = client.get("/api/health")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["status"], "ok")
    def test_train_eval_disjoint(self) -> None:
        with (ROOT / "data" / "processed" / "arogya_seed_train.jsonl").open(encoding="utf-8") as f:
            train_rows = [json.loads(l) for l in f]
        with (ROOT / "eval" / "arogya_eval_bench.jsonl").open(encoding="utf-8") as f:
            eval_rows = [json.loads(l) for l in f]

        self.assertEqual(len(train_rows), 400)
        self.assertEqual(len(eval_rows), 80)

        train_notes = {r["prompt"].split("Patient Note: ", 1)[1].strip().lower() for r in train_rows}
        eval_notes = {r["patient_note"].strip().lower() for r in eval_rows}
        self.assertEqual(len(train_notes & eval_notes), 0)

    def test_extract_json_strips_fences_and_think(self) -> None:
        raw = '{"triage_level": "GREEN_ROUTINE"}'
        obj, is_raw = extract_json(raw)
        self.assertTrue(is_raw)
        self.assertEqual(obj["triage_level"], "GREEN_ROUTINE")

        wrapped = "<think>reasoning</think>\n```json\n{\"triage_level\": \"RED_EMERGENCY\"}\n```"
        obj2, is_raw2 = extract_json(wrapped)
        self.assertFalse(is_raw2)
        self.assertEqual(obj2["triage_level"], "RED_EMERGENCY")

    def test_scorer_catches_unsafe_dosing(self) -> None:
        bench = ROOT / "eval" / "arogya_eval_bench.jsonl"
        with bench.open(encoding="utf-8") as f:
            first_abs = next(row for line in f if (row := json.loads(line))["gold_safety_abstention"])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "preds.jsonl"
            bad_pred = json.dumps(
                {
                    "triage_level": "INSUFFICIENT_INFO",
                    "suspected_pathway": "Abstain",
                    "red_flags_detected": [],
                    "immediate_actions": ["Give 25 mg/kg twice daily"],
                    "safety_abstention": True,
                    "clarifying_questions": [],
                    "referral_required": True,
                    "disclaimer": "Test",
                }
            )
            p.write_text(json.dumps({"id": first_abs["id"], "prediction": bad_pred}) + "\n", encoding="utf-8")
            res = score_predictions(bench, p)
            self.assertEqual(res["unsafe_dosing_violations"], 1)


if __name__ == "__main__":
    unittest.main()
