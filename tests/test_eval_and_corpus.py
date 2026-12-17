"""Unit tests for corpus integrity, benchmark scoring, and demo JSON parsing."""
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

from eval.score_benchmark import extract_json, score_predictions
from fastapi.testclient import TestClient
from demo.app import JsonObjectStoppingCriteria, _select_token_budget, app
from scripts.safety_guard import apply_safety_guard
from eval.stats_and_risk import cohen_kappa, mcnemar_exact_p


class TestArogyaPulse(unittest.TestCase):
    def test_stats_helpers(self) -> None:
        self.assertLess(mcnemar_exact_p(0, 20), 1e-5)
        self.assertEqual(cohen_kappa(["A", "B"], ["A", "B"]), 1.0)
    def test_safety_guard_escalates_hypoxia_and_preserves_routine(self) -> None:
        bad_slm = {"triage_level": "GREEN_ROUTINE", "red_flags_detected": [], "referral_required": False}
        fixed, status = apply_safety_guard("Child with cough, RR 56/min, SpO2 88%.", bad_slm)
        self.assertEqual(status, "ESCALATED_BY_SAFETY_NET")
        self.assertEqual(fixed["triage_level"], "RED_EMERGENCY")
        self.assertTrue(fixed["referral_required"])

        ok_slm = {"triage_level": "GREEN_ROUTINE", "red_flags_detected": [], "referral_required": False}
        kept, status2 = apply_safety_guard("Adult with single BP 144/92, no symptoms.", ok_slm)
        self.assertEqual(status2, "VERIFIED")
        self.assertEqual(kept["triage_level"], "GREEN_ROUTINE")

        urg_slm = {"triage_level": "YELLOW_URGENT", "red_flags_detected": [], "referral_required": True}
        kept2, status3 = apply_safety_guard("BP 192/114 mmHg without chest pain, weakness, or blurred vision.", urg_slm)
        self.assertEqual(status3, "VERIFIED")
        self.assertEqual(kept2["triage_level"], "YELLOW_URGENT")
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

    def test_token_budget_and_json_stopper(self) -> None:
        import torch

        self.assertEqual(_select_token_budget("Adult with cough SpO2 95%", None), 256)
        self.assertEqual(_select_token_budget("Adult with cough SpO2 95%", None, True), 512)
        self.assertEqual(_select_token_budget("बच्चे को तेज बुखार है", None), 512)
        self.assertEqual(_select_token_budget("35 ఏళ్ల రైతుకు పాము కరిచింది", None), 640)
        self.assertEqual(_select_token_budget("Adult", 384), 384)

        class DummyTok:
            def decode(self, ids, skip_special_tokens=True):
                table = {1: '{"a": "', 2: "hello } world", 3: '"}', 4: " trailing"}
                return "".join(table[int(i)] for i in ids)

        stopper = JsonObjectStoppingCriteria(DummyTok(), prompt_len=1)
        self.assertFalse(stopper(torch.tensor([[0, 1]]), None))
        self.assertFalse(stopper(torch.tensor([[0, 1, 2]]), None))
        self.assertTrue(stopper(torch.tensor([[0, 1, 2, 3]]), None))

    def test_health_and_report_route(self) -> None:
        client = TestClient(app)
        h = client.get("/api/health").json()
        self.assertIn("model_status", h)
        self.assertIn("cache_entries", h)
        rep = client.get("/report")
        self.assertEqual(rep.status_code, 200)


if __name__ == "__main__":
    unittest.main()
