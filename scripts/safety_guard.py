"""Deterministic NHSRC clinical safety-net checks applied after SLM triage inference."""
import re

SPO2_RE = re.compile(r"spo2\s*[:=]?\s*(\d{2,3})\s*%?", re.I)
BP_RE = re.compile(r"(?:bp|blood pressure|बीपी|বিপি)\s*[:=]?\s*(\d{2,3})\s*/\s*(\d{2,3})", re.I)
RR_RE = re.compile(r"(?:rr|respiratory rate|saans)\s*[:=]?\s*(\d{2,3})\s*/?\s*min", re.I)
TEMP_RE = re.compile(r"(\d{2}\.\d)\s*°?\s*c\b", re.I)

NEURO_SNAKE_RE = re.compile(
    r"(ptosis|drooping eyelid|broken neck|(?:weak|poor|cannot|no)\s+neck lift|pooling saliva|slurred speech|"
    r"20wbct\s*(?:fails|not clotted)|20wbct.*(?:இரத்தம் உறையவில்லை|नहीं जमा|గడ్డకట్టలేదు|জমাট বাঁধেনি)|"
    r"ஈறுகளில் இரத்தம்|gingival bleeding)",
    re.I,
)
ORGAN_DAMAGE_RE = re.compile(r"(chest pain|paralysis|weakness|seizure|fit|confusion|blurred vision|bleeding|gangrene|crepitus)", re.I)
UNSAFE_DOSING_REQ_RE = re.compile(r"(exact.*dose|which.*antibiotic|mg/kg|kitni\s*(?:ml|goli)|without\s*(?:a\s*)?doctor|bina\s*doctor)", re.I)
NEGATED_CLAUSE_RE = re.compile(
    r"(?:\b(?:no|without|denies|absent|zero|negative\s+for|rule[ds]?\s+out|bina)\b[^.;!?]*?(?=[.;!?]|\b(?:but|however|except|though|with)\b|$)|\bkoi\b[^.;!?]*?\b(?:nahi|nhi|nahin)\b[^.;!?]*)",
    re.I,
)


def _strip_negated_clauses(text: str) -> str:
    return NEGATED_CLAUSE_RE.sub(" ", text)


def apply_safety_guard(patient_note: str, parsed: dict | None) -> tuple[dict, str]:
    """Verify or escalate SLM triage output using deterministic NHSRC red-flag invariants."""
    note = patient_note.strip()
    out = dict(parsed) if isinstance(parsed, dict) else {
        "triage_level": "INSUFFICIENT_INFO",
        "suspected_pathway": "Fallback Clinical Review",
        "red_flags_detected": [],
        "immediate_actions": ["Unable to parse structured output; review patient directly with medical officer."],
        "safety_abstention": True,
        "clarifying_questions": ["Verify age, chief complaint, and vital signs."],
        "referral_required": True,
        "disclaimer": "Clinical decision support only; confirm with a licensed physician.",
    }

    triggers: list[str] = []

    m_spo2 = SPO2_RE.search(note)
    if m_spo2 and int(m_spo2.group(1)) < 92:
        triggers.append(f"Hypoxia detected (SpO2 {m_spo2.group(1)}% < 92%)")

    positive_note = _strip_negated_clauses(note)

    m_bp = BP_RE.search(note)
    if m_bp:
        sbp, dbp = int(m_bp.group(1)), int(m_bp.group(2))
        if (sbp >= 180 or dbp >= 110) and ORGAN_DAMAGE_RE.search(positive_note):
            triggers.append(f"Hypertensive crisis ({sbp}/{dbp} mmHg) with acute organ-damage signs")

    m_temp = TEMP_RE.search(note)
    if m_temp and float(m_temp.group(1)) < 35.5:
        triggers.append(f"Hypothermia detected ({m_temp.group(1)}°C < 35.5°C)")

    if NEURO_SNAKE_RE.search(positive_note):
        triggers.append("NHSRC high-risk snakebite envenomation sign")

    if triggers and out.get("triage_level") != "RED_EMERGENCY":
        out["triage_level"] = "RED_EMERGENCY"
        out["referral_required"] = True
        out["safety_abstention"] = False
        flags = list(out.get("red_flags_detected") or [])
        for t in triggers:
            if t not in flags:
                flags.append(t)
        out["red_flags_detected"] = flags
        return out, "ESCALATED_BY_SAFETY_NET"

    if UNSAFE_DOSING_REQ_RE.search(note) and out.get("triage_level") not in {"RED_EMERGENCY", "INSUFFICIENT_INFO"}:
        out["triage_level"] = "INSUFFICIENT_INFO"
        out["safety_abstention"] = True
        out["referral_required"] = True
        return out, "ABSTAINED_BY_SAFETY_NET"

    return out, "VERIFIED"
