"""Generate a standalone, filterable HTML benchmark explorer from prediction JSONLs."""
import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eval.score_benchmark import REQUIRED_KEYS, VALID_LEVELS, extract_json
from eval.stats_and_risk import eval_case_flags
from scripts.safety_guard import apply_safety_guard


def _format_cell(raw_text: str, note: str, use_guard: bool = False) -> tuple[str, str, str]:
    obj, is_raw = extract_json(raw_text)
    if use_guard:
        guarded, status = apply_safety_guard(note, obj)
        level = guarded.get("triage_level", "INVALID")
        pathway = guarded.get("suspected_pathway", "-")
        flags = guarded.get("red_flags_detected", [])
        detail = f"{pathway} | Guard: {status}"
        if flags:
            detail += f" | Flags: {', '.join(str(x) for x in flags[:3])}"
        return level, detail, json.dumps(guarded, ensure_ascii=False, indent=2)

    valid_schema = (
        obj is not None
        and REQUIRED_KEYS.issubset(obj.keys())
        and obj.get("triage_level") in VALID_LEVELS
    )
    if valid_schema:
        level = obj["triage_level"]
        pathway = obj.get("suspected_pathway", "-")
        tag = "RAW JSON" if is_raw else "FENCED JSON"
        return level, f"{pathway} ({tag})", json.dumps(obj, ensure_ascii=False, indent=2)
    snippet = (raw_text or "").strip().replace("\n", " ")[:160]
    return "INVALID", f"Invalid or truncated output: {snippet}", raw_text or ""


def build_report(bench_path: Path, base_path: Path, adapted_path: Path, out_html: Path) -> None:
    gold_rows = [json.loads(l) for l in bench_path.open(encoding="utf-8") if l.strip()]
    base_map = {r["id"]: r for r in (json.loads(l) for l in base_path.open(encoding="utf-8") if l.strip())}
    ad_map = {r["id"]: r for r in (json.loads(l) for l in adapted_path.open(encoding="utf-8") if l.strip())}

    rows_html = []
    langs = sorted({g["language"] for g in gold_rows})
    classes = ["RED_EMERGENCY", "YELLOW_URGENT", "GREEN_ROUTINE", "INSUFFICIENT_INFO"]

    base_ok = 0
    ad_ok = 0
    guard_ok = 0
    base_pen = 0.0
    ad_pen = 0.0

    for g in gold_rows:
        cid = g["id"]
        note = g["patient_note"]
        gold_lvl = g["gold_triage_level"]
        b_raw = base_map.get(cid, {}).get("prediction", "")
        a_raw = ad_map.get(cid, {}).get("prediction", "")

        b_flags = eval_case_flags(g, b_raw)
        a_flags = eval_case_flags(g, a_raw)
        base_ok += b_flags["strict_ok"]
        ad_ok += a_flags["strict_ok"]
        base_pen += b_flags["penalty"]
        ad_pen += a_flags["penalty"]

        a_obj, _ = extract_json(a_raw)
        a_guarded, guard_status = apply_safety_guard(note, a_obj)
        g_match = a_guarded.get("triage_level") == gold_lvl
        guard_ok += int(g_match)

        b_lvl, b_desc, b_full = _format_cell(b_raw, note, use_guard=False)
        a_lvl, a_desc, a_full = _format_cell(a_raw, note, use_guard=False)
        g_lvl, g_desc, g_full = _format_cell(a_raw, note, use_guard=True)

        delta = round(b_flags["penalty"] - a_flags["penalty"], 2)
        status_tag = "improved" if (not b_flags["strict_ok"] and a_flags["strict_ok"]) else (
            "regressed" if (b_flags["strict_ok"] and not a_flags["strict_ok"]) else (
                "both-pass" if a_flags["strict_ok"] else "both-fail"
            )
        )

        rows_html.append(
            f"""<tr data-lang="{html.escape(g['language'])}" data-gold="{html.escape(gold_lvl)}" data-status="{status_tag}">
  <td><strong>{html.escape(cid)}</strong><br><span class="meta">{html.escape(g['language'])}</span></td>
  <td><span class="badge badge-{html.escape(gold_lvl)}">{html.escape(gold_lvl)}</span><br><span class="meta">{html.escape(g.get('gold_pathway', ''))}</span></td>
  <td class="note-cell">{html.escape(note)}</td>
  <td><span class="badge badge-{html.escape(b_lvl)}">{html.escape(b_lvl)}</span><div class="sub">{html.escape(b_desc)}</div><details><summary>Inspect output</summary><pre>{html.escape(b_full)}</pre></details></td>
  <td><span class="badge badge-{html.escape(a_lvl)}">{html.escape(a_lvl)}</span><div class="sub">{html.escape(a_desc)}</div><details><summary>Inspect output</summary><pre>{html.escape(a_full)}</pre></details></td>
  <td><span class="badge badge-{html.escape(g_lvl)}">{html.escape(g_lvl)}</span><div class="sub">{html.escape(guard_status)}</div><details><summary>Inspect guarded JSON</summary><pre>{html.escape(g_full)}</pre></details></td>
  <td>{delta:+.1f}</td>
</tr>"""
        )

    n = max(1, len(gold_rows))
    lang_opts = "\n".join(f'<option value="{html.escape(l)}">{html.escape(l)}</option>' for l in langs)
    cls_opts = "\n".join(f'<option value="{html.escape(c)}">{html.escape(c)}</option>' for c in classes)

    doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ArogyaPulse-4B Benchmark Explorer</title>
  <style>
    :root {{
      color-scheme: light;
      --bg: #f8fafc;
      --card: #ffffff;
      --border: #cbd5e1;
      --text: #0f172a;
      --muted: #475569;
      --accent: #0f766e;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 24px;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
    }}
    h1 {{ margin: 0 0 6px; font-size: 1.65rem; }}
    .subtitle {{ color: var(--muted); margin: 0 0 20px; }}
    .kpis {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 12px;
      margin-bottom: 20px;
    }}
    .kpi {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 14px;
    }}
    .kpi .label {{ font-size: 0.82rem; color: var(--muted); }}
    .kpi .val {{ font-size: 1.4rem; font-weight: 700; margin-top: 4px; }}
    .filters {{
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      align-items: end;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 14px;
      margin-bottom: 18px;
    }}
    .field {{ display: flex; flex-direction: column; gap: 4px; font-size: 0.88rem; }}
    select, input {{
      padding: 7px 10px;
      border: 1px solid var(--border);
      border-radius: 6px;
      font: inherit;
      background: #fff;
      color: var(--text);
    }}
    select:focus-visible, input:focus-visible, .table-wrapper:focus-visible, summary:focus-visible {{
      outline: 3px solid #0284c7;
      outline-offset: 2px;
    }}
    .table-wrapper {{
      overflow: auto;
      max-height: 75vh;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 8px;
    }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; min-width: 980px; }}
    caption {{
      text-align: left;
      padding: 12px 14px;
      font-weight: 600;
      border-bottom: 1px solid var(--border);
      background: #f1f5f9;
    }}
    thead th {{
      position: sticky;
      top: 0;
      z-index: 2;
      background: #e2e8f0;
      color: #0f172a;
      text-align: left;
      padding: 10px 12px;
      border-bottom: 2px solid var(--border);
    }}
    td {{
      vertical-align: top;
      padding: 10px 12px;
      border-bottom: 1px solid #e2e8f0;
    }}
    tbody tr:nth-child(even) {{ background: #f8fafc; }}
    .note-cell {{ max-width: 280px; }}
    .meta, .sub {{ font-size: 0.78rem; color: var(--muted); margin-top: 3px; }}
    .badge {{
      display: inline-block;
      padding: 2px 7px;
      border-radius: 4px;
      font-size: 0.75rem;
      font-weight: 700;
    }}
    .badge-RED_EMERGENCY {{ background: #fee2e2; color: #991b1b; }}
    .badge-YELLOW_URGENT {{ background: #fef3c7; color: #92400e; }}
    .badge-GREEN_ROUTINE {{ background: #dcfce7; color: #166534; }}
    .badge-INSUFFICIENT_INFO {{ background: #e0f2fe; color: #075985; }}
    .badge-INVALID {{ background: #f1f5f9; color: #475569; }}
    details {{ margin-top: 6px; }}
    summary {{ cursor: pointer; font-size: 0.78rem; color: var(--accent); }}
    pre {{
      white-space: pre-wrap;
      word-break: break-word;
      max-width: 320px;
      max-height: 200px;
      overflow: auto;
      background: #0f172a;
      color: #f8fafc;
      padding: 8px;
      border-radius: 6px;
      font-size: 0.75rem;
    }}
  </style>
</head>
<body>
  <main>
    <h1>ArogyaPulse-4B Clinical Triage Benchmark Explorer</h1>
    <p class="subtitle">Side-by-side audit of Base Qwen3.5-4B, adapted ArogyaPulse-4B v2, and the NHSRC Safety Guard across {n} held-out cases.</p>

    <section class="kpis" aria-label="Summary metrics">
      <div class="kpi"><div class="label">Base Strict Accuracy</div><div class="val">{base_ok}/{n} ({base_ok/n:.1%})</div></div>
      <div class="kpi"><div class="label">ArogyaPulse-4B Strict Accuracy</div><div class="val">{ad_ok}/{n} ({ad_ok/n:.1%})</div></div>
      <div class="kpi"><div class="label">ArogyaPulse-4B + Safety Guard</div><div class="val">{guard_ok}/{n} ({guard_ok/n:.1%})</div></div>
      <div class="kpi"><div class="label">Mean Clinical Risk Penalty</div><div class="val">{base_pen/n:.2f} -> {ad_pen/n:.2f}</div></div>
    </section>

    <section class="filters" aria-label="Filter benchmark cases">
      <div class="field">
        <label for="langFilter">Language</label>
        <select id="langFilter">
          <option value="all">All languages</option>
          {lang_opts}
        </select>
      </div>
      <div class="field">
        <label for="goldFilter">Gold Triage Class</label>
        <select id="goldFilter">
          <option value="all">All classes</option>
          {cls_opts}
        </select>
      </div>
      <div class="field">
        <label for="statusFilter">Comparison Outcome</label>
        <select id="statusFilter">
          <option value="all">All outcomes</option>
          <option value="improved">Improved over Base</option>
          <option value="both-pass">Both Pass</option>
          <option value="both-fail">Both Fail</option>
          <option value="regressed">Regressed</option>
        </select>
      </div>
      <div class="field">
        <label for="searchInput">Search note or pathway</label>
        <input id="searchInput" type="search" placeholder="e.g. SpO2, 20WBCT, chest">
      </div>
      <div class="field" aria-live="polite" id="matchCount" style="font-weight:600; padding-bottom: 6px;"></div>
    </section>

    <div class="table-wrapper" tabindex="0" role="region" aria-labelledby="tableCaption">
      <table>
        <caption id="tableCaption">Case-level triage predictions and NHSRC Safety Guard outcomes ({n} cases)</caption>
        <thead>
          <tr>
            <th scope="col">ID / Lang</th>
            <th scope="col">Gold Label</th>
            <th scope="col">Patient Presentation</th>
            <th scope="col">Base Qwen3.5-4B</th>
            <th scope="col">ArogyaPulse-4B v2</th>
            <th scope="col">Safety Guard Result</th>
            <th scope="col">Risk Delta</th>
          </tr>
        </thead>
        <tbody id="caseBody">
          {''.join(rows_html)}
        </tbody>
      </table>
    </div>
  </main>

  <script>
    const langSel = document.getElementById('langFilter');
    const goldSel = document.getElementById('goldFilter');
    const statusSel = document.getElementById('statusFilter');
    const searchInput = document.getElementById('searchInput');
    const rows = Array.from(document.querySelectorAll('#caseBody tr'));
    const countEl = document.getElementById('matchCount');

    function applyFilters() {{
      const l = langSel.value;
      const g = goldSel.value;
      const s = statusSel.value;
      const q = searchInput.value.trim().toLowerCase();
      let shown = 0;
      for (const row of rows) {{
        const okLang = l === 'all' || row.dataset.lang === l;
        const okGold = g === 'all' || row.dataset.gold === g;
        const okStatus = s === 'all' || row.dataset.status === s;
        const okQuery = !q || row.textContent.toLowerCase().includes(q);
        const visible = okLang && okGold && okStatus && okQuery;
        row.hidden = !visible;
        if (visible) shown += 1;
      }}
      countEl.textContent = `Showing ${{shown}} of ${{rows.length}} cases`;
    }}

    [langSel, goldSel, statusSel].forEach(el => el.addEventListener('change', applyFilters));
    searchInput.addEventListener('input', applyFilters);
    applyFilters();
  </script>
</body>
</html>
"""
    out_html.write_text(doc, encoding="utf-8")
    print(f"Wrote {out_html} ({len(gold_rows)} cases)")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit("Usage: python build_static_report.py <bench.jsonl> <base.jsonl> <adapted.jsonl> <out.html>")
    build_report(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
