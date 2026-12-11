"""
P0#4: Rule coverage audit.

Three layers reported:
  (a) Encoded rules per trial: count of safety_thresholds in protocol_spec/{trial}.json
      plus structural rules (max_delay_days, max_reductions_per_drug).
  (b) Reference rules from the published protocol fact-sheet: count of explicit
      dose-modification, delay, off-treatment-trigger statements in the
      protocol summary text (extracted by hand-keyword search).
  (c) Exercise rate: from the E5 200-trajectory log, count how many encoded
      rule_ids are actually triggered at least once across the 200 runs.

Output: runs/protocol_on_50ep_v2/rule_coverage/audit.json
"""
import json, re
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent
TRIALS = ["BC1", "BC2", "COLO", "PROSTATE"]

# Patterns to count "rule-like" statements in the protocol summary text
RULE_PATTERNS = [
    r"\bdose\s+(?:reduc|modif|adjust|delay)",
    r"\bgrade\s*[3-4]\b",
    r"\bdiscontinu",
    r"\bdelay",
    r"\bsuspend",
    r"\bgranulocyt|\bg-?csf|\bfilgrastim|\bpegfilgrastim",
    r"\bANC|absolute neutrophil",
    r"\bplatelet",
    r"\bthrombocytop",
    r"\bneutropen",
    r"\bfebrile neutropen|\bFN\b",
    r"\bstomatitis|\bmucositis",
    r"\bhand[-\s]?foot",
    r"\bnephrotox|\bcreat",
    r"\bhepatotox|\bbilirubin",
    r"\boff[-\s]treatment|\boff[-\s]study|\bwithdraw",
    r"\bcumulative\s+dose",
]


def count_encoded_rules(spec: dict) -> dict:
    safety = spec.get("safety_thresholds", []) or []
    return {
        "n_safety_thresholds": len(safety),
        "n_lab_rules": sum(1 for r in safety if "test" in r),
        "n_ae_rules": sum(1 for r in safety if "ae_term" in r or "ae_term_keywords" in r or "ae_soc" in r),
        "n_off_treatment_triggers": (1 if spec.get("max_delay_days") else 0)
                                     + sum(1 for r in safety if str(r.get("action", "")).lower() == "discontinue"),
        "max_delay_days": spec.get("max_delay_days"),
        "max_reductions_per_drug": spec.get("max_reductions_per_drug"),
        "dose_levels_drugs": list((spec.get("dose_levels") or {}).keys()),
        "rule_ids": [r.get("id") for r in safety],
    }


def count_protocol_text_rules(text: str) -> dict:
    counts = {}
    for pat in RULE_PATTERNS:
        m = re.findall(pat, text, flags=re.IGNORECASE)
        counts[pat] = len(m)
    # Heuristic: a "rule-like statement" = sentence with at least one rule keyword + dose/delay action
    sentences = re.split(r"(?<=[.!?])\s+", text)
    rule_sentences = []
    for s in sentences:
        sl = s.lower()
        has_grade_or_ae = any(re.search(p, sl) for p in [r"\bgrade\s*[1-4]", r"neutropen", r"thrombocytop", r"stomatitis", r"febrile", r"diarrho?ea", r"creat", r"bilirubin", r"anc"])
        has_action = any(re.search(p, sl) for p in [r"reduc", r"delay", r"suspend", r"discontinu", r"hold", r"withdraw"])
        if has_grade_or_ae and has_action:
            rule_sentences.append(s.strip())
    return {
        "keyword_hit_counts": counts,
        "n_rule_like_sentences": len(rule_sentences),
        "rule_sentences_sample": rule_sentences[:6],
    }


def count_exercised_rules(e5_log_path: Path) -> dict:
    if not e5_log_path.exists():
        return {"error": f"missing {e5_log_path}"}
    data = json.load(open(e5_log_path))
    rows = data.get("per_run") or []
    # The agentic_metrics.json doesn't store per-violation breakdown; use counterfactual_4arms.json instead
    return {"note": "exercise count needs the agent_eval/counterfactual_4arms.json log"}


def count_exercised_rules_from_e5(e5_path: Path) -> dict:
    if not e5_path.exists():
        return {"error": f"missing {e5_path}", "exercised_rule_ids": {}}
    data = json.load(open(e5_path))
    rows = data.get("per_run") or []
    raw_counter = Counter(); final_counter = Counter(); resolved_counter = Counter()
    for r in rows:
        for rid, c in (r.get("raw_rule_id_counts") or {}).items():
            raw_counter[rid] += c
        for rid, c in (r.get("final_rule_id_counts") or {}).items():
            final_counter[rid] += c
        for rid, c in (r.get("resolved_rule_id_counts") or {}).items():
            resolved_counter[rid] += c
    if not raw_counter:
        return {
            "error": "per_run rows lack rule_id breakdown; re-run eval_e5_agentic.py with the updated script that captures raw/final/resolved_rule_id_counts",
            "exercised_rule_ids": {},
        }
    per_rule = {}
    for rid in raw_counter:
        raw = raw_counter[rid]
        fin = final_counter.get(rid, 0)
        res = resolved_counter.get(rid, 0)
        per_rule[rid] = {
            "raw": raw, "final_unresolved": fin, "resolved": res,
            "resolution_rate": (res / raw) if raw else None,
        }
    return {
        "n_unique_rules_triggered": len(raw_counter),
        "n_violations_total_raw": int(sum(raw_counter.values())),
        "n_violations_total_final": int(sum(final_counter.values())),
        "n_violations_total_resolved": int(sum(resolved_counter.values())),
        "per_rule": per_rule,
    }


def main():
    audit = {}
    for trial in TRIALS:
        spec = json.load(open(ROOT / "protocol_spec" / f"{trial}.json"))
        encoded = count_encoded_rules(spec)
        # Protocol text: take from data_unification/protocol_summaries/{TRIAL}_*.txt
        summary_dir = ROOT / "data_unification" / "protocol_summaries"
        cands = list(summary_dir.glob(f"{trial}_*_protocol_summary.txt"))
        text_summary = {}
        if cands:
            text = cands[0].read_text(encoding="utf-8", errors="ignore")
            text_summary = count_protocol_text_rules(text)
            text_summary["source_file"] = str(cands[0].name)
            text_summary["text_chars"] = len(text)
        audit[trial] = {
            "encoded_rules": encoded,
            "protocol_text_rule_estimate": text_summary,
        }

    # Exercise audit (BC1 only, from E5 200-trajectory log)
    e5 = ROOT / "runs" / "protocol_on_50ep_v2" / "e5_eval" / "agentic_metrics.json"
    audit["BC1_exercised"] = count_exercised_rules_from_e5(e5)

    # Print summary
    print("=" * 70)
    print("Rule coverage audit")
    print("=" * 70)
    for trial in TRIALS:
        e = audit[trial]["encoded_rules"]
        t = audit[trial]["protocol_text_rule_estimate"]
        print(f"\n[{trial}]")
        print(f"  Encoded:  {e['n_safety_thresholds']} safety rules ({e['n_lab_rules']} lab, {e['n_ae_rules']} AE), {e['n_off_treatment_triggers']} off-treatment triggers")
        print(f"  Protocol-text rule-like sentences (heuristic): {t.get('n_rule_like_sentences', '?')}  (source: {t.get('source_file', '?')})")
        n_enc = e["n_safety_thresholds"]
        n_text = t.get("n_rule_like_sentences", 0)
        if n_text:
            print(f"  Coverage estimate (encoded / text-rule-like): {n_enc}/{n_text} = {n_enc/max(n_text,1)*100:.1f}%")
    ex = audit["BC1_exercised"]
    if "exercised_rule_ids" in ex:
        bc1_enc = audit["BC1"]["encoded_rules"]["n_safety_thresholds"]
        n_triggered = ex.get("n_unique_rules_triggered", 0)
        print(f"\n[BC1 exercise (200 trajectories)]")
        print(f"  Unique rule_ids triggered:  {n_triggered}/{bc1_enc} = {n_triggered/max(bc1_enc,1)*100:.1f}% encoded-rule exercise rate")
        print(f"  Total violations across 200 trajectories: {ex.get('n_violations_total', 0)}")
        print(f"  Per-rule breakdown:")
        for rid, c in sorted(ex["exercised_rule_ids"].items(), key=lambda x: -x[1])[:10]:
            print(f"    {rid:<35s}  {c:>4d}")

    out_dir = ROOT / "runs" / "protocol_on_50ep_v2" / "rule_coverage"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "audit.json", "w") as f:
        json.dump(audit, f, indent=2, default=str)
    print(f"\nSaved to {out_dir}/audit.json")


if __name__ == "__main__":
    main()
