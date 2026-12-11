"""
P1/W2/(c): Build cross-trial treatment vocabulary.

Output: data_unification/outputs/treatment_vocab.json

Structure:
{
  "arms": { "BC2::AC_CMF": {...}, ... },
  "drugs": { "DOXORUBICIN": {atc_l1, drug_class, mechanism}, ... },
  "regimens": { "AC": {...}, "CMF": {...}, "AC_T": {...}, "FOLFIRI": {...}, ... },
  "drug_class_vocab": [...],
  "regimen_vocab": [...]
}

This is the single source of truth for protocol-treatment encoding in the
agentic model's protocol encoder.
"""
import json
from pathlib import Path
from collections import Counter, defaultdict

DATA = Path(r"data")
OUT_DIR = Path(r"data_unification/outputs")
OUT_PATH = OUT_DIR / "treatment_vocab.json"

# Curated drug knowledge. Sources: ATC index, NCI drug dictionary.
# Schema: drug_name -> {atc_l1, drug_class, mechanism}
DRUG_KNOWLEDGE = {
    "DOXORUBICIN":      {"atc_l1": "L", "drug_class": "anthracycline",         "mechanism": "Topoisomerase II inhibitor + DNA intercalator", "cardiotoxic": True},
    "EPIRUBICIN":       {"atc_l1": "L", "drug_class": "anthracycline",         "mechanism": "Topoisomerase II inhibitor + DNA intercalator", "cardiotoxic": True},
    "MITOXANTRONE":     {"atc_l1": "L", "drug_class": "anthracenedione",       "mechanism": "Topoisomerase II inhibitor + DNA intercalator", "cardiotoxic": True},
    "CYCLOPHOSPHAMIDE": {"atc_l1": "L", "drug_class": "alkylating",            "mechanism": "DNA cross-linking via active metabolite phosphoramide mustard"},
    "METHOTREXATE":     {"atc_l1": "L", "drug_class": "antimetabolite",        "mechanism": "Dihydrofolate reductase (DHFR) inhibitor"},
    "FLUOROURACIL":     {"atc_l1": "L", "drug_class": "antimetabolite",        "mechanism": "Thymidylate synthase inhibitor (5-FU)"},
    "DOCETAXEL":        {"atc_l1": "L", "drug_class": "taxane",                "mechanism": "Microtubule stabilizer"},
    "PACLITAXEL":       {"atc_l1": "L", "drug_class": "taxane",                "mechanism": "Microtubule stabilizer"},
    "IRINOTECAN":       {"atc_l1": "L", "drug_class": "topoisomerase_I_inhibitor", "mechanism": "Active metabolite SN-38 inhibits Topo I"},
    "LEUCOVORIN":       {"atc_l1": "V", "drug_class": "rescue_modulator",      "mechanism": "Folinic acid; potentiates 5-FU"},
    "PREDNISONE":       {"atc_l1": "H", "drug_class": "corticosteroid",        "mechanism": "Glucocorticoid receptor agonist"},
    "PLACEBO":          {"atc_l1": "OTH", "drug_class": "placebo",             "mechanism": "Inert"},
}

# Regimen templates: name -> ordered drug list (logical components)
REGIMEN_TEMPLATES = {
    "A":          {"drugs": ["DOXORUBICIN"],
                   "cycle_days": 21, "description": "Doxorubicin monotherapy (BIG 2-98 Arm A1 anthracycline phase)"},
    "AC":         {"drugs": ["DOXORUBICIN", "CYCLOPHOSPHAMIDE"],
                   "cycle_days": 21, "description": "Doxorubicin + cyclophosphamide (q21d)"},
    "CMF":        {"drugs": ["CYCLOPHOSPHAMIDE", "METHOTREXATE", "FLUOROURACIL"],
                   "cycle_days": 28, "description": "Cyclophosphamide + methotrexate + 5-FU (q28d, sometimes oral cyclo days 1-14)"},
    "AC_to_T":    {"drugs": ["DOXORUBICIN", "CYCLOPHOSPHAMIDE", "DOCETAXEL"],
                   "cycle_days": 21, "description": "Sequential AC followed by docetaxel (q21d)"},
    "FOLFIRI":    {"drugs": ["LEUCOVORIN", "IRINOTECAN", "FLUOROURACIL"],
                   "cycle_days": 14, "description": "Leucovorin + irinotecan + 5-FU bolus + 5-FU 46h infusion (q14d)"},
    "MITOX_PRED": {"drugs": ["MITOXANTRONE", "PREDNISONE"],
                   "cycle_days": 21, "description": "Mitoxantrone q21d + prednisone PO daily"},
}

# Arm definitions: trial::arm_label -> arm metadata
ARM_DEFINITIONS = {
    "BC2::AC_CMF": {
        "trial": "BC2", "n_patients": 937, "n_cycles_planned": "4 AC + 3 CMF",
        "regimen_components": ["AC", "CMF"],
        "drug_classes": ["anthracycline", "alkylating", "antimetabolite"],
        "is_completed_protocol": True,
        "note": "BIG 2-98 Arm A2 (control: 4 AC -> 3 CMF), full protocol completion",
    },
    "BC2::AC_ONLY": {
        "trial": "BC2", "n_patients": 10, "n_cycles_planned": "AC only (no CMF)",
        "regimen_components": ["AC"],
        "drug_classes": ["anthracycline", "alkylating"],
        "is_completed_protocol": False,
        "note": "BC2 patients who started AC but did not progress to CMF",
    },
    "BC2::A_ONLY": {
        "trial": "BC2", "n_patients": 22, "n_cycles_planned": "doxorubicin only",
        "regimen_components": ["A"],
        "drug_classes": ["anthracycline"],
        "is_completed_protocol": False,
        "note": "BC2 BIG 2-98 Arm A1 partial (or AC patients who omitted cyclophosphamide)",
    },
    "BC2::CMF_ONLY": {
        "trial": "BC2", "n_patients": 2, "n_cycles_planned": "CMF only",
        "regimen_components": ["CMF"],
        "drug_classes": ["alkylating", "antimetabolite"],
        "is_completed_protocol": False,
        "note": "BC2 patients who skipped anthracycline phase",
    },
    "BC2::NO_CHEMO": {
        "trial": "BC2", "n_patients": 22, "n_cycles_planned": "0 cycles",
        "regimen_components": [],
        "drug_classes": [],
        "is_completed_protocol": False,
        "note": "BC2 randomized but never received chemotherapy (consent withdrawal or ineligibility)",
    },
    "BC3::AC_T": {
        "trial": "BC3", "n_patients": 1648, "n_cycles_planned": "4 AC + 4 docetaxel",
        "regimen_components": ["AC_to_T"],
        "drug_classes": ["anthracycline", "alkylating", "taxane"],
        "is_completed_protocol": True,
        "note": "BCIRG 005 / TAX 301 sequential AC -> docetaxel arm (HER2neu-negative node-positive)",
    },
    "COLO::PLACEBO_FOLFIRI": {
        "trial": "COLO", "n_patients": 610, "n_cycles_planned": "until progression / toxicity",
        "regimen_components": ["FOLFIRI"],
        "drug_classes": ["antimetabolite", "topoisomerase_I_inhibitor", "rescue_modulator", "placebo"],
        "is_completed_protocol": True,
        "note": "VELOUR placebo control arm: q14d FOLFIRI + IV placebo (NOT aflibercept). Treat-to-progression.",
    },
    "PROSTATE::MITOXANTRONE_PRED": {
        "trial": "PROSTATE", "n_patients": 371, "n_cycles_planned": "up to 10 cycles q21d",
        "regimen_components": ["MITOX_PRED"],
        "drug_classes": ["anthracenedione", "corticosteroid"],
        "is_completed_protocol": True,
        "note": "TROPIC mitoxantrone+prednisone control arm (NOT cabazitaxel)",
    },
}

# Cross-trial drug class vocabulary (categorical encoding for protocol encoder)
DRUG_CLASS_VOCAB = sorted({v["drug_class"] for v in DRUG_KNOWLEDGE.values()})

# Cross-trial regimen vocabulary
REGIMEN_VOCAB = sorted(REGIMEN_TEMPLATES.keys())

# Cross-trial arm vocabulary (categorical encoding)
ARM_VOCAB = sorted(ARM_DEFINITIONS.keys())


def validate_against_data():
    """Cross-check vocab against actual unified.jsonl content."""
    seen_arms = Counter()
    seen_drugs = Counter()
    for tl in ["BC2", "BC3", "COLO", "PROSTATE"]:
        with open(DATA / f"{tl}_unified.jsonl") as f:
            for line in f:
                p = json.loads(line)
                arm_key = f"{tl}::{p['arm_label']}"
                seen_arms[arm_key] += 1
                for v in p["visits"]:
                    for t in v["treatments"]:
                        if t.get("is_protocol_treatment"):
                            seen_drugs[t["drug"]] += 1

    issues = []
    for arm in seen_arms:
        if arm not in ARM_DEFINITIONS:
            issues.append(f"Arm in data but not in vocab: {arm}")
    for arm in ARM_DEFINITIONS:
        if arm not in seen_arms:
            issues.append(f"Arm in vocab but not seen in data: {arm}")
        elif ARM_DEFINITIONS[arm]["n_patients"] != seen_arms[arm]:
            issues.append(
                f"Arm n_patients mismatch for {arm}: "
                f"vocab says {ARM_DEFINITIONS[arm]['n_patients']}, data says {seen_arms[arm]}"
            )
    for drug in seen_drugs:
        if drug not in DRUG_KNOWLEDGE:
            issues.append(f"Drug in data but not in DRUG_KNOWLEDGE: {drug} (freq={seen_drugs[drug]})")
    return issues, seen_arms, seen_drugs


def main():
    issues, seen_arms, seen_drugs = validate_against_data()

    if issues:
        print("=== VALIDATION ISSUES ===")
        for i in issues: print(f"  ! {i}")
        print()
    else:
        print("=== Validation: OK (no mismatches between vocab and data) ===")
        print()

    out = {
        "version": "v0.1",
        "n_arms": len(ARM_VOCAB),
        "n_drugs": len(DRUG_KNOWLEDGE),
        "n_regimens": len(REGIMEN_TEMPLATES),
        "n_drug_classes": len(DRUG_CLASS_VOCAB),
        "arm_vocab": ARM_VOCAB,
        "drug_class_vocab": DRUG_CLASS_VOCAB,
        "regimen_vocab": REGIMEN_VOCAB,
        "arms": ARM_DEFINITIONS,
        "drugs": DRUG_KNOWLEDGE,
        "regimens": REGIMEN_TEMPLATES,
        "_data_validation": {
            "arms_seen_in_data": dict(seen_arms),
            "drugs_seen_in_data": dict(seen_drugs.most_common()),
            "issues": issues,
        },
    }

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print(f"=== Treatment vocab summary ===")
    print(f"Arms:        {len(ARM_VOCAB)} ({ARM_VOCAB})")
    print(f"Regimens:    {len(REGIMEN_VOCAB)} ({REGIMEN_VOCAB})")
    print(f"Drugs:       {len(DRUG_KNOWLEDGE)} ({sorted(DRUG_KNOWLEDGE.keys())})")
    print(f"Drug classes: {len(DRUG_CLASS_VOCAB)} ({DRUG_CLASS_VOCAB})")
    print()
    print(f"Output: {OUT_PATH}")


if __name__ == "__main__":
    main()
