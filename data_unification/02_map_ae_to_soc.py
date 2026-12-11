"""
P1/W1/step-1.2: Map 443 normalized AE terms to MedDRA SOC (27 classes).

SOC code legend (3-letter):
  BLD Blood and lymphatic system disorders
  CRD Cardiac disorders
  EAR Ear and labyrinth disorders
  END Endocrine disorders
  EYE Eye disorders
  GI  Gastrointestinal disorders
  GEN General disorders and administration site conditions
  HEP Hepatobiliary disorders
  IMM Immune system disorders
  INF Infections and infestations
  INJ Injury, poisoning and procedural complications
  INV Investigations
  MET Metabolism and nutrition disorders
  MSK Musculoskeletal and connective tissue disorders
  NEO Neoplasms benign, malignant and unspecified
  NER Nervous system disorders
  PSY Psychiatric disorders
  REN Renal and urinary disorders
  REP Reproductive system and breast disorders
  RES Respiratory, thoracic and mediastinal disorders
  SKN Skin and subcutaneous tissue disorders
  SUR Surgical and medical procedures
  VAS Vascular disorders
  OTH placeholder / untranslatable / coding artifact
"""
import os
import pandas as pd

OUT_DIR = r"data_unification/outputs"

# ---- master mapping dict -----------------------------------------------------
# Author note: BC2/BC3 use legacy NCICTC abbreviations; COLO/PROSTATE use MedDRA PT.
# Where ambiguous, I follow MedDRA primary SOC convention (MedDRA v25 lookup mentally
# applied for the 17 shared-by-3+ trials terms; rest is structurally inferred).
M = {
    # === shared by 4 trials (PRIORITY REVIEW) ===
    "ASTHENIA": "GEN", "DEPRESSION": "PSY", "ARTHRALGIA": "MSK", "STOMATITIS": "GI",
    "RHINITIS": "RES", "HEADACHE": "NER", "INSOMNIA": "PSY", "NAUSEA": "GI",
    "DIZZINESS": "NER", "ALOPECIA": "SKN",
    # === shared by 3 trials (PRIORITY REVIEW) ===
    "DYSPEPSIA": "GI", "DYSURIA": "REN", "DRY MOUTH": "GI", "RASH": "SKN",
    "ANOREXIA": "MET", "PAIN": "GEN", "LEUKOPENIA": "BLD",
    # === shared by 2 trials ===
    "ARRHYTHMIA": "CRD", "THROMBOPHLEB DEEP": "VAS", "THROMBOCYTOPENIA": "BLD",
    "THROMBOPHLEB": "VAS", "TASTE PERVERS": "NER", "WEIGHT INC": "INV",
    "VULVOVAGINAL DIS": "REP", "WEIGHT DECREASED": "INV", "ULCER SKIN": "SKN",
    "URIN URGENCY": "REN", "UG DIS": "REN", "BLEPHARITIS": "EYE", "ASTHMA": "RES",
    "ABSCESS": "INF", "ABDO SYND ACUTE": "GI", "WEIGHT DEC": "INV",
    "SINUSITIS": "INF", "BRONCHITIS": "INF", "CARDIOMYOPATHY": "CRD",
    "RHINORRHOEA": "RES", "RECTAL DIS": "GI", "REACT UNEVAL": "OTH",
    "RADIAT INJ": "INJ", "SEPSIS": "INF", "PRURITUS": "SKN", "PROCTITIS": "GI",
    "CRAMPS LEG": "MSK", "COUGH INC": "RES", "COUGH": "RES", "CONVULS": "NER",
    "CONSTIPATION": "GI", "PYREXIA": "GEN", "CONSTIP": "GI",
    "CONJUNCTIVITIS": "EYE", "CHOLECYST": "HEP", "COAGUL DIS": "BLD",
    "PNEUMONIA": "INF", "TACHYCARDIA": "CRD", "SYNCOPE": "NER",
    "TENOSYNOVITIS": "MSK", "SWEAT": "SKN", "SPEECH DIS": "NER",
    "SKIN DRY": "SKN", "SKIN DIS": "SKN", "CELLULITIS": "INF",
    "BACK PAIN": "MSK", "ARTHRITIS": "MSK", "ABDOMINAL PAIN": "GI",
    "DECREASED APPETITE": "MET", "DEHYDRAT": "MET", "DERM FUNG": "INF",
    "DIABETES MELL": "MET", "PAROSMIA": "NER", "DIARRHEA": "GI",
    "PERIPHERAL SENSORY NEUROPATHY": "NER", "PERSON DIS": "PSY",
    "PNEUMOTHORAX": "RES", "PHARYNGITIS": "INF", "PHLEB": "VAS",
    "DYSPNEA": "RES", "PAIN KIDNEY": "REN", "PAIN IN EXTREMITY": "MSK",
    "PANCYTOPENIA": "BLD", "DEAF": "EAR", "DYSGEUSIA": "NER",
    "DYSMENORRHEA": "REP", "DYSPAREUNIA": "REP", "DRY EYE": "EYE",
    "DIARRHOEA": "GI", "PAIN EYE": "EYE", "PAIN EAR": "EAR",
    "DIPLOPIA": "EYE", "PAIN CHEST": "GEN", "PAIN BREAST": "REP",
    "PAIN BIL": "HEP", "DYSPNOEA": "RES", "DYSPHAGIA": "GI",
    "PALPITAT": "CRD", "CYST": "GEN", "CYSTITIS": "INF",
    "OTITIS EXT": "EAR", "OTITIS MED": "EAR", "EFFUS PERICARD": "CRD",
    "EMB PULM": "RES", "EDEMA PERIPH": "GEN", "EDEMA CONJUNCT": "EYE",
    "EDEMA": "GEN", "EFFUS PLEURAL": "RES", "FEBRILE NEUTROPENIA": "BLD",
    "FATIGUE": "GEN", "ESOPHAGITIS": "GI", "EPISTAXIS": "RES",
    "ENZYME ABNORM": "INV", "ENTEROCOL": "GI", "EMOTION LABIL": "PSY",
    "EAR DIS": "EAR", "OPHTHALMITIS": "EYE", "OEDEMA PERIPHERAL": "GEN",
    "NOCTURIA": "REN", "NODULE SKIN": "SKN", "NEUROPATHY PERIPHERAL": "NER",
    "NEUROPATHY": "NER", "NERVOUSNESS": "PSY", "NEUTROPENIA": "BLD",
    "GINGIVITIS": "GI", "GASTROENTERITIS": "INF", "FLU SYND": "INF",
    "PAIN BONE": "MSK", "PAIN BACK": "MSK", "PAIN ABDO": "GI",
    "PAIN NECK": "MSK", "PARAESTHESIA": "NER", "NAIL DIS": "SKN",
    "NEOPL BREAST": "NEO", "FEVER": "GEN", "FLATUL": "GI",
    "GASTRITIS": "GI", "MUCOUS MEM DIS": "GEN", "MYALGIA": "MSK",
    "MUSCULOSKELETAL PAIN": "MSK", "METRORRHAGIA": "REP", "MENS DIS": "REP",
    "MENORRHAGIA": "REP", "MENOPAUSE": "REP", "MASTITIS": "INF",
    "MONILIA VAGINA": "INF", "MUSCULOSKELETAL CHEST PAIN": "MSK",
    "MUSCLE SPASMS": "MSK", "HEM RECTAL": "GI", "HEM VAGINAL": "REP",
    "HEM": "VAS", "HEM GI": "GI", "LYMPHADENO": "BLD", "LUNG DIS": "RES",
    "LIVER FUNC ABNORM": "HEP", "LYMPHANGITIS": "INF", "LIBIDO DEC": "PSY",
    "LEUKORRHEA": "REP", "HYPERGLYCEM": "MET", "HIRSUTISM": "SKN",
    "HERPES ZOSTER": "INF", "LYMPHEDEMA": "VAS", "MONILIA ORAL": "INF",
    "MONILIA": "INF", "LACRIMATION INCREASED": "EYE", "HEMATURIA": "REN",
    "HERPES SIMPLEX": "INF", "LACRIMATION DIS": "EYE",
    "ISCHEMIA MYOCARD": "CRD", "INJURY ACCID": "INJ", "KIDNEY FAIL": "REN",
    "KIDNEY FUNC ABNORM": "REN", "HYPOKALEM": "MET", "HYPERTENS": "VAS",
    "HYPERHIDROSIS": "SKN", "INFECT URIN TRACT": "INF", "INFECT": "INF",
    "HYPOTHYR": "END", "INJECT SITE REACT": "GEN", "HYPOTENS": "VAS",
    "VOMIT": "GI", "VOMITING": "GI", "VOICE ALTERAT": "RES",
    "VISION ABNORM": "EYE", "VASODILAT": "VAS", "VASC DIS PERIPH": "VAS",
    "VERTIGO": "EAR", "VEIN VARICOSE": "VAS", "ANXIETY": "PSY",
    "VAGINITIS": "INF", "AMNESIA": "NER", "ANEMIA": "BLD",
    "AMENORRHEA": "REP", "AMBLYOPIA": "EYE", "ALLERG REACT": "IMM",
    "ABSCESS PERIODONT": "INF",
    # === single-trial entries ===
    "ABSZESS LEFT SIDE": "INF", "ACNE": "SKN", "ADENOMA THYR": "NEO",
    "AGITATION": "PSY", "ANAEMIA": "BLD", "APNEA": "RES",
    "APPETITE INC": "MET", "URTICARIA": "SKN", "UTER DIS": "REP",
    "UTER FIBROID ENLARGE": "REP", "UVEITIS": "EYE", "VASC DIS": "VAS",
    "VITREOUS DIS": "EYE", "ABSCESS BREAST": "INF", "HYPOTENS POST": "VAS",
    "HYPOXIA": "RES", "ILEUS": "GI", "INCONTIN URIN": "REN",
    "INFECT VIRAL": "INF", "INFECTION": "INF",
    "INFECTION (DOCUMENTED CLINICALLY OR MICROBIOLOGICALLY WITH GR3 OR 4 NEUTROPENIA)": "INF",
    "INFECTION WITHOUT NEUTROPENIA": "INF",
    "INFECTION/FEBRILE NEUTROPENIA-OTHER (SPECIFY, __________)": "INF",
    "INFLAM INJECT SITE": "GEN", "INFLAMATION VAGINA": "REP",
    "INFLAMMATION": "GEN", "INFLAMMATION LEFT EAR": "EAR",
    "HYPERHYDRATION": "MET", "HYPERKALEM": "MET", "HYPERLIPEM": "MET",
    "HYPERPLASIA ENDOMETR": "REP", "HYPERTENSION": "VAS",
    "HYPERTHYR": "END", "HYPERTONIA": "NER", "HYPERVENTIL": "RES",
    "HYPOCALCEM": "MET", "HYPOKINESIA": "NER", "HYPOMAGNESEM": "MET",
    "HYPONATREM": "MET", "IRITIS": "EYE", "JOINT DIS": "MSK",
    "KERATITIS": "EYE", "KIDNEY CALCULUS": "REN", "LACTATION FEM": "REP",
    "LARYNGITIS": "INF", "LDH INC": "INV", "LEFT LEG NECROSIS": "GEN",
    "HEMOLYSIS": "BLD", "HERNIA": "GI",
    "HERPES ZOSTER INFECTION AT RIGHT CHEST W": "INF",
    "HICKMAN LINE INFECTION": "INF", "HIPOTHYROIDISM": "END",
    "HOT FLUSH": "VAS", "HURT BURN": "GI", "HYDROCEPHALUS": "NER",
    "HYDRONEPHROSIS": "REN", "HYPERCALCEM": "MET", "HYPERESTHESIA": "NER",
    "LEFT OTALGIA HEADACHES": "EAR",
    "LEFT VENTRICULAR DYSFUNCTION": "CRD",
    "LEG PAINS (RIGHT AND LEFT)": "MSK", "LETHARGY": "GEN",
    "LIVER CIRRHO": "HEP", "LIVER FAIL": "HEP", "LIVER FATTY": "HEP",
    "LOW HEMOGLOBIN": "BLD", "LUMP IN BREAST SCAR (RIGHT)": "REP",
    "HAERROIDS": "GI", "HAIR DIS": "SKN", "HALLUCIN": "PSY",
    "HEALING ABNORM": "INJ", "HEART ARREST": "CRD", "HEART FAIL": "CRD",
    "HEART FAIL LEFT": "CRD", "HEM CYSTITIS": "REN", "HEM GUM": "GI",
    "HEM INTRACRAN": "NER", "HEM UTER": "REP", "MALAISE": "GEN",
    "MALIGNANT NODULE-MASTECTOMY SCAR": "NEO",
    "MAZERATION OF THE LEFT UNDER ARM": "SKN",
    "MENINGEAL SYMPTOMS": "NER", "MIGRAINE": "NER", "MONILIA GI": "INF",
    "MOOD ALTERATIONS": "PSY", "MOVEMENT DIS": "NER",
    "MUSCULAR WEAKNESS": "MSK", "MYASTHENIA": "MSK",
    "MYELOPROLIF DIS": "BLD", "MYOPATHY": "MSK", "MYOSITIS": "MSK",
    "NAIL DISORDER": "SKN", "NECK RIGID": "MSK", "FIBRILLAT ATR": "CRD",
    "FLUSHING": "VAS", "FURUNCULOSIS": "INF", "GAIT ABNORM": "NER",
    "GGTP INC": "INV", "GI DIS": "GI", "GLAUCOMA": "EYE",
    "GLOSSITIS": "GI", "GROIN PAIN": "MSK", "HAEMATURIA": "REN",
    "NEOPL UTER": "NEO", "NEPHRITIS": "REN", "NEURALGIA": "NER",
    "NEUROLOGICAL EXTRAPYRAMIDAL SYNDROM": "NER", "NIGTH SWEAT": "GEN",
    "OCULOGYRIC CRISIS": "NER", "OSTEOCHONDRITIS-STERNOCOSTAL": "MSK",
    "OSTEOPOROSIS": "MSK", "ENCEPHALOPATHY": "NER", "ENDOMETR DIS": "REP",
    "ENTERITIS": "GI", "ENTEROCOL PSEUDOMEM": "GI", "EPITELIT": "SKN",
    "ERUCTAT": "GI", "ERYTHEMA MULT": "SKN", "EXTRASYSTOLES VENT": "CRD",
    "EYE DIS": "EYE", "ECCHYMOSIS": "SKN", "ECZEMA": "SKN",
    "EDEMA FACE": "GEN", "EDEMA TONGUE": "GI", "EEG ABNORM": "INV",
    "EJECTION FRACTION DECREASED": "INV",
    "ELEVATED ASAT AND ALAT": "INV", "EMB": "VAS",
    "OSTEOPOROSIS FRACT": "MSK", "OTHER_AE": "OTH",
    "PAIN (L) EAR LOBE": "EAR", "PAIN (STOMACH CRAMPS)": "GI",
    "PAIN - SHOULDER": "MSK", "DISTURBED REACTIVITY": "PSY",
    "DRY / GRITTY EYES": "EYE", "DRY SKIN": "SKN", "DYSPHONIA": "RES",
    "PAIN INJECT SITE": "GEN", "PAIN LOWER BACK": "MSK",
    "PAIN OF THE THORAX": "MSK", "PAIN PELVIC": "REP",
    "PAIN RELATED TO INFECTION": "INF", "PAINFUL PILES": "GI",
    "PALLOR": "SKN",
    "PALMAR-PLANTAR ERYTHRODYSAESTHESIA SYNDROME": "SKN",
    "PAPILLEDEMA": "EYE", "PARALYSIS EXTRAOCUL": "NER",
    "CREATININE INC": "INV", "CRUSHING CHEST PAIN": "CRD",
    "CUSHINGS SYND": "END", "DEEP VEIN THROMBOSIS": "VAS",
    "DELUSIONS": "PSY", "DERM EXFOL": "SKN", "DERMATAMYOSITIS": "MSK",
    "PARALYSIS FACIAL": "NER", "PARATHYR DIS": "END",
    "PHLEBITIS SUPERFICIAL": "VAS", "PHLEBO TROMBOSIS": "VAS",
    "PHOTOPHOBIA": "EYE", "PHOTOSENSITIVITY": "SKN",
    "PICC LINE INFECTION": "INF", "PNEUMONIA INTERSTIT": "RES",
    "PNEUMONIT": "RES", "CHOLELITH": "HEP",
    "CHRONIC PANCREATITIS": "GI", "COAGULASE NEGATIVE STAPH": "INF",
    "COLITIS": "GI", "CONFUS": "PSY", "COUGH &  COLD": "INF",
    "CREATINE PK INC": "INV", "POLLAKIURIA": "REN", "POLYURIA": "REN",
    "POSTOPERATIVE RESTRITED MOVEMENT": "SUR", "PSORIASIS": "SKN",
    "PSYCHOSIS": "PSY", "PULMONARY EDEMA": "RES",
    "PULMONARY EMBOLISM": "RES", "RASH MAC PAP": "SKN",
    "RASH PUST": "SKN", "RASH VESIC BULL": "SKN", "RESPIRAT DIS": "RES",
    "RHINOCONJUNCTIVITIS": "RES", "RIGHT BREAST 3 LUMPS": "REP",
    "SALIVA INC": "GI", "SARCOIDOSIS": "IMM",
    "SCAR NODULE RESECTION": "INJ", "SENSITIVITY (L) CHEST WALL": "NER",
    "SGOT INC": "INV", "SGPT INC": "INV", "SHOCK LIVER": "HEP",
    "SKIN ARTHRALGIA": "MSK", "BREAST ENLARGE": "REP",
    "BREAST FIBROCYST": "REP",
    "BREAST WOUND - SEROMA + CELLULITIS GRADE": "INJ",
    "BRWSING (RECTAL)": "GI", "BURSITIS": "MSK", "CARDIOVASC DIS": "CRD",
    "CATARACT": "EYE", "CATARACT NOS": "EYE", "CEREBELL SYND": "NER",
    "CEREBROVASC ACCID": "NER", "CHEILITIS": "GI",
    "CHEST PAIN PLEURETIC": "RES", "CHILLS": "GEN",
    "SKIN DISCOLOR": "SKN", "SKIN HYPERPIGMENTATION": "SKN",
    "SKIN RASH": "SKN", "SKIN REDNESS MAMMA LEFT": "SKN",
    "SLEEP DIS": "PSY", "SPUTUM INC": "RES", "STUPOR": "NER",
    "TASTE LOSS": "NER", "TENESMUS": "GI", "THINKING ABNORM": "PSY",
    "THIRST": "GEN", "THROM": "VAS", "THROMBOSIS IN VENA SYN DXT": "VAS",
    "THROMBOSIS PULMONARY EMBOLYS": "RES", "THYR DIS": "END",
    "TINNITUS": "EAR", "TISSUE GROWTH (R) LEG": "NEO",
    "TONGUE DIS": "GI", "TOOTH CARIES": "GI", "TOOTH DIS": "GI",
    "ARTERIOSCLEROSIS": "VAS", "ARTHROSIS": "MSK", "ASCITES": "GI",
    "ATAXIA": "NER", "BILIAR LITIASIS": "HEP", "BILIRUBINEM": "INV",
    "BLIND": "EYE", "BONE PAIN": "MSK", "BREAST ENGORGE": "REP",
    "TOOTH EXTRACTION (PUS)": "SUR", "TREMOR": "NER",
    "ULCER CORNEAL": "EYE", "ULCER INTEST": "GI", "ULCER MOUTH": "GI",
    "ULCER PEPTIC": "GI", "ULCER STOMACH": "GI", "ULCERA TOES": "SKN",
    "UNTRANSLATABLE": "OTH", "URIN FREQUENCY": "REN",
    "URIN RETENT": "REN", "URIN TRACT DIS": "REN",
    "URINARY TRACT INFECTION": "INF", "VULVOVAGINITIS": "INF",
    "ABDOMINAL PAIN UPPER": "GI", "99": "OTH",
    "(RETAL) BLEEDING": "GI",
}

SOC_NAME = {
    "BLD": "Blood and lymphatic system disorders", "CRD": "Cardiac disorders",
    "EAR": "Ear and labyrinth disorders", "END": "Endocrine disorders",
    "EYE": "Eye disorders", "GI": "Gastrointestinal disorders",
    "GEN": "General disorders and administration site conditions",
    "HEP": "Hepatobiliary disorders", "IMM": "Immune system disorders",
    "INF": "Infections and infestations",
    "INJ": "Injury, poisoning and procedural complications",
    "INV": "Investigations", "MET": "Metabolism and nutrition disorders",
    "MSK": "Musculoskeletal and connective tissue disorders",
    "NEO": "Neoplasms benign, malignant and unspecified",
    "NER": "Nervous system disorders", "PSY": "Psychiatric disorders",
    "REN": "Renal and urinary disorders",
    "REP": "Reproductive system and breast disorders",
    "RES": "Respiratory, thoracic and mediastinal disorders",
    "SKN": "Skin and subcutaneous tissue disorders",
    "SUR": "Surgical and medical procedures",
    "VAS": "Vascular disorders", "OTH": "Other / placeholder / untranslatable",
}


def main():
    wide = pd.read_csv(f"{OUT_DIR}/ae_master_wide.csv")
    wide["soc"] = wide["term_norm"].map(M)
    wide["soc_name"] = wide["soc"].map(SOC_NAME)
    wide["needs_priority_review"] = wide["n_trials"] >= 3

    missing = wide[wide["soc"].isna()]
    print("=== Coverage check ===")
    print(f"Total terms: {len(wide)}")
    print(f"Mapped: {wide['soc'].notna().sum()}")
    print(f"Missing: {len(missing)}")
    if len(missing) > 0:
        print("Missing terms (need to add to dict):")
        for t in missing["term_norm"].tolist():
            print(f"  '{t}'")

    print()
    print("=== SOC distribution (counts of unique terms per SOC) ===")
    soc_counts = wide["soc"].value_counts(dropna=False)
    for soc, cnt in soc_counts.items():
        print(f"  {soc}: {cnt}  ({SOC_NAME.get(soc, '?')})")

    print()
    print("=== PRIORITY REVIEW: 17 terms shared by 3+ trials ===")
    pri = wide[wide["needs_priority_review"]].sort_values("n_trials", ascending=False)
    print(pri[["term_norm", "n_trials", "soc", "soc_name"]].to_string(index=False))

    out_path = f"{OUT_DIR}/ae_to_soc.csv"
    cols = ["term_norm", "BC2", "BC3", "COLO", "PROSTATE", "n_trials",
            "soc", "soc_name", "needs_priority_review"]
    wide[cols].to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\nWritten: {out_path}")


if __name__ == "__main__":
    main()
