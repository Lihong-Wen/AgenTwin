# AgenTwin — Code and Reproduction Guide

![AgenTwin overview](assets/agentwin_overview.png)

Code for the AAAI-27 paper *"Protocol-Guided Generation of Auditable
Clinical-Trial Digital Twins"* by Lihong Wen, Mianxiong Dong, and Kaoru Ota.

AgenTwin is a protocol-conditioned clinical-trial digital-twin generator: a causal
Transformer simulator (with an ordinal AE-grade head) wrapped in a deterministic
**Plan–Simulate–Check–Revise** rule loop, trained on a unified corpus of four
phase-III oncology trials.

---

## 1. What is and is not in this repository

**Included:** all model code (`model/`), the training and evaluation entry points,
the corpus-construction pipeline (`data_unification/`), the vocabulary-mapping
tables (`data_unification/outputs/*.csv`, `treatment_vocab.json`), and the
structured protocol specifications / rule books (`protocol_spec/*.json`,
`data_unification/protocol_summaries/`).

**Not included (by design):**
- **Patient-level trial data.** The four source trials are obtained from
  [Project Data Sphere](https://www.projectdatasphere.org/) (PDS) under a data-use
  agreement that prohibits redistribution of patient-level records. The unified
  `data/*_unified.jsonl` files and the `data/splits/` partitions are therefore not
  shipped; Section 2 explains how to regenerate them from your own PDS download.
- **Full protocol documents.** The sponsors' protocol PDFs come with the PDS
  download and are confidential, so their text is not included.
  `data_unification/05_extract_protocol_text.py` extracts it from your own download.
  Our structured summaries (`data_unification/protocol_summaries/`) and rule books
  (`protocol_spec/`) are included.
- Trained model weights (available from the authors on request).

---

## 2. Obtaining and building the corpus

1. Request access to the four trials on Project Data Sphere and download them:
   BIG 2-98 (NCT00174655), BCIRG 005 (NCT00312208), VELOUR (NCT00561470), and
   TROPIC (NCT00417079).
2. Point the source-path placeholders (`data/pds_raw/...`) at the top of the
   `data_unification/06_..09_convert_*.py` and `14_..15_patch_*.py` scripts to your
   local PDS download.
3. Build the unified corpus and splits:
   ```bash
   cd data_unification
   python 01_collect_ae_master.py      # AE term frequency master
   python 02_map_ae_to_soc.py          # AE -> MedDRA SOC (already provided in outputs/)
   python 03_collect_conmed_master.py
   python 04_map_conmed_to_atc.py      # Conmed -> ATC L1 (already provided in outputs/)
   python 06_convert_bc2.py 07_convert_bc3.py 08_convert_colo.py 09_convert_prostate.py
   python 11_build_treatment_vocab.py
   python 14_patch_outcomes_colo_prostate.py
   python 15_patch_bc2_labs.py
   python 12_make_splits.py            # writes data/splits/{trial}_seed{1..10,42}.json
   ```
   This produces `data/{BC1,BC2,COLO,PROSTATE}_unified.jsonl` and the splits used
   throughout. The `seed=42` split mirrors the published TWIN reproduction
   (801/106/87 on BIG 2-98) for direct comparability.

The vocabulary-mapping tables and protocol specifications needed at *training*
time are already provided, so the model imports without the raw PDS data.

---

## 3. Environment

```bash
python -m venv .venv && source .venv/bin/activate   # or conda
pip install -r requirements.txt
```
Developed with Python 3.10, PyTorch 2.6.0 / CUDA 12.4 on a single NVIDIA RTX 4090
(24 GB). The agent loop runs on CPU. The driver scripts spawn a sub-interpreter via
the `PYTHON` constant at the top of each `run_*.py`; set it to your interpreter if
`python` is not on PATH.

---

## 4. Reproducing the experiments

Each result in the paper maps to an entry point below. Training writes checkpoints
and a `config.json` to `runs/{run_name}/`; evaluators read a checkpoint via `--ckpt`.

| Paper section | What it produces | Command |
|---|---|---|
| Within-Trial Fidelity | val loss vs TWIN/EHRPD/HALO + capacity-matched controls | `python run_e1_multiseed.py` |
| baseline sanity check | single-trial reproduction check | `python run_repro_sanity_bc1only.py` |
| Cross-Trial Transfer (leave one trial out) | per-modality transfer (10 seeds) | `python run_multiseed_loto.py` |
| Cross-Cancer Transfer (zero-shot) | breast→VELOUR/TROPIC (10 seeds) | `python run_e4_multiseed.py` |
| encoder ablation | structured vs Bio\_ClinicalBERT | `python run_clinical_bert_clean_rerun.py` |
| single- vs multi-trial | within-trial sanity | `python run_singletrial_vs_multitrial.py` |
| Counterfactual Fidelity | DP correlation (sampled and probability) | `python eval_e2_counterfactual.py --ckpt runs/<ckpt>/best.pt --n_patients 200` ; `python eval_e2_metrics.py --ckpt ...` |
| Agentic Loop | resolution / off-treatment / Sankey stats | `python eval_e5_agentic.py --ckpt runs/<ckpt>/best.pt` (add `--no_revise` for the ablation) |
| rule-coverage audit | per-rule resolution | `python eval_rule_coverage.py --ckpt ...` |
| Privacy | PD/AD/MIA/DCR/NNDR | `python eval_privacy.py --ckpt ...` ; `python eval_privacy_extended.py --ckpt ...` |
| rare-arm policy | suppression-policy validation | `python eval_rare_arm_suppression.py --ckpt ...` |
| Clinical Trajectory Fidelity | dose-intensity, cycles, severe-AE | `python eval_clinical_utility.py --ckpt ...` ; `python eval_severe_ae.py --ckpt ...` |

A representative training command for the production checkpoint:
```bash
python train_base.py --model transformer_cpm --use_protocol \
  --protocol_encoder_type structured --epochs 50 --seed 1 \
  --run_name agentwin_main --device cuda
```
Every script exposes its options via `--help` (argparse); the `run_*.py` files are
multi-seed drivers that loop the underlying single-run command.

---

## 5. Repository layout

```
model/                 # generator, agent loop, protocol encoder, re-implemented baselines
data_unification/      # corpus-construction pipeline + provided vocab-mapping tables + protocol summaries
protocol_spec/         # structured protocol rule books (one JSON per trial)
train_base.py          # training entry point
run_*.py               # multi-seed experiment drivers (fidelity, transfer, ablations)
eval_*.py              # per-experiment evaluators (counterfactual, agentic loop, privacy, utility, audits)
smoke_*.py             # quick sanity checks for the agent loop and counterfactual swap
```

## Citation
```bibtex
@inproceedings{wen2027agentwin,
  title     = {Protocol-Guided Generation of Auditable Clinical-Trial Digital Twins},
  author    = {Wen, Lihong and Dong, Mianxiong and Ota, Kaoru},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License
Code released under the MIT License (see `LICENSE`). Source trial data remain
governed by the Project Data Sphere data-use agreement and are not redistributed here.
