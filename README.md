# MetaChest Few-Shot Chest X-Ray Classification

Modular research codebase for Generalized Few-Shot Classification (GFSC) on CheXpert.
Reproduces the MetaChest paper baseline and implements 5 novel contributions.

---

## Project Structure

```
few_shot_chest/
├── main.py                          ← SINGLE ENTRY POINT
├── requirements.txt
│
├── configs/
│   └── experiment_registry.py       ← All experiment definitions (E0–E6)
│
├── data/
│   └── chexpert_dataset.py          ← Dataset + meta-split + co-occurrence matrix
│
├── models/
│   ├── backbone.py                  ← ConvNeXt-Tiny, RAFF dual-branch
│   └── heads.py                     ← BatchBased, ProtoNet-ML, AWP, LCG
│
├── losses/
│   └── losses.py                    ← MultiLabelBCE, SupervisedContrastive, CET
│
├── samplers/
│   └── curriculum_sampler.py        ← UniformSampler, CurriculumSampler (DEC)
│
├── trainers/
│   └── trainer.py                   ← Training loop, episode eval, checkpointing
│
├── runners/
│   └── experiment_runner.py         ← Builds & runs one experiment from config
│
├── utils/
│   ├── logger.py                    ← Console + file logging
│   ├── metrics.py                   ← AUC-ROC, Harmonic Mean computation
│   └── results_table.py             ← CSV persistence + summary printing
│
├── results/                         ← Auto-created; checkpoints + results.csv
└── paper/
    └── draft.md                     ← Research paper draft
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download CheXpert
Request access at: https://stanfordmlgroup.github.io/competitions/chexpert/
Set your data directory (should contain `train.csv`).

### 3. Run experiments

```bash
# Run ONLY the baseline (E0 — paper reproduction)
python main.py --mode baseline --data-root /path/to/chexpert

# Run ALL contribution experiments (E1–E6)
python main.py --mode contributions --data-root /path/to/chexpert

# Run EVERYTHING (E0 through E6)
python main.py --mode all --data-root /path/to/chexpert

# Run a single experiment
python main.py --mode single --exp E3 --data-root /path/to/chexpert

# List all available experiments
python main.py --list

# Dry run (validate pipeline, no full training)
python main.py --mode baseline --dry-run --data-root /path/to/chexpert
```

---

## Experiments

| ID | Method | Contribution | Key Change |
|----|--------|-------------|------------|
| E0 | BatchBased + ConvNeXt-Tiny 384 | **Baseline** | Paper reproduction |
| E1 | ProtoNet-ML + AWP | Attention-Weighted Prototypes | Weighted support aggregation |
| E2 | BatchBased + LCG | Label Co-occurrence Graph | GCN classification head |
| E3 | BatchBased + CET | Contrastive Episode Training | SupCon + BCE loss |
| E4 | BatchBased + RAFF | Dual-Resolution Fusion | 224 + 384 branch fusion |
| E5 | BatchBased + DEC | Dynamic Episode Curriculum | Ramp n_unseen 1→5 |
| E6 | BatchBased + LCG + CET | **Best Combo** | Graph + contrastive |

---

## Output

Results are saved to:
- `results/results.csv` — all metrics per experiment
- `results/{EXP_ID}/{EXP_ID}_best.pt` — model checkpoints
- `results/run.log` — full training log

Final table is printed to console after all experiments complete.

---

## Extending the Codebase

To add a new contribution:
1. Add module to `models/`, `losses/`, or `samplers/`
2. Add config flags to `configs/experiment_registry.py`
3. Wire flags in `runners/experiment_runner.py`
4. Run with `--mode single --exp YOUR_ID`

No changes to `main.py` needed.
