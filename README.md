# RL-Based Adversarial Defense for Fetal Ultrasound Classification

A Reinforcement Learning (PPO) agent that learns to defend an EfficientNet-B0 classifier against adversarial attacks on fetal brain ultrasound images. The agent selects image preprocessing/denoising actions at inference time to restore classifier accuracy on perturbed inputs.

---

## Project Structure

```
sem_8_rl/
├── config.py              # All hyperparameters and paths
├── dataset.py             # HuggingFace dataset loader (auto-downloaded)
├── classifier.py          # EfficientNet-B0 classifier + feature extractor
├── attacks.py             # Attack generators (PGD, BIM, R+FGSM, DeepFool, CW)
├── defenses.py            # Defense action implementations
├── env.py                 # Gymnasium RL environment
├── agent.py               # PPO agent creation + curriculum callback
├── train_classifier.py    # Step 1: Train the classifier
├── train_agent.py         # Step 2: Train the RL defense agent
├── evaluate.py            # Step 3: Full evaluation (500 samples/attack)
├── quick_eval.py          # Step 3 (fast): Quick evaluation (100 samples/attack)
├── checkpoints/           # Saved model weights (created automatically)
└── logs/                  # Training logs and evaluation outputs (created automatically)
```

---

## Setup

### 1. Create and activate a virtual environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate
```

### 2. Install PyTorch

Install from [pytorch.org](https://pytorch.org/get-started/locally/) matching your CUDA version. Example for CUDA 12.1:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

For CPU only:

```bash
pip install torch torchvision
```

### 3. Install remaining dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Pipeline

> **Prerequisites:** Complete all setup steps above before proceeding.

### Step 1 — Train the Classifier

Trains an EfficientNet-B0 on the `qingyuyang/Fetal_Planes_DB` HuggingFace dataset (3 fetal brain sub-planes, ~2949 images). The dataset is downloaded and cached automatically on first run.

```bash
python train_classifier.py
```

**What it does:**
- Epochs 1–5: Trains only the classifier head (backbone frozen)
- Epochs 6–20: Fine-tunes the full network with a lower LR for the backbone
- Saves the best validation checkpoint to `checkpoints/efficientnet_fetal.pth`

**Expected output:**
```
Training on cuda
Train: 2359 | Test: 590
Epoch  1/20 | Train Loss: 0.8123 Acc: 0.7012 | Val Loss: 0.5421 Acc: 0.8220 | LR: 0.001000
...
Best validation accuracy: 0.8915
```

**Estimated time:** ~10–20 min (GPU) / ~1–2 hr (CPU)

---

### Step 2 — Train the RL Defense Agent

Trains a PPO agent to select defense actions against adversarial perturbations. Uses curriculum learning — attack difficulty increases over 500k timesteps.

> ⚠️ Requires `checkpoints/efficientnet_fetal.pth` from Step 1.

```bash
python train_agent.py
```

**Curriculum schedule:**

| Timesteps | ε (eps)  | Attacks                          |
|-----------|----------|----------------------------------|
| 0         | 2/255    | PGD                              |
| 100k      | 4/255    | PGD, BIM                        |
| 200k      | 6/255    | PGD, BIM, DeepFool, CW          |
| 300k      | 8/255    | All 5 attacks                   |
| 400k      | 12/255   | All 5 attacks (harder)          |

**What it saves:**
- `checkpoints/ppo_defense_agent.zip` — final agent
- `checkpoints/best_model.zip` — best checkpoint by eval reward
- `logs/` — TensorBoard-compatible training logs

**Estimated time:** ~1–2 hr (GPU) / not recommended on CPU

---

### Step 3 — Evaluate

> ⚠️ Requires both checkpoints from Steps 1 and 2.

#### Full evaluation (paper-quality, ~500 samples per attack):

```bash
python evaluate.py
```

**Outputs:**
- Console: Full comparison table vs. base paper results (Madry, DAMRoC baselines)
- `logs/evaluation_results.json` — all metrics as JSON
- `logs/evaluation_plots.png` — bar charts of adversarial accuracy and action distribution

#### Quick evaluation (~10× faster, 100 samples per attack with reduced attack steps):

```bash
python quick_eval.py
```

**Outputs:**
- Console: Summary table vs. best static defense per attack type
- `logs/quick_eval_results.json`

---

## Key Configuration (`config.py`)

| Parameter                | Default        | Description                          |
|--------------------------|----------------|--------------------------------------|
| `CLASSIFIER_EPOCHS`      | 20             | Total classifier training epochs     |
| `CLASSIFIER_FREEZE_EPOCHS` | 5            | Epochs to train head only            |
| `CLASSIFIER_LR`          | 1e-3           | Initial learning rate                |
| `PPO_TOTAL_TIMESTEPS`    | 500,000        | RL agent training steps              |
| `PGD_EPS`                | 8/255          | Max perturbation budget              |
| `MAX_DEFENSE_STEPS`      | 5              | Max actions the agent can take       |
| `NUM_DEFENSE_ACTIONS`    | 8              | Size of the discrete action space    |
| `DEVICE`                 | auto (cuda/cpu)| Detected automatically               |

---

## Monitoring Training

View RL training curves with TensorBoard:

```bash
tensorboard --logdir logs/
```

Then open [http://localhost:6006](http://localhost:6006) in your browser.

---

## Dataset

- **Source:** [`qingyuyang/Fetal_Planes_DB`](https://huggingface.co/datasets/qingyuyang/Fetal_Planes_DB) (HuggingFace)
- **Classes:** Trans-cerebellum, Trans-thalamic, Trans-ventricular
- **Split:** 80% train / 20% test (stratified, fixed seed 42)
- **Size:** ~2,949 images total

### Utilise GPU for for training as it would take hours on a laptop