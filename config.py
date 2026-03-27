import os
import torch

# ─── Paths ──────────────────────────────────────────────
CLASSIFIER_PATH = "g:/sem_8_rl/checkpoints/efficientnet_fetal.pth"
AGENT_PATH = "g:/sem_8_rl/checkpoints/ppo_defense_agent"
LOG_DIR = "g:/sem_8_rl/logs"

# ─── Dataset ────────────────────────────────────────────
# HuggingFace dataset: 3 fetal brain sub-planes, 2949 images
HF_DATASET_ID = "qingyuyang/Fetal_Planes_DB"
HF_DATASET_SPLIT = "train"
TRAIN_RATIO = 0.80  # 80/20 stratified split
IMAGE_SIZE = (224, 224)
NUM_CLASSES = 3
CLASS_NAMES = ["Trans-cerebellum", "Trans-thalamic", "Trans-ventricular"]

# Note: base paper used the full 6-class dataset (12,400 images from BCNatal).
# This project uses the 3-class brain sub-plane dataset for direct HF loading.
# Metric comparisons with the base paper are included for methodological
# reference; per-class performance is expected to differ from 6-class results.

# ─── Classifier training ────────────────────────────────
CLASSIFIER_LR = 1e-3
CLASSIFIER_EPOCHS = 20
CLASSIFIER_BATCH_SIZE = 32
CLASSIFIER_FREEZE_EPOCHS = 5
FEATURE_DIM = 1280  # EfficientNet-B0 avgpool output

# ─── Adversarial attacks (matching base paper) ──────────
ATTACK_TYPES = ["pgd", "bim", "rfgsm", "deepfool", "cw"]

# PGD / BIM / R+FGSM: eps=8/255, alpha=2/255
PGD_EPS = 8 / 255
PGD_ALPHA = 2 / 255
PGD_STEPS = 20
PGD_RANDOM_START = True

BIM_EPS = 8 / 255
BIM_ALPHA = 2 / 255
BIM_STEPS = 20

RFGSM_EPS = 8 / 255
RFGSM_ALPHA = 2 / 255
RFGSM_STEPS = 20

# DeepFool: overshoot=0.02, steps=50
DEEPFOOL_STEPS = 50
DEEPFOOL_OVERSHOOT = 0.02

# CW: kappa=0, steps=100
CW_C = 1.0
CW_KAPPA = 0
CW_STEPS = 100
CW_LR = 0.01

# ─── Defense environment ────────────────────────────────
MAX_DEFENSE_STEPS = 5
NUM_DEFENSE_ACTIONS = 8
STEP_PENALTY = -0.1
CORRECT_REWARD = 1.0
CONFIDENCE_BONUS_SCALE = 0.5

# ─── RL agent (PPO) ────────────────────────────────────
PPO_LR = 3e-4
PPO_N_STEPS = 2048
PPO_BATCH_SIZE = 64
PPO_N_EPOCHS = 10
PPO_GAMMA = 0.99
PPO_GAE_LAMBDA = 0.95
PPO_CLIP_RANGE = 0.2
PPO_TOTAL_TIMESTEPS = 500_000

# ─── Curriculum learning ────────────────────────────────
# (timestep_start, eps_scale, attack_pool)
CURRICULUM_PHASES = [
    (0,       0.25, ["pgd"]),                          # eps=2/255
    (100_000, 0.50, ["pgd", "bim"]),                   # eps=4/255
    (200_000, 0.75, ["pgd", "bim", "deepfool", "cw"]), # eps=6/255
    (300_000, 1.00, ATTACK_TYPES),                     # eps=8/255 (base paper)
    (400_000, 1.50, ATTACK_TYPES),                     # eps=12/255 (harder)
]

# ─── Device ─────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ─── Base paper results for comparison ──────────────────
BASE_PAPER_RESULTS = {
    "Base": {
        "clean_accuracy": 89.72,
        "attacks": {
            "PGD":      {"adv_acc": 0.00,  "robustness": 0.0000, "asr": 99.97, "l2": 8.6120},
            "BIM":      {"adv_acc": 0.00,  "robustness": 0.0000, "asr": 100.0, "l2": 9.2323},
            "R+FGSM":   {"adv_acc": 1.16,  "robustness": 0.0147, "asr": 99.13, "l2": 9.1222},
            "DeepFool": {"adv_acc": 11.49, "robustness": 0.1280, "asr": 78.24, "l2": 0.6038},
            "CW":       {"adv_acc": 0.13,  "robustness": 0.0014, "asr": 89.59, "l2": 0.5868},
        },
    },
    "Madry-PGD": {
        "clean_accuracy": 88.35,
        "attacks": {
            "PGD":      {"adv_acc": 73.96, "robustness": 0.8236, "asr": 16.32, "l2": 10.9907},
            "BIM":      {"adv_acc": 73.63, "robustness": 0.8204, "asr": 16.66, "l2": 11.0361},
            "R+FGSM":   {"adv_acc": 73.88, "robustness": 0.8226, "asr": 16.38, "l2": 10.9265},
            "DeepFool": {"adv_acc": 11.57, "robustness": 0.1309, "asr": 76.78, "l2": 10.6874},
            "CW":       {"adv_acc": 82.70, "robustness": 0.9360, "asr": 5.65,  "l2": 0.0530},
        },
    },
    "Madry-BIM": {
        "clean_accuracy": 85.58,
        "attacks": {
            "PGD":      {"adv_acc": 72.50, "robustness": 0.8365, "asr": 15.28, "l2": 11.0371},
            "BIM":      {"adv_acc": 72.34, "robustness": 0.8328, "asr": 15.47, "l2": 11.0272},
            "R+FGSM":   {"adv_acc": 72.45, "robustness": 0.8360, "asr": 15.34, "l2": 10.9179},
            "DeepFool": {"adv_acc": 7.88,  "robustness": 0.0921, "asr": 77.69, "l2": 9.0562},
            "CW":       {"adv_acc": 79.47, "robustness": 0.9286, "asr": 6.11,  "l2": 0.0501},
        },
    },
    "Madry-R+FGSM": {
        "clean_accuracy": 86.01,
        "attacks": {
            "PGD":      {"adv_acc": 72.77, "robustness": 0.8568, "asr": 15.39, "l2": 11.0267},
            "BIM":      {"adv_acc": 72.50, "robustness": 0.8525, "asr": 15.70, "l2": 11.0405},
            "R+FGSM":   {"adv_acc": 72.56, "robustness": 0.8530, "asr": 15.64, "l2": 10.9486},
            "DeepFool": {"adv_acc": 12.11, "robustness": 0.1408, "asr": 73.90, "l2": 9.7881},
            "CW":       {"adv_acc": 78.88, "robustness": 0.9171, "asr": 7.13,  "l2": 0.0717},
        },
    },
    "DAMRoC-PGD": {
        "clean_accuracy": 86.44,
        "attacks": {
            "PGD":      {"adv_acc": 69.30, "robustness": 0.7879, "asr": 19.82, "l2": 10.9811},
            "BIM":      {"adv_acc": 69.14, "robustness": 0.7863, "asr": 20.01, "l2": 11.0647},
            "R+FGSM":   {"adv_acc": 69.22, "robustness": 0.7872, "asr": 19.92, "l2": 10.9181},
            "DeepFool": {"adv_acc": 11.57, "robustness": 0.1338, "asr": 74.87, "l2": 9.7787},
            "CW":       {"adv_acc": 82.35, "robustness": 0.9527, "asr": 4.09,  "l2": 0.0279},
        },
    },
    "DAMRoC-DeepFool": {
        "clean_accuracy": 80.23,
        "attacks": {
            "PGD":      {"adv_acc": 66.05, "robustness": 0.8071, "asr": 17.55, "l2": 10.9887},
            "BIM":      {"adv_acc": 66.26, "robustness": 0.8096, "asr": 17.25, "l2": 11.0531},
            "R+FGSM":   {"adv_acc": 65.78, "robustness": 0.8047, "asr": 17.76, "l2": 11.0065},
            "DeepFool": {"adv_acc": 6.35,  "robustness": 0.0791, "asr": 73.88, "l2": 23.4736},
            "CW":       {"adv_acc": 78.64, "robustness": 0.9802, "asr": 1.59,  "l2": 0.0095},
        },
    },
    "DAMRoC-Ensemble": {
        "clean_accuracy": 89.27,
        "attacks": {
            "PGD":      {"adv_acc": 0.75,  "robustness": 0.0065, "asr": 99.16, "l2": 8.7432},
            "BIM":      {"adv_acc": 0.08,  "robustness": 0.0006, "asr": 99.91, "l2": 9.3511},
            "R+FGSM":   {"adv_acc": 21.17, "robustness": 0.2140, "asr": 76.28, "l2": 9.1908},
            "DeepFool": {"adv_acc": 28.97, "robustness": 0.3245, "asr": 60.29, "l2": 1.9959},
            "CW":       {"adv_acc": 89.21, "robustness": 0.9993, "asr": 0.05,  "l2": 0.0002},
        },
    },
}

# Display names for attacks in evaluation tables
ATTACK_DISPLAY_NAMES = {
    "pgd": "PGD",
    "bim": "BIM",
    "rfgsm": "R+FGSM",
    "deepfool": "DeepFool",
    "cw": "CW",
}
