"""Quick evaluation — ~10x faster than evaluate.py.

Trade-offs vs full eval:
  - 100 samples per attack instead of 500
  - Reduced attack steps: PGD/BIM/RFGSM 7, DeepFool 15, CW 20
  - Results are approximate; run evaluate.py for final numbers.
"""

import json
import os
from collections import Counter

import numpy as np
import torch
from torchvision import transforms
from tabulate import tabulate
from tqdm import tqdm

import config
from dataset import get_raw_dataset
from classifier import load_classifier
from attacks import AttackGenerator
from defenses import apply_defense, get_defense_name
from agent import load_agent

# ─── Reduced attack steps for speed ─────────────────────
QUICK_STEPS = {
    "pgd":      {"steps": 7},
    "bim":      {"steps": 7},
    "rfgsm":    {"steps": 7},
    "deepfool": {"steps": 15},
    "cw":       {"steps": 20},
}

NORMALIZE = transforms.Normalize(
    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


def classify_image(classifier, image_tensor, device):
    with torch.no_grad():
        normed = NORMALIZE(image_tensor).unsqueeze(0).to(device)
        logits = classifier(normed)
        probs = torch.softmax(logits, dim=1)
        conf, pred = probs.max(dim=1)
        return pred.item(), conf.item()


def run_rl_defense(agent, classifier, image_tensor, device):
    current = image_tensor.clone().to(device)
    for _ in range(config.MAX_DEFENSE_STEPS):
        with torch.no_grad():
            normed = NORMALIZE(current).unsqueeze(0).to(device)
            features = classifier.extract_features(normed)
            obs = features.squeeze(0).cpu().numpy().astype(np.float32)
        action, _ = agent.predict(obs, deterministic=True)
        action = int(action)
        if action == 0:
            break
        current = apply_defense(current, action)
    return current


def evaluate_clean(classifier, agent, dataset, device, n):
    correct_no_def = correct_with_def = 0
    for i in tqdm(range(n), desc="Clean eval"):
        image, label = dataset[i]
        image = image.to(device)
        pred, _ = classify_image(classifier, image, device)
        if pred == label:
            correct_no_def += 1
        defended = run_rl_defense(agent, classifier, image, device)
        pred_def, _ = classify_image(classifier, defended, device)
        if pred_def == label:
            correct_with_def += 1
    return {
        "clean_acc_no_defense": correct_no_def / n * 100,
        "clean_acc_with_defense": correct_with_def / n * 100,
    }


def evaluate_attack(classifier, agent, dataset, attack_generator,
                    attack_type, device, n):
    indices = np.random.choice(len(dataset), n, replace=False)
    correct_clean = correct_adv_no_def = correct_adv_with_def = 0
    attack_successes = 0
    l2_norms = []
    action_counter = Counter()

    display = config.ATTACK_DISPLAY_NAMES[attack_type]
    kwargs = QUICK_STEPS[attack_type]

    for i in tqdm(indices, desc=f"Eval {display}"):
        image, label = dataset[int(i)]
        image = image.to(device)

        pred_clean, _ = classify_image(classifier, image, device)
        if pred_clean == label:
            correct_clean += 1

        img_batch = image.unsqueeze(0)
        lbl_batch = torch.tensor([label], device=device)
        adv = attack_generator.generate(img_batch, lbl_batch, attack_type,
                                        **kwargs).squeeze(0)

        l2 = torch.norm((image.cpu() - adv.cpu()).flatten(), p=2).item()
        l2_norms.append(l2)

        pred_adv, _ = classify_image(classifier, adv, device)
        if pred_adv == label:
            correct_adv_no_def += 1

        defended = run_rl_defense(agent, classifier, adv, device)
        pred_def, _ = classify_image(classifier, defended, device)
        if pred_def == label:
            correct_adv_with_def += 1
        else:
            attack_successes += 1

        # track actions for distribution (rerun defense to collect actions)
        curr = adv.clone().to(device)
        for _ in range(config.MAX_DEFENSE_STEPS):
            with torch.no_grad():
                normed = NORMALIZE(curr).unsqueeze(0).to(device)
                features = classifier.extract_features(normed)
                obs = features.squeeze(0).cpu().numpy().astype(np.float32)
            action, _ = agent.predict(obs, deterministic=True)
            action = int(action)
            action_counter[get_defense_name(action)] += 1
            if action == 0:
                break
            curr = apply_defense(curr, action)

    clean_acc = correct_clean / n * 100
    adv_acc_with_def = correct_adv_with_def / n * 100
    return {
        "attack_type": display,
        "clean_accuracy": round(clean_acc, 2),
        "adv_acc_no_defense": round(correct_adv_no_def / n * 100, 2),
        "adversarial_accuracy": round(adv_acc_with_def, 2),
        "robustness_ratio": round(adv_acc_with_def / clean_acc if clean_acc > 0 else 0, 4),
        "attack_success_rate": round(attack_successes / n * 100, 2),
        "avg_l2_norm": round(np.mean(l2_norms), 4),
        "action_distribution": dict(action_counter),
    }


def print_summary(our_results, clean_result):
    best_static = {}
    for defense_name, paper in config.BASE_PAPER_RESULTS.items():
        for atk, metrics in paper["attacks"].items():
            if atk not in best_static or metrics["adv_acc"] > best_static[atk]["adv_acc"]:
                best_static[atk] = {"defense": defense_name, "adv_acc": metrics["adv_acc"]}

    rows = []
    for r in our_results:
        atk = r["attack_type"]
        static = best_static.get(atk, {"defense": "N/A", "adv_acc": 0})
        improvement = r["adversarial_accuracy"] - static["adv_acc"]
        rows.append([
            atk,
            r["adv_acc_no_defense"],
            r["adversarial_accuracy"],
            r["robustness_ratio"],
            r["attack_success_rate"],
            r["avg_l2_norm"],
            f"{static['adv_acc']:.2f}%",
            f"{improvement:+.2f}%",
        ])

    headers = ["Attack", "Adv Acc\n(no def%)", "Adv Acc\n(RL%)",
               "Robustness", "ASR%", "Avg L2",
               "Best Static\nAdv Acc%", "Improvement"]
    print(tabulate(rows, headers=headers, tablefmt="grid"))


def run_quick_evaluation(num_samples=100):
    device = config.DEVICE
    print(f"[Quick Eval] Device: {device} | Samples/attack: {num_samples}")
    print(f"[Quick Eval] Attack steps: {QUICK_STEPS}\n")

    classifier = load_classifier(config.CLASSIFIER_PATH, device)
    dataset = get_raw_dataset(train=False)
    agent = load_agent(config.AGENT_PATH)
    attack_generator = AttackGenerator(classifier, device=device)

    print(f"Test set size: {len(dataset)} images\n")

    # Clean accuracy
    print("=" * 55)
    print("CLEAN ACCURACY")
    print("=" * 55)
    clean_result = evaluate_clean(classifier, agent, dataset, device,
                                  n=min(num_samples, len(dataset)))
    print(f"  Without defense: {clean_result['clean_acc_no_defense']:.2f}%")
    print(f"  With RL defense: {clean_result['clean_acc_with_defense']:.2f}%\n")

    # Per-attack evaluation
    our_results = []
    for attack_type in config.ATTACK_TYPES:
        result = evaluate_attack(classifier, agent, dataset, attack_generator,
                                 attack_type, device, n=num_samples)
        our_results.append(result)
        print(f"  [{result['attack_type']}] Adv Acc: {result['adversarial_accuracy']:.2f}% | "
              f"ASR: {result['attack_success_rate']:.2f}% | "
              f"Robustness: {result['robustness_ratio']:.4f}")

    # Summary table
    print("\n" + "=" * 55)
    print("SUMMARY vs BEST STATIC DEFENSE")
    print("=" * 55)
    print_summary(our_results, clean_result)

    # Save results
    os.makedirs(config.LOG_DIR, exist_ok=True)
    results_path = os.path.join(config.LOG_DIR, "quick_eval_results.json")
    with open(results_path, "w") as f:
        json.dump({"clean": clean_result, "attacks": {r["attack_type"]: r for r in our_results}},
                  f, indent=2, default=str)
    print(f"\nResults saved to {results_path}")
    print("\n[Note] Run evaluate.py for final paper-quality results.")


if __name__ == "__main__":
    run_quick_evaluation(num_samples=100)
