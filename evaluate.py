import json
import os
from collections import Counter

import numpy as np
import torch
from torchvision import transforms
from tabulate import tabulate
from tqdm import tqdm
import matplotlib.pyplot as plt

import config
from dataset import get_raw_dataset
from classifier import load_classifier
from attacks import AttackGenerator
from defenses import apply_defense, get_defense_name
from agent import load_agent


# ─── Core Metric Functions ──────────────────────────────


def compute_l2_norm(clean_images, adv_images):
    """Average L2 norm between clean and adversarial image batches.

    Args:
        clean_images: (N, 3, H, W) tensor in [0,1]
        adv_images: (N, 3, H, W) tensor in [0,1]

    Returns:
        float: mean L2 distance across all images.
    """
    diff = (clean_images - adv_images).view(clean_images.size(0), -1)
    l2_norms = torch.norm(diff, p=2, dim=1)
    return l2_norms.mean().item()


def classify_image(classifier, image_tensor, device, normalize):
    """Classify a single [0,1] image tensor. Returns (pred, conf, probs)."""
    with torch.no_grad():
        normed = normalize(image_tensor).unsqueeze(0).to(device)
        logits = classifier(normed)
        probs = torch.softmax(logits, dim=1)
        conf, pred = probs.max(dim=1)
        return pred.item(), conf.item(), probs


def run_rl_defense(agent, classifier, image_tensor, device, normalize):
    """Run RL agent defense on a single [0,1] image.

    Returns:
        defended_image: (3, H, W) tensor in [0,1]
        actions_taken: list of action ids taken
    """
    current = image_tensor.clone().to(device)
    actions_taken = []

    for step in range(config.MAX_DEFENSE_STEPS):
        # Extract features as observation
        with torch.no_grad():
            normed = normalize(current).unsqueeze(0).to(device)
            features = classifier.extract_features(normed)
            obs = features.squeeze(0).cpu().numpy().astype(np.float32)

        # Get agent action
        action, _ = agent.predict(obs, deterministic=True)
        action = int(action)
        actions_taken.append(action)

        if action == 0:  # identity = stop
            break
        current = apply_defense(current, action)

    return current, actions_taken


# ─── Evaluation Functions ───────────────────────────────


def evaluate_clean(classifier, agent, dataset, device, num_samples=None):
    """Evaluate clean accuracy with and without RL defense.

    Returns dict with clean_acc_no_defense and clean_acc_with_defense.
    """
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    n = len(dataset) if num_samples is None else min(num_samples, len(dataset))
    correct_no_def, correct_with_def = 0, 0

    for i in tqdm(range(n), desc="Clean eval"):
        image, label = dataset[i]
        image = image.to(device)

        # Without defense
        pred, _, _ = classify_image(classifier, image, device, normalize)
        if pred == label:
            correct_no_def += 1

        # With RL defense
        defended, _ = run_rl_defense(agent, classifier, image, device, normalize)
        pred_def, _, _ = classify_image(classifier, defended, device, normalize)
        if pred_def == label:
            correct_with_def += 1

    return {
        "clean_acc_no_defense": correct_no_def / n * 100,
        "clean_acc_with_defense": correct_with_def / n * 100,
        "num_samples": n,
    }


def evaluate_attacked(classifier, agent, dataset, attack_generator,
                      attack_type, device, num_samples=500):
    """Evaluate all 5 metrics for a specific attack type.

    Returns dict with: clean_accuracy, adversarial_accuracy,
    robustness_ratio, attack_success_rate, avg_l2_norm,
    action_distribution, avg_steps.
    """
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    n = min(num_samples, len(dataset))
    indices = np.random.choice(len(dataset), n, replace=False)

    correct_clean = 0
    correct_adv_no_def = 0
    correct_adv_with_def = 0
    attack_successes = 0
    l2_norms = []
    action_counter = Counter()
    total_steps = 0

    display_name = config.ATTACK_DISPLAY_NAMES.get(attack_type, attack_type)
    for i in tqdm(indices, desc=f"Eval {display_name}"):
        image, label = dataset[int(i)]
        image = image.to(device)

        # Clean classification
        pred_clean, _, _ = classify_image(classifier, image, device, normalize)
        if pred_clean == label:
            correct_clean += 1

        # Generate adversarial image
        img_batch = image.unsqueeze(0)
        lbl_batch = torch.tensor([label], device=device)
        adv_image = attack_generator.generate(
            img_batch, lbl_batch, attack_type).squeeze(0)

        # L2 norm
        diff = (image.cpu() - adv_image.cpu()).flatten()
        l2 = torch.norm(diff, p=2).item()
        l2_norms.append(l2)

        # Adversarial accuracy (no defense)
        pred_adv, _, _ = classify_image(classifier, adv_image, device, normalize)
        if pred_adv == label:
            correct_adv_no_def += 1

        # RL-defended adversarial accuracy
        defended, actions = run_rl_defense(
            agent, classifier, adv_image, device, normalize)
        pred_def, _, _ = classify_image(classifier, defended, device, normalize)
        if pred_def == label:
            correct_adv_with_def += 1
        else:
            attack_successes += 1

        for a in actions:
            action_counter[get_defense_name(a)] += 1
        total_steps += len(actions)

    clean_acc = correct_clean / n * 100
    adv_acc_no_def = correct_adv_no_def / n * 100
    adv_acc_with_def = correct_adv_with_def / n * 100
    robustness = adv_acc_with_def / clean_acc if clean_acc > 0 else 0
    asr = attack_successes / n * 100
    avg_l2 = np.mean(l2_norms)

    return {
        "attack_type": display_name,
        "clean_accuracy": round(clean_acc, 2),
        "adv_acc_no_defense": round(adv_acc_no_def, 2),
        "adversarial_accuracy": round(adv_acc_with_def, 2),
        "robustness_ratio": round(robustness, 4),
        "attack_success_rate": round(asr, 2),
        "avg_l2_norm": round(avg_l2, 4),
        "action_distribution": dict(action_counter),
        "avg_steps": round(total_steps / n, 2),
        "num_samples": n,
    }


# ─── Comparison Table Generation ────────────────────────


def generate_comparison_table(our_results, clean_result):
    """Generate side-by-side comparison table with base paper results."""
    rows = []

    # Add base paper rows (best static defenses)
    for defense_name in ["Base", "Madry-PGD", "Madry-BIM", "Madry-R+FGSM",
                         "DAMRoC-PGD", "DAMRoC-DeepFool", "DAMRoC-Ensemble"]:
        paper = config.BASE_PAPER_RESULTS[defense_name]
        for atk_name, metrics in paper["attacks"].items():
            rows.append([
                defense_name,
                atk_name,
                f"{paper['clean_accuracy']:.2f}%",
                f"{metrics['adv_acc']:.2f}%",
                f"{metrics['robustness']:.4f}",
                f"{metrics['asr']:.2f}%",
                f"{metrics['l2']:.4f}",
            ])

    # Add our RL agent rows
    clean_acc = clean_result["clean_acc_with_defense"]
    for result in our_results:
        rows.append([
            "RL Agent (Ours)",
            result["attack_type"],
            f"{clean_acc:.2f}%",
            f"{result['adversarial_accuracy']:.2f}%",
            f"{result['robustness_ratio']:.4f}",
            f"{result['attack_success_rate']:.2f}%",
            f"{result['avg_l2_norm']:.4f}",
        ])

    headers = ["Defense", "Attack", "Clean Acc", "Adv Acc",
               "Robustness", "ASR", "Avg L2"]
    return tabulate(rows, headers=headers, tablefmt="grid")


def generate_summary_table(our_results, clean_result):
    """Generate a compact summary comparing RL agent vs best static per attack."""
    headers = ["Attack", "Best Static Defense", "Static Adv Acc",
               "RL Agent Adv Acc", "Improvement"]
    rows = []

    # Find best static defense per attack
    best_static = {}
    for defense_name, paper in config.BASE_PAPER_RESULTS.items():
        for atk, metrics in paper["attacks"].items():
            if atk not in best_static or metrics["adv_acc"] > best_static[atk]["adv_acc"]:
                best_static[atk] = {
                    "defense": defense_name,
                    "adv_acc": metrics["adv_acc"],
                }

    for result in our_results:
        atk = result["attack_type"]
        static = best_static.get(atk, {"defense": "N/A", "adv_acc": 0})
        improvement = result["adversarial_accuracy"] - static["adv_acc"]
        rows.append([
            atk,
            static["defense"],
            f"{static['adv_acc']:.2f}%",
            f"{result['adversarial_accuracy']:.2f}%",
            f"{improvement:+.2f}%",
        ])

    return tabulate(rows, headers=headers, tablefmt="grid")


# ─── Plotting ───────────────────────────────────────────


def plot_comparison(our_results, clean_result):
    """Bar charts comparing RL agent vs static defenses."""
    attacks = [r["attack_type"] for r in our_results]
    rl_acc = [r["adversarial_accuracy"] for r in our_results]

    # Get best static defense accuracy per attack
    best_static_acc = []
    for atk in attacks:
        best = 0
        for paper in config.BASE_PAPER_RESULTS.values():
            if atk in paper["attacks"]:
                best = max(best, paper["attacks"][atk]["adv_acc"])
        best_static_acc.append(best)

    x = np.arange(len(attacks))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Adversarial accuracy comparison
    ax = axes[0]
    ax.bar(x - width / 2, best_static_acc, width, label="Best Static Defense",
           color="#4c72b0")
    ax.bar(x + width / 2, rl_acc, width, label="RL Agent (Ours)",
           color="#dd8452")
    ax.set_xlabel("Attack Type")
    ax.set_ylabel("Adversarial Accuracy (%)")
    ax.set_title("Adversarial Accuracy: RL Agent vs Best Static Defense")
    ax.set_xticks(x)
    ax.set_xticklabels(attacks)
    ax.legend()

    # Action distribution
    ax2 = axes[1]
    all_actions = Counter()
    for r in our_results:
        for action, count in r["action_distribution"].items():
            all_actions[action] += count
    if all_actions:
        names = list(all_actions.keys())
        counts = list(all_actions.values())
        ax2.barh(names, counts, color="#55a868")
        ax2.set_xlabel("Times Selected")
        ax2.set_title("Defense Action Distribution (All Attacks)")

    plt.tight_layout()
    plot_path = os.path.join(config.LOG_DIR, "evaluation_plots.png")
    plt.savefig(plot_path, dpi=150)
    print(f"Plots saved to {plot_path}")
    plt.close()


# ─── Main Evaluation Pipeline ───────────────────────────


def run_full_evaluation(num_samples=500):
    """Run complete evaluation and produce comparison tables."""
    device = config.DEVICE
    print(f"Evaluating on {device}")

    # Load models
    classifier = load_classifier(config.CLASSIFIER_PATH, device)
    dataset = get_raw_dataset(train=False)

    # Load RL agent (no env needed for predict-only)
    agent = load_agent(config.AGENT_PATH)
    attack_generator = AttackGenerator(classifier, device=device)

    print(f"Dataset: {len(dataset)} test images")
    print(f"Evaluating {num_samples} samples per attack\n")

    # 1. Clean accuracy
    print("=" * 60)
    print("CLEAN ACCURACY")
    print("=" * 60)
    clean_result = evaluate_clean(classifier, agent, dataset, device,
                                  num_samples=num_samples)
    print(f"  Without defense: {clean_result['clean_acc_no_defense']:.2f}%")
    print(f"  With RL defense: {clean_result['clean_acc_with_defense']:.2f}%")
    print()

    # 2. Evaluate each attack
    our_results = []
    for attack_type in config.ATTACK_TYPES:
        print("=" * 60)
        display = config.ATTACK_DISPLAY_NAMES[attack_type]
        print(f"EVALUATING AGAINST {display} ATTACK")
        print("=" * 60)

        result = evaluate_attacked(
            classifier, agent, dataset, attack_generator,
            attack_type, device, num_samples=num_samples)
        our_results.append(result)

        print(f"  Adv Acc (no defense): {result['adv_acc_no_defense']:.2f}%")
        print(f"  Adv Acc (RL defense): {result['adversarial_accuracy']:.2f}%")
        print(f"  Robustness Ratio:     {result['robustness_ratio']:.4f}")
        print(f"  Attack Success Rate:  {result['attack_success_rate']:.2f}%")
        print(f"  Average L2 Norm:      {result['avg_l2_norm']:.4f}")
        print(f"  Avg Defense Steps:    {result['avg_steps']:.2f}")
        print(f"  Actions: {result['action_distribution']}")
        print()

    # 3. Comparison tables
    print("\n" + "=" * 80)
    print("FULL COMPARISON TABLE (vs Base Paper)")
    print("=" * 80)
    full_table = generate_comparison_table(our_results, clean_result)
    print(full_table)

    print("\n" + "=" * 80)
    print("SUMMARY: RL AGENT vs BEST STATIC DEFENSE PER ATTACK")
    print("=" * 80)
    summary_table = generate_summary_table(our_results, clean_result)
    print(summary_table)

    # 4. Plots
    os.makedirs(config.LOG_DIR, exist_ok=True)
    plot_comparison(our_results, clean_result)

    # 5. Save results to JSON
    all_results = {
        "clean": clean_result,
        "attacks": {r["attack_type"]: r for r in our_results},
        "base_paper": config.BASE_PAPER_RESULTS,
    }
    results_path = os.path.join(config.LOG_DIR, "evaluation_results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved to {results_path}")


if __name__ == "__main__":
    run_full_evaluation(num_samples=500)
