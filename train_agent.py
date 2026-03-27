import os
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CallbackList, EvalCallback

import config
from dataset import get_raw_dataset
from classifier import load_classifier
from attacks import AttackGenerator
from env import AdversarialDefenseEnv
from agent import create_agent, CurriculumCallback


def make_env(classifier, dataset, attack_generator, attack_config):
    """Factory function for creating monitored environments."""
    def _init():
        env = AdversarialDefenseEnv(
            classifier=classifier,
            dataset=dataset,
            attack_generator=attack_generator,
            attack_config=attack_config,
        )
        return Monitor(env)
    return _init


def train_agent():
    device = config.DEVICE
    print(f"Training RL agent on {device}")

    # 1. Load trained classifier (frozen)
    classifier = load_classifier(config.CLASSIFIER_PATH, device)
    print("Classifier loaded.")

    # 2. Create un-normalized dataset (test split for RL training)
    dataset = get_raw_dataset(train=False)
    print(f"Dataset: {len(dataset)} images")

    # 3. Create attack generator
    attack_generator = AttackGenerator(classifier, device=device)

    # 4. Initial attack config (phase 0 of curriculum)
    initial_config = {
        "attack_type": "pgd",
        "eps": config.PGD_EPS * config.CURRICULUM_PHASES[0][1],
    }

    # 5. Create vectorized environments
    train_env = DummyVecEnv([
        make_env(classifier, dataset, attack_generator, initial_config)
    ])

    eval_env = DummyVecEnv([
        make_env(classifier, dataset, attack_generator, {
            "attack_type": "random",
            "eps": config.PGD_EPS,
        })
    ])

    # 6. Create callbacks
    os.makedirs(config.LOG_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(config.AGENT_PATH), exist_ok=True)

    curriculum_cb = CurriculumCallback(verbose=1)
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=os.path.dirname(config.AGENT_PATH),
        log_path=config.LOG_DIR,
        eval_freq=10_000,
        n_eval_episodes=100,
        deterministic=True,
    )
    callbacks = CallbackList([curriculum_cb, eval_cb])

    # 7. Create and train agent
    agent = create_agent(train_env)
    print("Starting training...")
    agent.learn(
        total_timesteps=config.PPO_TOTAL_TIMESTEPS,
        callback=callbacks,
        progress_bar=True,
    )

    # 8. Save final model
    agent.save(config.AGENT_PATH)
    print(f"Agent saved to {config.AGENT_PATH}")


if __name__ == "__main__":
    train_agent()
