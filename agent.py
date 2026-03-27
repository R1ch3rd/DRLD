from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

import config
from feature_extractor import EfficientNetFeatureExtractor


def create_agent(env, features_dim=256, log_dir=config.LOG_DIR):
    """Create a PPO agent for the adversarial defense task."""
    policy_kwargs = dict(
        features_extractor_class=EfficientNetFeatureExtractor,
        features_extractor_kwargs=dict(features_dim=features_dim),
        net_arch=dict(pi=[256, 128], vf=[256, 128]),
    )

    return PPO(
        "MlpPolicy",
        env,
        learning_rate=config.PPO_LR,
        n_steps=config.PPO_N_STEPS,
        batch_size=config.PPO_BATCH_SIZE,
        n_epochs=config.PPO_N_EPOCHS,
        gamma=config.PPO_GAMMA,
        gae_lambda=config.PPO_GAE_LAMBDA,
        clip_range=config.PPO_CLIP_RANGE,
        verbose=1,
        device="cpu",  # MLP policy is faster on CPU; GPU used only in env for EfficientNet
        tensorboard_log=log_dir,
        policy_kwargs=policy_kwargs,
    )


def load_agent(path=config.AGENT_PATH, env=None):
    """Load a trained PPO agent from disk."""
    return PPO.load(path, env=env)


class CurriculumCallback(BaseCallback):
    """Increases attack strength at predefined timestep thresholds.

    Uses config.CURRICULUM_PHASES to progressively ramp up attack
    difficulty during training. Also cycles through attack types
    so the agent learns to defend against all attacks.
    """

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.current_phase = 0

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        # Determine which phase we should be in
        new_phase = 0
        for i, (threshold, *_) in enumerate(config.CURRICULUM_PHASES):
            if self.num_timesteps >= threshold:
                new_phase = i

        if new_phase != self.current_phase:
            self.current_phase = new_phase
            _, eps_scale, attack_pool = config.CURRICULUM_PHASES[new_phase]

            base_eps = config.PGD_EPS  # 8/255
            scaled_eps = base_eps * eps_scale

            # Use "random" if multiple attack types, otherwise single type
            if len(attack_pool) > 1:
                attack_type = "random"
            else:
                attack_type = attack_pool[0]

            new_config = {
                "attack_type": attack_type,
                "eps": scaled_eps,
            }

            # Update the environment's attack config
            env = self.training_env.envs[0].unwrapped
            env.update_attack_config(new_config)

            if self.verbose > 0:
                print(f"[Curriculum] Phase {new_phase}: "
                      f"attacks={attack_pool}, eps={scaled_eps:.4f}")
