import numpy as np
import torch
import torchvision.transforms as T
import gymnasium
from gymnasium import spaces

import config
from defenses import apply_defense, get_defense_name


class AdversarialDefenseEnv(gymnasium.Env):
    """Gymnasium environment for RL adversarial defense.

    The agent observes EfficientNet features of a (possibly defended)
    adversarial image and selects defense operations to recover
    correct classification.

    Observation: Box(1280,) — EfficientNet-B0 avgpool features
    Action: Discrete(8) — defense operations (0=identity/stop)
    """

    metadata = {"render_modes": []}

    def __init__(self, classifier, dataset, attack_generator,
                 attack_config=None, max_steps=config.MAX_DEFENSE_STEPS,
                 device=config.DEVICE):
        super().__init__()

        self.classifier = classifier
        self.classifier.eval()
        self.dataset = dataset
        self.attack_generator = attack_generator
        self.max_steps = max_steps
        self.device = device

        self.attack_config = attack_config or {
            "attack_type": "pgd",
            "eps": config.PGD_EPS,
        }

        # Spaces
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(config.FEATURE_DIM,), dtype=np.float32)
        self.action_space = spaces.Discrete(config.NUM_DEFENSE_ACTIONS)

        # Normalization for feeding images to classifier
        self.normalize = T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225])

        # Internal state
        self.current_image = None
        self.clean_label = None
        self.step_count = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Sample random image from dataset
        idx = self.np_random.integers(0, len(self.dataset))
        image, label = self.dataset[idx]
        self.clean_label = label

        # Generate adversarial example
        image_batch = image.unsqueeze(0).to(self.device)
        label_batch = torch.tensor([label], device=self.device)

        # Pick attack type
        attack_type = self.attack_config.get("attack_type", "pgd")
        if attack_type == "random":
            attack_type = self.np_random.choice(config.ATTACK_TYPES)

        atk_kwargs = {}
        eps = self.attack_config.get("eps")
        if eps is not None and attack_type in ("pgd", "bim", "rfgsm"):
            atk_kwargs["eps"] = eps
            atk_kwargs["alpha"] = eps / 4

        adv_image = self.attack_generator.generate(
            image_batch, label_batch, attack_type, **atk_kwargs)
        self.current_image = adv_image.squeeze(0)
        self.step_count = 0

        obs = self._get_observation()
        info = {"clean_label": label, "attack_type": attack_type}
        return obs, info

    def step(self, action):
        # Apply defense
        self.current_image = apply_defense(self.current_image, action)
        self.step_count += 1

        terminated = (action == 0) or (self.step_count >= self.max_steps)
        truncated = False
        reward = config.STEP_PENALTY

        info = {
            "step_count": self.step_count,
            "action_name": get_defense_name(action),
            "correct": False,
            "confidence": 0.0,
        }

        if terminated:
            # Classify the defended image
            with torch.no_grad():
                normalized = self.normalize(self.current_image)
                normalized = normalized.unsqueeze(0).to(self.device)
                pred, conf, probs = self.classifier.get_prediction(normalized)
                true_prob = probs[0, self.clean_label].item()

            if pred == self.clean_label:
                reward += config.CORRECT_REWARD
                reward += config.CONFIDENCE_BONUS_SCALE * true_prob
                info["correct"] = True
            info["confidence"] = conf
            info["predicted"] = pred
            info["true_class_prob"] = true_prob

        obs = self._get_observation()
        return obs, reward, terminated, truncated, info

    def _get_observation(self):
        """Extract EfficientNet features from current image."""
        with torch.no_grad():
            normalized = self.normalize(self.current_image)
            normalized = normalized.unsqueeze(0).to(self.device)
            features = self.classifier.extract_features(normalized)
            return features.squeeze(0).cpu().numpy().astype(np.float32)

    def update_attack_config(self, new_config):
        """Update attack parameters (called by curriculum callback)."""
        self.attack_config.update(new_config)
