import torch
import torch.nn as nn
import torchattacks

import config


class NormalizationWrapper(nn.Module):
    """Wraps a classifier to normalize [0,1] inputs internally.

    torchattacks expects models that take [0,1] images. This wrapper
    applies ImageNet normalization inside forward() so attacks can
    operate in the [0,1] pixel space.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x_norm = (x - self.mean) / self.std
        return self.model(x_norm)


class AttackGenerator:
    """Generates adversarial examples using torchattacks.

    All attacks operate on [0,1] images via NormalizationWrapper.
    Supports the 5 attacks from the base paper: PGD, BIM, R+FGSM, DeepFool, CW.
    """

    def __init__(self, model, device=config.DEVICE):
        self.device = device
        self.wrapped_model = NormalizationWrapper(model).to(device).eval()

    def generate(self, images, labels, attack_type, **kwargs):
        """Generate adversarial images.

        Args:
            images: (B, 3, H, W) in [0,1]
            labels: (B,) integer labels
            attack_type: one of "pgd", "bim", "rfgsm", "deepfool", "cw"
            **kwargs: override default attack parameters

        Returns:
            Adversarial images in [0,1], same shape as input.
        """
        atk = self._get_attack(attack_type, **kwargs)
        adv_images = atk(images.to(self.device), labels.to(self.device))
        return adv_images.detach()

    def _get_attack(self, attack_type, **kwargs):
        attack_type = attack_type.lower()

        if attack_type == "pgd":
            eps = kwargs.get("eps", config.PGD_EPS)
            alpha = kwargs.get("alpha", config.PGD_ALPHA)
            steps = kwargs.get("steps", config.PGD_STEPS)
            return torchattacks.PGD(
                self.wrapped_model, eps=eps, alpha=alpha, steps=steps,
                random_start=config.PGD_RANDOM_START)

        elif attack_type == "bim":
            eps = kwargs.get("eps", config.BIM_EPS)
            alpha = kwargs.get("alpha", config.BIM_ALPHA)
            steps = kwargs.get("steps", config.BIM_STEPS)
            return torchattacks.BIM(
                self.wrapped_model, eps=eps, alpha=alpha, steps=steps)

        elif attack_type == "rfgsm":
            eps = kwargs.get("eps", config.RFGSM_EPS)
            alpha = kwargs.get("alpha", config.RFGSM_ALPHA)
            steps = kwargs.get("steps", config.RFGSM_STEPS)
            return torchattacks.RFGSM(
                self.wrapped_model, eps=eps, alpha=alpha, steps=steps)

        elif attack_type == "deepfool":
            steps = kwargs.get("steps", config.DEEPFOOL_STEPS)
            overshoot = kwargs.get("overshoot", config.DEEPFOOL_OVERSHOOT)
            return torchattacks.DeepFool(
                self.wrapped_model, steps=steps, overshoot=overshoot)

        elif attack_type == "cw":
            c = kwargs.get("c", config.CW_C)
            kappa = kwargs.get("kappa", config.CW_KAPPA)
            steps = kwargs.get("steps", config.CW_STEPS)
            lr = kwargs.get("lr", config.CW_LR)
            return torchattacks.CW(
                self.wrapped_model, c=c, kappa=kappa, steps=steps, lr=lr)

        else:
            raise ValueError(f"Unknown attack type: {attack_type}")
