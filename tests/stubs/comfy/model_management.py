"""Minimal stand-in for comfy.model_management (tests only)."""
import torch


def get_torch_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def soft_empty_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
