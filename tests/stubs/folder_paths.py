"""Minimal stand-in for ComfyUI's folder_paths module (tests only)."""
import os

models_dir = os.environ.get(
    "BEN3_TEST_MODELS_DIR", os.path.join(os.getcwd(), ".test-models")
)


def add_model_folder_path(name, path):
    pass


def get_folder_paths(name):
    return [os.path.join(models_dir, name)]


def get_filename_list(name):
    folder = os.path.join(models_dir, name)
    if not os.path.isdir(folder):
        return []
    return sorted(f for f in os.listdir(folder) if f.endswith((".pth", ".pt", ".safetensors")))


def get_full_path(folder_name, filename):
    path = os.path.join(models_dir, folder_name, filename)
    return path if os.path.isfile(path) else None
