"""Minimal stand-in for comfy.utils (tests only)."""


class ProgressBar:
    def __init__(self, total):
        self.total = total

    def update_absolute(self, value, total=None):
        pass
