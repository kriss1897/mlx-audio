from .config import ModelConfig
from .convert import copy_supporting_files, prepare_config, write_model_card
from .live import load_live
from .maya2 import Model

DETECTION_HINTS = {"model_type_aliases": ["maya3"]}

__all__ = [
    "Model",
    "ModelConfig",
    "copy_supporting_files",
    "load_live",
    "prepare_config",
    "write_model_card",
]
