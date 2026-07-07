from utils.registry import Registry

DATASET_REGISTRY = Registry("DATASET")
DATASET_REGISTRY.__doc__ = """
Registry for datasets
It must returns an instance of :class:`Backbone`.
"""

from .UrbanElementsReID import UrbanElementsReID
from .UrbanElementsReID_test import UrbanElementsReID_test

__all__ = [k for k in globals().keys() if "builtin" not in k and not k.startswith("_")]
