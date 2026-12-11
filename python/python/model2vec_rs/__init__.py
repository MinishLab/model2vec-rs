from . import model2vec_rs
from .model2vec_rs import *  # noqa: F403

__doc__ = model2vec_rs.__doc__
if hasattr(model2vec_rs, "__all__"):
    __all__ = model2vec_rs.__all__
