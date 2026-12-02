# -*- coding: utf-8 -*-

from importlib import metadata
from .sphere import ClassicSphere, BatchedEstimator

try:
    __version__ = metadata.version("pyHSP")
except metadata.PackageNotFoundError:
    __version__ = "0.0.0"
