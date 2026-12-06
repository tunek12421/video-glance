"""video-glance: let a language model look at a video locally (frames per shot + a text timeline)."""
from .glance import glance
from .media import GlanceError

__version__ = "0.1.0"
__all__ = ["glance", "GlanceError", "__version__"]
