"""
Main module for multimodal data processing framework
"""

from .dataset import MultimodalDataset, MultimodalConfig
from .processor import (
    DataLoader,
    TextProcessor,
    ImageProcessor,
    AudioProcessor,
    EmbeddingProcessor,
    PipelineBuilder
)
from .storage import (
    LanceWriter,
    DataConverter
)

__version__ = "0.1.0"

__all__ = [
    "MultimodalDataset",
    "MultimodalConfig",
    "DataLoader",
    "TextProcessor", 
    "ImageProcessor",
    "AudioProcessor",
    "EmbeddingProcessor",
    "PipelineBuilder",
    "LanceWriter",
    "DataConverter"
]
