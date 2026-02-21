"""
Multimodal Data Processing Framework
Combines Daft for distributed processing with Lance for efficient storage
"""

from dataclasses import dataclass
from typing import Callable, Optional, Any
import numpy as np
import pandas as pd
import pyarrow as pa
import lance
from pathlib import Path


@dataclass
class MultimodalConfig:
    """Configuration for multimodal processing pipeline"""
    storage_path: str
    vector_index: bool = True
    vector_column: str = "embedding"
    vector_dim: Optional[int] = None
    text_columns: list[str] = None
    image_columns: list[str] = None
    audio_columns: list[str] = None
    video_columns: list[str] = None
    
    def __post_init__(self):
        if self.text_columns is None:
            self.text_columns = []
        if self.image_columns is None:
            self.image_columns = []
        if self.audio_columns is None:
            self.audio_columns = []
        if self.video_columns is None:
            self.video_columns = []


class MultimodalDataset:
    """Lance-backed dataset with multimodal support"""
    
    def __init__(self, path: str, config: MultimodalConfig = None):
        self.path = path
        self.config = config
        self._dataset = None
        self._load()
    
    def _load(self):
        if Path(self.path).exists():
            self._dataset = lance.dataset(self.path)
    
    @property
    def schema(self) -> pa.Schema:
        if self._dataset:
            return self._dataset.schema
        return None
    
    @property
    def num_rows(self) -> int:
        if self._dataset:
            return self._dataset.count_rows()
        return 0
    
    def to_table(self, columns: list[str] = None) -> pa.Table:
        if self._dataset:
            return self._dataset.to_table(columns=columns)
        raise ValueError("Dataset not initialized")
    
    def to_pandas(self, columns: list[str] = None) -> pd.DataFrame:
        return self.to_table(columns).to_pandas()
    
    def to_pydantic(self, model_class: type, columns: list[str] = None):
        """Convert to Pydantic models"""
        df = self.to_pandas(columns)
        return [model_class(**row) for row in df.to_dicts()]
    
    def filter(self, filter_expr: str) -> 'MultimodalDataset':
        """Filter the dataset"""
        filtered = self._dataset.to_table().filter(pa.compute.match_substring(filter_expr))
        return self._create_view(filtered)
    
    def _create_view(self, table: pa.Table) -> 'MultimodalDataset':
        """Create a view of the dataset"""
        import tempfile
        import os
        temp_dir = tempfile.mkdtemp()
        temp_path = os.path.join(temp_dir, "view.lance")
        lance.write_dataset(table, temp_path)
        return MultimodalDataset(temp_path, self.config)
    
    def search(
        self,
        query_vector: np.ndarray,
        column: str = "embedding",
        limit: int = 10,
        filter_expr: str = None
    ) -> pd.DataFrame:
        """Vector similarity search"""
        if not self._dataset:
            raise ValueError("Dataset not initialized")
        
        from lance.vector import vec_to_table
        query_table = vec_to_table(query_vector.reshape(1, -1))
        
        results = self._dataset.to_table(
            nearest={
                "column": column,
                "k": limit,
                "query": query_table,
                "filter": filter_expr
            }
        )
        return results.to_pandas()
    
    def create_index(
        self,
        column: str = "embedding",
        index_type: str = "IVF",
        num_partitions: int = 128
    ):
        """Create vector index"""
        if not self._dataset:
            raise ValueError("Dataset not initialized")
        
        self._dataset.create_index(
            [column],
            index_type=index_type,
            num_partitions=num_partitions
        )
    
    def versions(self) -> list:
        """Get dataset versions"""
        return self._dataset.versions()
    
    def checkout(self, version: int):
        """Checkout specific version"""
        self._dataset = self._dataset.checkout(version)
    
    def get_latest_version(self) -> int:
        """Get latest version number"""
        return self._dataset.latest_version()
