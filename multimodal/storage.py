"""
Lance storage and persistence
"""

import lance
import pyarrow as pa
from typing import Optional, Any
from pathlib import Path
import numpy as np


class LanceWriter:
    """Write processed data to Lance format"""
    
    def __init__(self, path: str, schema: pa.Schema = None):
        self.path = path
        self.schema = schema
        self._writer = None
    
    @staticmethod
    def from_daft(df) -> 'LanceWriter':
        """Create writer from Daft DataFrame"""
        schema = df.schema().to_pyarrow()
        return LanceWriter("", schema)
    
    def write(
        self,
        data,
        mode: str = "append"
    ):
        """Write data to Lance"""
        if isinstance(data, pa.Table):
            table = data
        elif isinstance(data, dict):
            table = pa.table(data)
        else:
            raise ValueError(f"Unsupported data type: {type(data)}")
        
        if Path(self.path).exists():
            existing = lance.dataset(self.path)
            table = pa.concat_tables([existing.to_table(), table])
        
        lance.write_dataset(table, self.path, mode="overwrite")
    
    def write_daft(self, df, mode: str = "append"):
        """Write Daft DataFrame to Lance"""
        pandas_df = df.to_pandas()
        table = pa.Table.from_pandas(pandas_df)
        self.write(table, mode)
    
    def append(self, data):
        """Append data to existing dataset"""
        self.write(data, mode="append")
    
    def create_vector_index(
        self,
        column: str = "embedding",
        index_type: str = "IVF",
        num_partitions: int = 128
    ):
        """Create vector index on written dataset"""
        ds = lance.dataset(self.path)
        ds.create_index(
            [column],
            index_type=index_type,
            num_partitions=num_partitions
        )


class DataConverter:
    """Convert between formats"""
    
    @staticmethod
    def pandas_to_lance(df: pd.DataFrame, path: str):
        """Convert pandas DataFrame to Lance"""
        table = pa.Table.from_pandas(df)
        lance.write_dataset(table, path)
    
    @staticmethod
    def parquet_to_lance(parquet_path: str, lance_path: str):
        """Convert Parquet to Lance"""
        import pyarrow.parquet as pq
        table = pq.read_table(parquet_path)
        lance.write_dataset(table, lance_path)
    
    @staticmethod
    def lance_to_pandas(lance_path: str) -> pd.DataFrame:
        """Convert Lance to pandas DataFrame"""
        ds = lance.dataset(lance_path)
        return ds.to_table().to_pandas()
    
    @staticmethod
    def numpy_to_lance_vectors(
        vectors: np.ndarray,
        path: str,
        column_name: str = "vector"
    ):
        """Store numpy arrays as Lance vectors"""
        from lance.vector import vec_to_table
        table = vec_to_table(vectors)
        table = table.append_column(
            "id", pa.array(range(len(vectors)))
        )
        lance.write_dataset(table, path)
    
    @staticmethod
    def create_embeddings_table(
        ids: list,
        embeddings: np.ndarray,
        texts: list[str] = None,
        metadata: dict = None
    ) -> pa.Table:
        """Create table with embeddings and optional metadata"""
        arrays = {"id": pa.array(ids), "embedding": vec_to_table(embeddings)}
        
        if texts:
            arrays["text"] = pa.array(texts)
        
        if metadata:
            for key, values in metadata.items():
                arrays[key] = pa.array(values)
        
        return pa.table(arrays)
    
    @staticmethod
    def vec_to_table(vectors: np.ndarray) -> pa.Table:
        """Convert numpy vectors to Arrow table"""
        from lance.vector import vec_to_table
        return vec_to_table(vectors)


def write_with_schemaEvolution(
    path: str,
    new_data: dict,
    mode: str = "append"
):
    """Write data with automatic schema evolution"""
    table = pa.table(new_data)
    
    if Path(path).exists():
        existing = lance.dataset(path)
        old_schema = existing.schema
        new_schema = pa.unify_schemas([old_schema, table.schema])
        
        existing_table = existing.to_table()
        combined = pa.concat_tables([existing_table, table])
        combined = combined.cast(old_schema)
        table = combined
    
    lance.write_dataset(table, path, mode="overwrite")
