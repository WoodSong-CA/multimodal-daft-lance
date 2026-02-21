"""
Data loading and preprocessing with Daft
"""

import daft
from daft import DataFrame, Series, Expression
from typing import Optional, Callable, Any
import pandas as pd
import numpy as np


class DataLoader:
    """Load data from various sources into Daft DataFrames"""
    
    @staticmethod
    def from_files(
        path: str,
        file_format: str = "parquet",
        schema: dict = None
    ) -> DataFrame:
        """Load data from files (parquet, csv, json, etc.)"""
        if file_format == "parquet":
            df = daft.read_parquet(path)
        elif file_format == "csv":
            df = daft.read_csv(path)
        elif file_format == "json":
            df = daft.read_json(path)
        elif file_format == "images":
            df = daft.from_glob_path(path)
        else:
            raise ValueError(f"Unsupported format: {file_format}")
        
        if schema:
            df = df.schema_apply(schema)
        
        return df
    
    @staticmethod
    def from_url(
        urls: list[str],
        name: str = "url"
    ) -> DataFrame:
        """Create DataFrame from URLs"""
        data = {name: urls}
        return daft.from_pydict(data)
    
    @staticmethod
    def from_s3(
        path: str,
        file_format: str = "parquet",
        **kwargs
    ) -> DataFrame:
        """Load data from S3"""
        return DataLoader.from_files(path, file_format)


class TextProcessor:
    """Text processing operations"""
    
    @staticmethod
    def normalize(df: DataFrame, column: str) -> DataFrame:
        """Normalize text (lowercase, strip whitespace)"""
        return df.with_column(
            f"{column}_normalized",
            df[column].str.lower().str.strip()
        )
    
    @staticmethod
    def tokenize(df: DataFrame, column: str) -> DataFrame:
        """Tokenize text into words"""
        return df.with_column(
            f"{column}_tokens",
            df[column].str.split(" ")
        )
    
    @staticmethod
    def extract_entities(df: DataFrame, column: str) -> DataFrame:
        """Extract entities using regex (simple implementation)"""
        return df.with_column(
            f"{column}_emails",
            df[column].str.extract(r"[\w.-]+@[\w.-]+\.\w+")
        )
    
    @staticmethod
    def concat(df: DataFrame, columns: list[str], delimiter: str = " ") -> DataFrame:
        """Concatenate text columns"""
        expr = df[columns[0]]
        for col in columns[1:]:
            expr = expr.str.concat(delimiter).concat(df[col])
        return df.with_column("concatenated", expr)


class ImageProcessor:
    """Image processing operations"""
    
    @staticmethod
    def decode(df: DataFrame, column: str) -> DataFrame:
        """Decode images from bytes/URLs"""
        return df.with_column(
            f"{column}_image",
            df[column].url.download().image.decode()
        )
    
    @staticmethod
    def resize(
        df: DataFrame,
        column: str,
        width: int,
        height: int
    ) -> DataFrame:
        """Resize images"""
        return df.with_column(
            f"{column}_resized",
            df[column].image.resize(width, height)
        )
    
    @staticmethod
    def to_tensor(df: DataFrame, column: str) -> DataFrame:
        """Convert image to tensor"""
        return df.with_column(
            f"{column}_tensor",
            df[column].image.to_tensor()
        )
    
    @staticmethod
    def to_numpy(df: DataFrame, column: str) -> DataFrame:
        """Convert image to numpy array"""
        return df.with_column(
            f"{column}_array",
            df[column].image.to_numpy()
        )
    
    @staticmethod
    def get_metadata(df: DataFrame, column: str) -> DataFrame:
        """Extract image metadata"""
        return df.with_column(
            f"{column}_height",
            df[column].image.height
        ).with_column(
            f"{column}_width",
            df[column].image.width
        ).with_column(
            f"{column}_mode",
            df[column].image.mode
        )


class AudioProcessor:
    """Audio processing operations"""
    
    @staticmethod
    def decode(df: DataFrame, column: str) -> DataFrame:
        """Decode audio from bytes"""
        return df.with_column(
            f"{column}_audio",
            df[column].url.download().audio.decode()
        )
    
    @staticmethod
    def get_duration(df: DataFrame, column: str) -> DataFrame:
        """Get audio duration"""
        return df.with_column(
            f"{column}_duration",
            df[column].audio.duration
        )
    
    @staticmethod
    def get_sample_rate(df: DataFrame, column: str) -> DataFrame:
        """Get audio sample rate"""
        return df.with_column(
            f"{column}_sample_rate",
            df[column].audio.sample_rate
        )


class EmbeddingProcessor:
    """Embedding generation and operations"""
    
    @staticmethod
    def generate_text_embeddings(
        df: DataFrame,
        column: str,
        model: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 32
    ) -> DataFrame:
        """Generate text embeddings using transformers"""
        return df.with_column(
            f"{column}_embedding",
            df[column].embeddings.text(
                model=model,
                batch_size=batch_size
            )
        )
    
    @staticmethod
    def generate_image_embeddings(
        df: DataFrame,
        column: str,
        model: str = "openai/clip-vit-base-patch32",
        batch_size: int = 32
    ) -> DataFrame:
        """Generate image embeddings using transformers"""
        return df.with_column(
            f"{column}_embedding",
            df[column].embeddings.image(
                model=model,
                batch_size=batch_size
            )
        )
    
    @staticmethod
    def cosine_similarity(
        df: DataFrame,
        embedding_col1: str,
        embedding_col2: str
    ) -> DataFrame:
        """Compute cosine similarity between embeddings"""
        return df.with_column(
            "cosine_similarity",
            df[embedding_col1].embeddings.cosine_similarity(df[embedding_col2])
        )


class UDF:
    """User-defined functions for custom processing"""
    
    @staticmethod
    def apply(
        df: DataFrame,
        func: Callable,
        return_dtype: str,
        *columns: str
    ) -> DataFrame:
        """Apply custom Python function as UDF"""
        udf_expr = daft.udf(return_dtype=return_dtype)(func)
        return df.with_column(
            f"{columns[0]}_udf",
            udf_expr(*[df[col] for col in columns])
        )


class PipelineBuilder:
    """Build processing pipelines"""
    
    def __init__(self, df: DataFrame):
        self.df = df
    
    def add_text_processing(self, columns: list[str]) -> 'PipelineBuilder':
        """Add text processing steps"""
        for col in columns:
            self.df = TextProcessor.normalize(self.df, col)
        return self
    
    def add_image_processing(
        self,
        columns: list[str],
        resize: tuple[int, int] = None
    ) -> 'PipelineBuilder':
        """Add image processing steps"""
        for col in columns:
            self.df = ImageProcessor.decode(self.df, col)
            if resize:
                self.df = ImageProcessor.resize(
                    self.df, f"{col}_image", resize[0], resize[1]
                )
        return self
    
    def add_embeddings(
        self,
        column: str,
        modality: str = "text",
        model: str = None
    ) -> 'PipelineBuilder':
        """Add embedding generation"""
        if modality == "text":
            self.df = EmbeddingProcessor.generate_text_embeddings(
                self.df, column, model=model
            )
        elif modality == "image":
            self.df = EmbeddingProcessor.generate_image_embeddings(
                self.df, column, model=model
            )
        return self
    
    def select(self, *columns: str) -> 'PipelineBuilder':
        """Select specific columns"""
        self.df = self.df.select(*columns)
        return self
    
    def filter(self, expr: Expression) -> 'PipelineBuilder':
        """Add filter expression"""
        self.df = self.df.filter(expr)
        return self
    
    def limit(self, n: int) -> 'PipelineBuilder':
        """Limit number of rows"""
        self.df = self.df.limit(n)
        return self
    
    def collect(self) -> pd.DataFrame:
        """Execute pipeline and collect results"""
        return self.df.to_pandas()
    
    @property
    def dataframe(self) -> DataFrame:
        """Get the Daft DataFrame"""
        return self.df
