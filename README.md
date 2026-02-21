# Multimodal Data Processing Framework

A data processing framework combining **Daft** (distributed data engine for multimodal AI) and **Lance** (ML-native columnar format) for building efficient multimodal data pipelines.

## Features

- **Daft Integration**: Distributed processing of images, text, audio, video
- **Lance Storage**: Fast random access, vector search, data versioning
- **Unified Pipeline**: Process with Daft → Store in Lance → Query efficiently
- **Vector Search**: Built-in ANN indices for semantic search
- **Schema Evolution**: Add columns without rewriting data

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
from multimodal import DataLoader, PipelineBuilder, LanceWriter, DataConverter

# Load data with Daft
df = DataLoader.from_files("data/*.parquet")

# Build processing pipeline
results = (
    PipelineBuilder(df)
    .add_text_processing(["content"])
    .add_embeddings("content", modality="text")
    .filter(df["category"] == "A")
    .collect()
)

# Store in Lance
LanceWriter("output.lance").write_daft(df)
```

## Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Sources   │────▶│    Daft     │────▶│   Lance    │
│ (S3, local) │     │ Processing  │     │  Storage   │
└─────────────┘     └─────────────┘     └─────────────┘
                                             │
                                             ▼
                                      ┌─────────────┐
                                      │   Query     │
                                      │ (Vector/SQL)│
                                      └─────────────┘
```

## Components

| Module | Description |
|--------|-------------|
| `dataset.py` | Lance-backed dataset with versioning |
| `processor.py` | Daft-based data loading and transformations |
| `storage.py` | Lance persistence and data conversion |

## Examples

See `examples/` directory for complete pipelines:
- `image_pipeline.py` - Image processing and search
- `document_pipeline.py` - Text embeddings and semantic search  
- `full_pipeline.py` - Complete multimodal pipeline

## API

### DataLoader
- `from_files(path, format)` - Load from files
- `from_url(urls)` - Create from URLs
- `from_s3(path)` - Load from S3

### PipelineBuilder
- `add_text_processing(columns)` - Normalize, tokenize text
- `add_image_processing(columns)` - Decode, resize images
- `add_embeddings(column, modality)` - Generate embeddings
- `filter(expr)` - Filter rows
- `collect()` - Execute and return pandas

### LanceWriter
- `write(data)` - Write to Lance
- `write_daft(df)` - Write Daft DataFrame
- `create_vector_index(column)` - Create ANN index

### MultimodalDataset
- `to_pandas()` - Convert to pandas
- `search(query_vector, column)` - Vector similarity search
- `versions()` - Get version history
- `checkout(version)` - Time travel to version
