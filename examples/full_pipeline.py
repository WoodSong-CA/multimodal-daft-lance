"""
Complete multimodal processing pipeline example
Combines text, images, and embeddings with Lance storage
"""

import daft
import lance
import pandas as pd
import numpy as np
from pathlib import Path


def full_pipeline_example():
    """Complete multimodal processing pipeline"""
    
    # =========================================
    # Step 1: Load raw data with Daft
    # =========================================
    
    # Create sample multimodal data
    data = {
        "id": list(range(1, 101)),
        "text": [f"Sample document {i} with some content" for i in range(1, 101)],
        "image_url": [f"s3://bucket/images/img_{i}.jpg" for i in range(1, 101)],
        "category": np.random.choice(["A", "B", "C"], 100).tolist(),
        "score": np.random.rand(100).tolist()
    }
    
    df = daft.from_pydict(data)
    
    # =========================================
    # Step 2: Process with Daft
    # =========================================
    
    # Text processing
    df = df.with_column(
        "text_normalized",
        df["text"].str.lower().str.strip()
    )
    
    # Add length feature
    df = df.with_column(
        "text_length",
        df["text_normalized"].str.len()
    )
    
    # Generate embeddings (using built-in)
    df = df.with_column(
        "embedding",
        df["text_normalized"].embeddings.text(
            model="sentence-transformers/all-MiniLM-L6-v2"
        )
    )
    
    # Filter
    df = df.filter(df["category"] == "A")
    
    # Select columns
    df = df.select(["id", "text", "category", "text_length", "embedding"])
    
    # =========================================
    # Step 3: Convert and store in Lance
    # =========================================
    
    pandas_df = df.to_pandas()
    
    # Convert embeddings to proper format
    embeddings_list = pandas_df['embedding'].tolist()
    
    import pyarrow as pa
    
    table = pa.table({
        "id": pa.array(pandas_df['id'].tolist()),
        "text": pa.array(pandas_df['text'].tolist()),
        "category": pa.array(pandas_df['category'].tolist()),
        "text_length": pa.array(pandas_df['text_length'].tolist()),
        "embedding": pa.array(embeddings_list, type=pa.list_(pa.float32(), 384))
    })
    
    # Write to Lance
    output_path = "/tmp/multimodal_data.lance"
    lance.write_dataset(table, output_path)
    
    # Create vector index
    ds = lance.dataset(output_path)
    ds.create_index(["embedding"], index_type="IVF", num_partitions=2)
    
    print(f"Pipeline complete! Data written to {output_path}")
    print(f"Total records: {ds.count_rows()}")
    
    return output_path


def query_pipeline(lance_path: str):
    """Query the stored multimodal data"""
    
    ds = lance.dataset(lance_path)
    
    # Basic SQL query
    print("\n=== Filtered query (category = A, score > 0.5) ===")
    results = ds.to_table(
        filter=(ds.to_table().column("category") == "A")
    )
    print(f"Filtered results: {len(results)} records")
    
    # Vector search
    print("\n=== Vector similarity search ===")
    from lance.vector import vec_to_table
    query_vec = np.random.rand(384).astype(np.float32)
    query_vec = query_vec / np.linalg.norm(query_vec)
    
    search_results = ds.to_table(
        nearest={
            "column": "embedding",
            "k": 5,
            "query": vec_to_table(query_vec.reshape(1, -1))
        }
    )
    
    print("Top 5 similar documents:")
    print(search_results.to_pandas()[['id', 'text', 'category']])
    
    # Hybrid search
    print("\n=== Hybrid search (vector + filter) ===")
    hybrid_results = ds.to_table(
        nearest={
            "column": "embedding",
            "k": 5,
            "query": vec_to_table(query_vec.reshape(1, -1)),
            "filter": "category = 'A'"
        }
    )
    print("Top 5 similar in category A:")
    print(hybrid_results.to_pandas()[['id', 'text', 'category']])
    
    # Time travel / versioning
    print("\n=== Version history ===")
    print(f"Available versions: {ds.versions()}")


if __name__ == "__main__":
    # Run full pipeline
    data_path = full_pipeline_example()
    
    # Query results
    query_pipeline(data_path)
