"""
Example: Document embedding and search pipeline
"""

import daft
import lance
import pandas as pd
import numpy as np


def create_document_embeddings():
    """Create embeddings for documents using Daft"""
    
    # Sample documents
    documents = [
        {"id": 1, "text": "Machine learning is a subset of artificial intelligence.", "source": "wiki"},
        {"id": 2, "text": "Deep learning uses neural networks with multiple layers.", "source": "wiki"},
        {"id": 3, "text": "Natural language processing deals with text data.", "source": "wiki"},
        {"id": 4, "text": "Computer vision enables computers to understand images.", "source": "wiki"},
        {"id": 5, "text": "Reinforcement learning trains agents through rewards.", "source": "wiki"},
    ]
    
    df = daft.from_pydict({
        "id": [d["id"] for d in documents],
        "text": [d["text"] for d in documents],
        "source": [d["source"] for d in documents]
    })
    
    # Normalize text
    df = df.with_column(
        "text_normalized",
        df["text"].str.lower().str.strip()
    )
    
    # Generate embeddings
    df = df.with_column(
        "embedding",
        df["text_normalized"].embeddings.text(
            model="sentence-transformers/all-MiniLM-L6-v2",
            batch_size=1
        )
    )
    
    return df


def store_embeddings_in_lance(df, output_path: str):
    """Store embeddings in Lance with vector index"""
    import pyarrow as pa
    
    pandas_df = df.to_pandas()
    
    # Convert embeddings to fixed-size list
    embeddings = pandas_df['embedding'].tolist()
    
    table = pa.table({
        "id": pa.array(pandas_df['id'].tolist()),
        "text": pa.array(pandas_df['text'].tolist()),
        "source": pa.array(pandas_df['source'].tolist()),
        "embedding": pa.array(embeddings, type=pa.list_(pa.float32(), 384))
    })
    
    # Write to Lance
    lance.write_dataset(table, output_path)
    
    # Create vector index
    ds = lance.dataset(output_path)
    ds.create_index(
        ["embedding"],
        index_type="IVF",
        num_partitions=2
    )
    
    return ds


def semantic_search(query: str, lance_path: str, top_k: int = 3):
    """Perform semantic search on documents"""
    from sentence_transformers import SentenceTransformer
    
    # Encode query
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    query_embedding = model.encode([query])
    
    # Search
    ds = lance.dataset(lance_path)
    from lance.vector import vec_to_table
    
    results = ds.to_table(
        nearest={
            "column": "embedding",
            "k": top_k,
            "query": vec_to_table(query_embedding)
        }
    )
    
    return results.to_pandas()


def hybrid_search(query: str, lance_path: str, top_k: int = 3):
    """Combine vector search with keyword filtering"""
    from sentence_transformers import SentenceTransformer
    
    # Encode query
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    query_embedding = model.encode([query])
    
    # Search with filter
    ds = lance.dataset(lance_path)
    from lance.vector import vec_to_table
    
    results = ds.to_table(
        nearest={
            "column": "embedding",
            "k": top_k,
            "query": vec_to_table(query_embedding),
            "filter": "source = 'wiki'"
        }
    )
    
    return results.to_pandas()


if __name__ == "__main__":
    print("Document embedding pipeline")
    
    # Create embeddings
    df = create_document_embeddings()
    print("Embeddings created:")
    print(df.to_pandas())
    
    # Store in Lance
    store_embeddings_in_lance(df, "/tmp/document_embeddings.lance")
    print("\nStored in Lance with vector index")
    
    # Semantic search
    results = semantic_search("What is deep learning?", "/tmp/document_embeddings.lance")
    print("\nSemantic search results:")
    print(results[['text', 'id']])
