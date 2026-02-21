"""
Example: Image processing pipeline with Daft and Lance
"""

import daft
import lance
from pathlib import Path
import pandas as pd
import numpy as np


def process_images_with_daft():
    """Process images using Daft"""
    
    # Load images from directory
    df = daft.from_glob_path("s3://daft-public-data/laion-sample-images/*")
    
    # Download and decode images
    df = df.with_column(
        "image",
        df["path"].url.download().image.decode()
    )
    
    # Resize images
    df = df.with_column(
        "resized_image",
        df["image"].image.resize(224, 224)
    )
    
    # Get metadata
    df = df.with_column("height", df["image"].image.height)
    df = df.with_column("width", df["image"].image.width)
    
    # Convert to numpy for model input
    df = df.with_column(
        "image_array",
        df["resized_image"].image.to_numpy()
    )
    
    return df.collect().to_pandas()


def store_images_in_lance(images_df: pd.DataFrame, output_path: str):
    """Store processed images in Lance format"""
    import pyarrow as pa
    
    # Convert images to bytes for storage
    from PIL import Image
    import io
    
    image_bytes = []
    for _, row in images_df.iterrows():
        img = Image.fromarray(row['image_array'])
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        image_bytes.append(buf.getvalue())
    
    table = pa.table({
        "path": pa.array(images_df['path'].tolist()),
        "image_bytes": pa.array(image_bytes),
        "height": pa.array(images_df['height'].tolist()),
        "width": pa.array(images_df['width'].tolist())
    })
    
    lance.write_dataset(table, output_path)


def search_similar_images(query_image_path: str, lance_path: str, top_k: int = 5):
    """Search for similar images using vector similarity"""
    # Load query image and get embedding
    from PIL import Image
    import numpy as np
    
    img = Image.open(query_image_path).resize((224, 224))
    query_vector = np.array(img).flatten().reshape(1, -1).astype(np.float32)
    
    # Normalize
    query_vector = query_vector / np.linalg.norm(query_vector)
    
    # Search in Lance
    ds = lance.dataset(lance_path)
    from lance.vector import vec_to_table
    
    results = ds.to_table(
        nearest={
            "column": "embedding",
            "k": top_k,
            "query": vec_to_table(query_vector)
        }
    )
    
    return results.to_pandas()


if __name__ == "__main__":
    print("Image processing example")
    print("Use: process_images_with_daft() to process images")
    print("Use: store_images_in_lance() to store in Lance")
    print("Use: search_similar_images() to search")
