from retrive import create_vector_store

def load_document(file_path: str) -> str:
    with open(file_path, "r") as f:
        return f.read()
    
def chunk_text(text: str, chunk_size: int = 200, overlap: int = 50) -> list:
    chunks = []
    start = 0;
    
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk)
        start = end - overlap
    
    return chunks


if __name__ == "__main__" :
    text = load_document("sample.txt")
    
    print(f"Loaded length : {len(text)}")
    print()
    
    chunks = chunk_text(text)
    
    for i, chunk in enumerate(chunks):
        print(f"Chunk {i} len {len(chunk)}")
        print(chunk)
        print()
    
    collection = create_vector_store(chunks)
    
    print(f"Stored {collection.count()} chunks")
    
    results = collection.query(
        query_texts = ["Company name?"],
        n_results =2
    )
    
    print("Results")
    
    for i, result in enumerate(results["documents"][0]):
        print(f"\n file {i} data: {result}")
        
