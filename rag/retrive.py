import chromadb
from chromadb.utils import embedding_functions

def create_vector_store(chunks: list[str]):
    
    embedder = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name = "all-MiniLM-L6-v2"
    )
    
    client = chromadb.PersistentClient(path="./chroma_db")
    
    try:
        client.delete_collection("my_documents")
    except:
        pass
    
    collection = client.get_or_create_collection(
        name = "my_documents",
        embedding_function=embedder
    )
    
    collection.add(
        documents=chunks,
        ids=[f"chunk_{i}" for i in range(len(chunks))]
    )
    
    return collection

def get_collection():
    
    embedder = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name = "all-MiniLM-L6-v2"
    )
    
    client = chromadb.PersistentClient(path="./chroma_db")
    
    collection = client.get_or_create_collection(
        name = "my_documents",
        embedding_function=embedder
    )
    
    return collection

def retrive(question: str, n_result: int = 2) -> str:
    collection = get_collection()
    
    result = collection.query(
        query_texts = [question],
        n_results = n_result
    )
    
    chunks = result["documents"][0]
    context = "\n\n---\n\n".join(chunks)
    
    return context