import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_chroma import Chroma 
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import CharacterTextSplitter

# 1. Load environment variables
load_dotenv()

# Define where the database will be stored locally
DB_DIR = "chroma_db"

def build_knowledge_base():
    """
    Reads data/knowledge_base.txt and stores it in a local vector DB.
    Only needs to be run once (or when data changes).
    """
    print(" Building Knowledge Base...")
    
    # 2. Load the text file
    loader = TextLoader("data/knowledge_base.txt")
    documents = loader.load()

    # 3. Split text into chunks 
    text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = text_splitter.split_documents(documents)

    # 4. Create Embeddings
    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")

    # 5. Save to ChromaDB
    Chroma.from_documents(
        documents=docs, 
        embedding=embeddings, 
        persist_directory=DB_DIR,
        collection_name="autostream_knowledge"
    )
    print(" Knowledge Base built and saved to /chroma_db")

def get_retriever():
    """
    Returns the search engine (retriever) for the agent to use.
    """
    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
    
    # Load the existing DB
    vector_db = Chroma(
        persist_directory=DB_DIR, 
        embedding_function=embeddings,
        collection_name="autostream_knowledge"
    )
    
    return vector_db.as_retriever(search_kwargs={"k": 2})

if __name__ == "__main__":
    build_knowledge_base()