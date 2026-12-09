from langchain_community.document_loaders import DirectoryLoader,PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma


pdf_loader = DirectoryLoader(
    path="DATA",
    glob="*.pdf",
    loader_cls=PyPDFLoader,
)



pdf_docs = pdf_loader.load()

print("PDF pages:", len(pdf_docs))


splitter = RecursiveCharacterTextSplitter(
    chunk_size = 700,
    chunk_overlap = 20,
    length_function=len,
    separators=["\n\n", "\n", " ", ""]
    )


all_docs = pdf_docs 
chunks = splitter.split_documents(all_docs)
print("THE NUMBER OF CHUNKS ARE:",len(chunks))


embedding = OllamaEmbeddings(
    model="nomic-embed-text"

)



LOCLEN = Chroma(
    collection_name = "locallens",
    embedding_function = embedding,
    persist_directory = "CHROMA_DB"
)
LOCLEN.add_documents(chunks)

retriever = LOCLEN.as_retriever(
    )

print("CHUNKS CREATED")

