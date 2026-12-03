from langchain_community.document_loaders import DirectoryLoader,PyPDFLoader,TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma


pdf_loader = DirectoryLoader(
    path="DATA",
    glob="*.pdf",
    loader_cls=PyPDFLoader,
)

txt_loader = DirectoryLoader(
    path="DATA",
    glob="*.txt",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"},
)


pdf_docs = pdf_loader.load()
txt_docs = txt_loader.load()

print("PDF pages:", len(pdf_docs))
print("TXT files:", len(txt_docs))



splitter = RecursiveCharacterTextSplitter(
    chunk_size = 750,
    chunk_overlap = 100,
    )


all_docs = pdf_docs + txt_docs
chunks = splitter.split_documents(all_docs)
print(len(chunks))


embedding = OllamaEmbeddings(
    model="nomic-embed-text"

)



LOCLEN = Chroma(
    collection_name = "locallens",
    embedding_function = embedding,
    persist_directory = "CHROMA_DB"
)
LOCLEN.add_documents(chunks)

Fresult  = LOCLEN.as_retriever().invoke("Yuvraj Singh sixes in an over 2007")


print(Fresult)