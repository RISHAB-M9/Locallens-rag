from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama

embedding = OllamaEmbeddings(
    model="nomic-embed-text"

)


llama = ChatOllama(
    model="llama3.2:1b",
    temperature=0
)


LOCLEN = Chroma(
    collection_name = "locallens",
    embedding_function = embedding,
    persist_directory = "CHROMA_DB"
)


question = input("\n Ask a question: ")

retriever = LOCLEN.as_retriever(search_kwargs={"k": 10})

retrieved_docs = retriever.invoke(question)

context = "\n\n".join(doc.page_content for doc in retrieved_docs)

prompt = f"""
Answer the question using only the context below.
Do not use outside knowledge.
If the answer is not in the context, say "I don't know".
Do not guess or invent an answer.

Context:
{context}

Question:
{question}
"""

response = llama.invoke(prompt)

print(response.content)

print("\n--- Retrieved chunks ---")

