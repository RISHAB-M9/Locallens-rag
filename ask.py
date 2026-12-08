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


question = input("\n Ask the question: ")

retriever = LOCLEN.as_retriever(search_kwargs={"k": 1})

retrieved_docs = retriever.invoke(question)

for doc in retrieved_docs:
    print("\n--- RETRIEVED DOCUMENT ---")
    print(doc.page_content)

context = "\n\n".join(doc.page_content for doc in retrieved_docs)

prompt = f"""

You are a question-answering assistant.
Answer the user's question using ONLY the provided context.

Rules:
1. Answer only what the user explicitly asks.
2. Keep the answer short and direct.
3. Use only 1-2 sentences.
4. Do not provide additional background information.
5. Do not repeat the retrieved context.
6. If the answer is not available in the context, say:
   "I don't know based on the provided documents."


Context:
{context}

Question:
{question}
"""

response = llama.invoke(prompt)

print("\n--- FINAL ANSWER ---")
print(response.content)



