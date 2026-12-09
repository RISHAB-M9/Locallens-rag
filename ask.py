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
1. Understand the meaning and intent of the user's question.
2. Match the question with relevant information in the context,
   even when different words or phrases are used.
3. If the question asks who a person is, identify the person
   using all relevant clues in the context.
4. For example, phrases such as "battled cancer",
   "diagnosed with cancer", and "underwent chemotherapy"
   refer to related information.
5. If the context identifies the person associated with
   these events, return that person's full name.
6. If multiple documents are retrieved, choose the person
   whose information most closely matches the question.
7. Ignore unrelated information.
8. Answer only what the user explicitly asks.
9. Keep the answer short and direct.
10. Do not guess or invent information.
11. If the answer cannot be identified confidently from
    the context, respond:
    "I don't know based on the provided documents."


Context:
{context}

Question:
{question}
"""

response = llama.invoke(prompt)

print("\n--- FINAL ANSWER ---")
print(response.content)



