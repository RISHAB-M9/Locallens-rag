
import streamlit as st
import os

from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma


# --------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="LocalLens RAG",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 LocalLens")
st.caption("AI-powered document question answering")


# --------------------------------
# 2. INITIALIZE MODELS AND DATABASE
# --------------------------------

@st.cache_resource
def load_rag():

    embedding = OllamaEmbeddings(
        model="nomic-embed-text"
    )

    llama = ChatOllama(
        model="llama3.2:1b",
        temperature=0
    )

    vectorstore = Chroma(
        collection_name="locallens",
        embedding_function=embedding,
        persist_directory="CHROMA_DB"
    )

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 3}
    )

    return llama, retriever


llama, retriever = load_rag()


# --------------------------------
# 3. IMAGE MAPPING
# --------------------------------

PLAYER_IMAGES = {
    "rahul dravid": ("IMAGES/rd.jpg", "Rahul Dravid"),
    "mahendra singh dhoni": ("IMAGES/dhoni.jpg", "MS Dhoni"),
    "ms dhoni": ("IMAGES/dhoni.jpg", "MS Dhoni"),
    "virat kohli": ("IMAGES/virat.jpg", "Virat Kohli"),
    "rohit gurunath sharma": ("IMAGES/rohit_sharma.jpg", "Rohit Sharma"),
    "yuvraj singh": ("IMAGES/yv.jpg", "Yuvraj Singh"),
    "shane warne": ("IMAGES/sw.jpg", "Shane Warne"),
    "ben stokes": ("IMAGES/benstokes.jpg", "Ben Stokes")
}


# --------------------------------
# 4. CHAT HISTORY
# --------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.write(message["content"])

        if message["role"] == "assistant" and message.get("image"):
            image_path, caption = message["image"]

            if os.path.exists(image_path):
                st.image(
                    image_path,
                    caption=caption,
                    width=300
                )


# --------------------------------
# 5. CHAT INPUT
# --------------------------------

question = st.chat_input(
    "Ask something about your documents..."
)


if question:

    # Display user question
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.write(question)


    # --------------------------------
    # 6. RETRIEVE DOCUMENTS
    # --------------------------------

    with st.chat_message("assistant"):

        with st.spinner("Searching documents and generating answer..."):

            retrieved_docs = retriever.invoke(question)

            context = "\n\n".join(
                doc.page_content for doc in retrieved_docs
            )


            # --------------------------------
            # 7. CREATE PROMPT
            # --------------------------------

            prompt = f"""
You are a question-answering assistant.

Answer the user's question using ONLY the provided context.

Rules:
1. Give a short and direct answer.
2. Answer only what the user asks.
3. Use a maximum of 1-2 sentences.
4. Do not provide unnecessary information.
5. Do not guess or invent answers.
6. If the answer is unavailable, say:
   "I don't know based on the provided documents."

Context:
{context}

Question:
{question}

Answer:
"""


            # --------------------------------
            # 8. GENERATE ANSWER
            # --------------------------------

            if not retrieved_docs:

                answer = "I don't know based on the provided documents."

            else:

                response = llama.invoke(prompt)
                answer = response.content


            st.write(answer)


            # --------------------------------
            # 9. DISPLAY RELEVANT IMAGE
            # --------------------------------

            image_info = None

            combined_text = (question + " " + context).lower()

            # Prefer the specific player mentioned in the question
            # Otherwise, use the retrieved context

            for player, image_data in PLAYER_IMAGES.items():

                if player in question.lower():
                    image_info = image_data
                    break

            if image_info is None:

                for player, image_data in PLAYER_IMAGES.items():

                    if player in context.lower():
                        image_info = image_data
                        break


            # Display image if available

            if image_info:

                image_path, caption = image_info

                if os.path.exists(image_path):

                    st.image(
                        image_path,
                        caption=caption,
                        width=300
                    )

                else:

                    st.warning(
                        f"Image not found: {image_path}"
                    )


            # --------------------------------
            # 10. DISPLAY RETRIEVED DOCUMENTS
            # --------------------------------

            with st.expander("View retrieved documents"):

                for i, doc in enumerate(retrieved_docs):

                    st.markdown(f"**Document {i + 1}**")

                    st.write(doc.page_content)

                    st.write(doc.metadata)


            # --------------------------------
            # 11. SAVE CHAT HISTORY
            # --------------------------------

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "image": image_info
            })


# --------------------------------
# 12. CLEAR CHAT
# --------------------------------

if st.button("Clear Chat"):

    st.session_state.messages = []

    st.rerun()
