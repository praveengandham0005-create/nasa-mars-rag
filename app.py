
import os
import streamlit as st

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="NASA Mars Research Assistant",
    page_icon="🚀",
    layout="wide"
)


# ==================================================
# 2. LOAD API KEYS
# ==================================================

load_dotenv()


def get_api_key(key_name):
    try:
        secret_value = st.secrets.get(key_name)
        if secret_value:
            return secret_value
    except Exception:
        pass

    return os.getenv(key_name)


google_api_key = get_api_key("GOOGLE_API_KEY")
groq_api_key = get_api_key("GROQ_API_KEY")


# ==================================================
# 3. CUSTOM UI DESIGN
# ==================================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F3F6FC;
    color: #172B4D;
}

/* Header */
.main-title {
    color: #123B66;
    font-size: 38px;
    font-weight: 800;
    text-align: center;
    margin-bottom: 5px;
}

.subtitle {
    color: #526780;
    font-size: 16px;
    text-align: center;
    margin-bottom: 30px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #102A43;
}

/* Sidebar text */
section[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

/* Sidebar metric card */
section[data-testid="stSidebar"] div[data-testid="stMetric"] {
    background-color: #163A5F !important;
    border: 1px solid #F28C28 !important;
    border-radius: 12px;
    padding: 15px;
}

/* Metric label */
div[data-testid="stMetricLabel"] {
    color: #DCEAF7 !important;
}

/* Metric value */
div[data-testid="stMetricValue"] {
    color: #FFFFFF !important;
    font-weight: 800;
}

/* Metric delta */
div[data-testid="stMetricDelta"] {
    color: #F28C28 !important;
}

/* Chat input */
div[data-testid="stChatInput"] {
    border: 2px solid #2878C7 !important;
    border-radius: 12px !important;
    background-color: #FFFFFF !important;
}

/* Chat input text */
div[data-testid="stChatInput"] textarea {
    color: #172B4D !important;
    background-color: #FFFFFF !important;
}

/* Input focus */
div[data-testid="stChatInput"]:focus-within {
    border-color: #F28C28 !important;
    box-shadow: 0 0 5px #F28C28 !important;
}

/* Headings */
h1, h2, h3 {
    color: #123B66 !important;
}

/* Chat text */
div[data-testid="stChatMessage"] p {
    color: #243B53 !important;
}

/* Chat message containers */
div[data-testid="stChatMessage"] {
    background-color: #FFFFFF;
    border: 1px solid #D5E1EE;
    border-radius: 12px;
    padding: 12px;
}

/* Expander */
div[data-testid="stExpander"] {
    border: 1px solid #B8C7D9 !important;
    border-radius: 12px;
    background-color: #FFFFFF;
}

/* General text */
p, li {
    color: #243B53;
}

/* Buttons */
.stButton > button {
    background-color: #2878C7;
    color: #FFFFFF !important;
    border-radius: 8px;
    border: 1px solid #2878C7;
    font-weight: 600;
}

/* Button hover */
.stButton > button:hover {
    background-color: #F28C28;
    color: #FFFFFF !important;
    border-color: #F28C28;
}

/* Alerts */
div[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Divider */
hr {
    border-color: #B8C7D9;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 4. HEADER
# ==================================================

st.markdown("""
<div class="main-title">
    🚀 NASA Mars Research Assistant
</div>

<div class="subtitle">
    Explore human Mars missions using NASA research documents
    powered by Retrieval-Augmented Generation (RAG).
</div>
""", unsafe_allow_html=True)


# ==================================================
# 5. API KEY VALIDATION
# ==================================================

if not google_api_key or not groq_api_key:

    st.error(
        "API keys are missing. Configure GOOGLE_API_KEY "
        "and GROQ_API_KEY in your .env file or Streamlit Secrets."
    )

    st.stop()


# ==================================================
# 6. LOAD RAG SYSTEM
# ==================================================

@st.cache_resource
def load_rag():

    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        google_api_key=google_api_key
    )

    vector_store = Chroma(
        collection_name="nasa_mars_research",
        embedding_function=embeddings,
        persist_directory="./chroma_db"
    )

    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0.3,
        api_key=groq_api_key
    )

    return vector_store, llm


# ==================================================
# 7. DATABASE VALIDATION
# ==================================================

try:

    vector_store, llm = load_rag()

    document_count = vector_store._collection.count()

    if document_count == 0:

        st.error(
            "NASA research database is empty! "
            "Please upload the chroma_db folder to GitHub."
        )

        st.stop()

except Exception as e:

    st.error(f"Unable to load RAG system: {e}")
    st.stop()


# ==================================================
# 8. SIDEBAR
# ==================================================

with st.sidebar:

    st.title("🚀 Mars Research")

    st.markdown("---")

    st.subheader("📚 Knowledge Base")

    st.metric(
        label="Indexed NASA Chunks",
        value=document_count
    )

    st.markdown("---")

    st.subheader("⚙️ System Information")

    st.write("📄 NASA Research PDFs: 5")
    st.write("🗄️ Vector Database: ChromaDB")
    st.write("🧠 Embedding Model: Gemini")
    st.write("🤖 Answer Model: Groq")

    st.markdown("---")

    st.subheader("🔍 Research Topics")

    st.write("☢️ Space Radiation")
    st.write("🧑‍🚀 Astronaut Health")
    st.write("🛰️ Communication Delays")
    st.write("🌍 Mars Environment")
    st.write("💧 Life Support Systems")
    st.write("🏠 Mars Habitats")

    st.markdown("---")

    if st.button("🗑️ Clear Chat"):

        st.session_state.messages = []
        st.rerun()


# ==================================================
# 9. CHAT HISTORY
# ==================================================

if "messages" not in st.session_state:

    st.session_state.messages = []


for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("sources"):

            with st.expander("📄 View NASA Research Sources"):

                for source in message["sources"]:

                    st.write(
                        f"📄 {source['file']} - Page {source['page']}"
                    )


# ==================================================
# 10. USER INPUT
# ==================================================

question = st.chat_input(
    "Ask something about human Mars exploration..."
)


# ==================================================
# 11. RAG PIPELINE
# ==================================================

if question:

    with st.chat_message("user"):

        st.markdown(question)

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("assistant"):

        with st.spinner("🔎 Searching NASA research documents..."):

            try:

                # Retrieve relevant documents
                results = vector_store.similarity_search(
                    question,
                    k=3
                )

                if not results:

                    answer = (
                        "I could not find relevant information "
                        "in the available NASA research documents."
                    )

                    sources = []

                else:

                    # Prepare context
                    context = ""
                    sources = []

                    for doc in results:

                        source_file = doc.metadata.get(
                            "source", "Unknown PDF"
                        )

                        page_number = doc.metadata.get(
                            "page",
                            doc.metadata.get("page_number", "N/A")
                        )

                        context += f"""
Source: {source_file}
Page: {page_number}

Content:
{doc.page_content}

------------------------------
"""

                        sources.append({
                            "file": os.path.basename(source_file),
                            "page": page_number
                        })


                    # Build prompt
                    prompt = f"""
You are a NASA Mars Mission Research Assistant.

Answer the user's question using ONLY the provided NASA research context.

Instructions:

1. Give clear and accurate answers.
2. Use simple language.
3. Explain technical terms when necessary.
4. Do not invent facts.
5. If the context does not contain enough information,
   clearly mention that.
6. Use bullet points when helpful.
7. Focus on human Mars exploration.

NASA RESEARCH CONTEXT:

{context}

USER QUESTION:

{question}

ANSWER:
"""

                    # Generate answer
                    response = llm.invoke(prompt)

                    answer = response.content

                # Display answer
                st.markdown(answer)

                # Display sources
                if sources:

                    with st.expander("📄 View NASA Research Sources"):

                        for source in sources:

                            st.write(
                                f"📄 {source['file']} "
                                f"- Page {source['page']}"
                            )

                # Save assistant response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as e:

                st.error(
                    f"Something went wrong: {e}"
                )
