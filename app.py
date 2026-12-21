import os
import streamlit as st

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq

# ==========================================
# STEP 1: LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()

google_api_key = os.getenv("GOOGLE_API_KEY")
groq_api_key = os.getenv("GROQ_API_KEY")


# ==========================================
# STEP 2: PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="NASA Mars AI Assistant",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# STEP 3: CUSTOM CSS
# ==========================================
st.markdown("""
<style>

/* Main application background */
.stApp {
    background-color: #F3F6FC;
    color: #172B4D;
}

/* Main heading */
.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #123B66 !important;
    text-align: center;
    margin-bottom: 10px;
}

/* Subtitle */
.subtitle {
    color: #526780 !important;
    text-align: center;
    font-size: 16px;
    margin-bottom: 30px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #102A43;
}

section[data-testid="stSidebar"] * {
    color: #F1F5F9;
}

/* Sidebar divider */
section[data-testid="stSidebar"] hr {
    border-color: #38536B;
}

/* Main text */
.stMarkdown, p, label {
    color: #243B53;
}

/* Chat input container */
div[data-testid="stChatInput"] {
    background-color: #FFFFFF !important;
    border: 1px solid #B8C7D9 !important;
    border-radius: 12px !important;
}

/* Chat input text */
div[data-testid="stChatInput"] textarea {
    background-color: #FFFFFF !important;
    color: #172B4D !important;
    -webkit-text-fill-color: #172B4D !important;
    caret-color: #172B4D !important;
}

/* Placeholder */
div[data-testid="stChatInput"] textarea::placeholder {
    color: #718096 !important;
    -webkit-text-fill-color: #718096 !important;
}

/* Suggested question buttons */
.stButton button {
    background-color: #FFFFFF !important;
    color: #174A7C !important;
    border: 1px solid #B8C7D9 !important;
    border-radius: 10px !important;
    font-weight: 600;
    padding: 10px;
}

/* Button hover */
.stButton button:hover {
    background-color: #E5F0FF !important;
    border-color: #2878C7 !important;
    color: #123B66 !important;
}

/* Answer card */
.answer-box {
    background-color: #FFFFFF;
    color: #243B53 !important;
    padding: 24px;
    border-radius: 14px;
    border: 1px solid #D9E2EF;
    border-left: 5px solid #2878C7;
    margin-top: 15px;
    line-height: 1.7;
}

/* Expander */
div[data-testid="stExpander"] {
    background-color: #FFFFFF;
    border: 1px solid #D9E2EF;
    border-radius: 10px;
}

/* Expander heading */
div[data-testid="stExpander"] summary {
    color: #174A7C !important;
}

/* Chat messages */
div[data-testid="stChatMessage"] {
    background-color: #FFFFFF;
    border: 1px solid #E1E8F0;
    border-radius: 12px;
    padding: 12px;
    margin-bottom: 12px;
}

/* Links */
a {
    color: #2878C7 !important;
}

/* Spinner */
.stSpinner {
    color: #2878C7 !important;
}

</style>
""", unsafe_allow_html=True)
# ==========================================
# STEP 4: INITIALIZE RAG COMPONENTS
# ==========================================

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


# ==========================================
# STEP 5: CHECK API KEYS
# ==========================================

if not google_api_key or not groq_api_key:

    st.error("API keys are missing. Please check your .env file.")
    st.stop()


# ==========================================
# STEP 6: LOAD COMPONENTS
# ==========================================

try:
    vector_store, llm = load_rag()

except Exception as e:
    st.error(f"Unable to initialize RAG components: {e}")
    st.stop()


# ==========================================
# STEP 7: SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# ==========================================
# STEP 8: SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🚀 NASA MARS AI")

    st.caption("Research Assistant | RAG Application")

    st.divider()

    st.subheader("🛰️ Research Topics")

    topics = [
        "Mars Mission Challenges",
        "Space Radiation",
        "Life Support Systems",
        "Astronaut Health",
        "Mars Landing",
        "Communication Delays"
    ]

    for topic in topics:
        st.write(f"🔹 {topic}")

    st.divider()

    st.subheader("📊 Project Information")

    st.write("📄 NASA Research PDFs: 5")
    st.write("🧩 Indexed Chunks: 207")
    st.write("🗄️ Vector Database: ChromaDB")
    st.write("🤖 Answer Model: Groq")

    st.divider()

    if st.button("🗑️ Clear Chat History", use_container_width=True):

        st.session_state.messages = []
        st.rerun()

    st.caption("Powered by Python, LangChain and AI")


# ==========================================
# STEP 9: MAIN HEADER
# ==========================================

st.markdown(
    '<div class="main-title">🚀 NASA Mars Mission Research Assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Explore the science, technology and challenges '
    'of human exploration of Mars.</div>',
    unsafe_allow_html=True
)


# ==========================================
# STEP 10: SUGGESTED QUESTIONS
# ==========================================

st.subheader("🌌 Explore Mars Research")

suggested_questions = [
    "Why is sending humans to Mars difficult?",
    "How does space radiation affect astronauts?",
    "Why is life support important?",
    "How will astronauts get oxygen on Mars?"
]

cols = st.columns(2)

selected_question = None

for index, question in enumerate(suggested_questions):

    with cols[index % 2]:

        if st.button(question, use_container_width=True):

            selected_question = question


# ==========================================
# STEP 11: DISPLAY CHAT HISTORY
# ==========================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant" and "sources" in message:

            with st.expander("📚 View NASA Research Sources"):

                for source in message["sources"]:
                    st.write(source)


# ==========================================
# STEP 12: USER INPUT
# ==========================================

question = st.chat_input("Ask anything about human Mars missions...")

if selected_question:
    question = selected_question


# ==========================================
# STEP 13: PROCESS USER QUESTION
# ==========================================

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("🛰️ Searching NASA research documents..."):

            try:

                # Retrieve relevant documents
                results = vector_store.similarity_search(
                    question,
                    k=3
                )

                if not results:
                    st.warning("No relevant NASA research documents found.")

                else:

                    # Prepare context
                    context = ""

                    for document in results:

                        context += f"""
Source: {document.metadata['source']}
Page: {document.metadata['page']}

Content:
{document.page_content}

"""

                    # Prepare prompt
                    prompt = f"""
You are a NASA Mars Mission Research Assistant.

Answer the user's question using ONLY the supplied research context.

Explain the answer clearly and use simple language.

Do not invent facts or unsupported information.

If the research context does not contain enough information,
clearly mention that.

RESEARCH CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

                    # Generate answer
                    response = llm.invoke(prompt)

                    answer = response.content

                    if isinstance(answer, list):
                        answer = "\n".join(
                            item["text"]
                            for item in answer
                            if isinstance(item, dict)
                            and item.get("type") == "text"
                        )

                    if not isinstance(answer, str) or not answer.strip():
                        raise ValueError("The AI returned an empty answer.")

                    # Prepare sources
                    sources = []

                    for document in results:

                        source = (
                            f"📄 {document.metadata['source']} "
                            f"| Page {document.metadata['page']}"
                        )

                        if source not in sources:
                            sources.append(source)

                    # Display answer
                    st.markdown("### 🤖 Research Answer")

                    st.markdown(
                        f'<div class="answer-box">{answer}</div>',
                        unsafe_allow_html=True
                    )

                    # Display sources
                    with st.expander("📚 View NASA Research Sources"):

                        for source in sources:
                            st.write(source)

                    # Save answer in history
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })

            except Exception as e:

                st.error(f"Unable to generate answer: {e}")

                st.info(
                    "Check your API quota, internet connection "
                    "and API configuration."
                )