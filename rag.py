import os
from dotenv import load_dotenv

from langchain_chroma import Chroma

from langchain_google_genai import GoogleGenerativeAIEmbeddings

from langchain_groq import ChatGroq
# STEP 1: Load API key
load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("GOOGLE_API_KEY not found in .env file")


# STEP 2: Initialize embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=api_key
)


# STEP 3: Connect to ChromaDB
vector_store = Chroma(
    collection_name="nasa_mars_research",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)


# STEP 4: Initialize Gemini LLM
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.3,
    api_key=os.getenv("GROQ_API_KEY")
)


# STEP 5: Get user question
question = input("\nAsk a question about human Mars missions: ")


# STEP 6: Retrieve relevant documents
print("\nSearching NASA documents...")

results = vector_store.similarity_search(
    question,
    k=3
)

print("Document retrieval completed!")


# STEP 7: Prepare context
context = ""

for document in results:

    context += f"""
Source: {document.metadata['source']}
Page: {document.metadata['page']}

Content:
{document.page_content}
"""


# STEP 8: Create prompt
prompt = f"""
You are a NASA Mars Mission Research Assistant.

Answer the user's question using ONLY the provided research context.

If the answer is not available in the context,
clearly say that the available documents do not provide enough information.

Research Context:
{context}

User Question:
{question}

Answer:
"""


# STEP 9: Generate answer
print("\nGenerating answer using Gemini...")

response = llm.invoke(prompt)


# STEP 10: Display answer
print("\n========== NASA MARS RESEARCH ANSWER ==========")

print(response.content)


# STEP 11: Display sources
print("\n========== SOURCES ==========")

for document in results:

    print(
        f"{document.metadata['source']} "
        f"- Page {document.metadata['page']}"
    )