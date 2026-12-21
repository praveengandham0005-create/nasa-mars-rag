import os
from dotenv import load_dotenv
from pypdf import PdfReader
import time
import shutil
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document


# STEP 1: Load API key from .env
load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("Google API key not found in .env file")


# STEP 2: Read NASA PDF documents
folder_path = "documents"

all_documents = []

for filename in os.listdir(folder_path):

    if filename.lower().endswith(".pdf"):

        pdf_path = os.path.join(folder_path, filename)

        print("Reading:", filename)

        reader = PdfReader(pdf_path)

        for page_number, page in enumerate(reader.pages, start=1):

            page_text = page.extract_text()

            if page_text and page_text.strip():

                all_documents.append({
                    "source": filename,
                    "page": page_number,
                    "content": page_text
                })


# STEP 3: Split text into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", " ", ""]
)

all_chunks = []

for document in all_documents:

    chunks = text_splitter.split_text(document["content"])

    for chunk in chunks:

        all_chunks.append(
            Document(
                page_content=chunk,
                metadata={
                    "source": document["source"],
                    "page": document["page"]
                }
            )
        )


print("\nTotal pages:", len(all_documents))
print("Total chunks:", len(all_chunks))


# STEP 4: Initialize Gemini Embeddings
print("\nInitializing Gemini Embeddings...")

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=api_key
)


# STEP 5: Store embeddings in ChromaDB in batches

print("\nCreating embeddings and storing in ChromaDB...")

# Remove incomplete database from previous failed attempt
shutil.rmtree("./chroma_db", ignore_errors=True)

# Create ChromaDB collection
vector_store = Chroma(
    collection_name="nasa_mars_research",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

# Process 20 chunks at a time
batch_size = 20

for start in range(0, len(all_chunks), batch_size):

    end = min(start + batch_size, len(all_chunks))

    batch = all_chunks[start:end]

    print(f"\nProcessing chunks {start + 1} to {end}")

    vector_store.add_documents(batch)

    print("Batch completed!")

    # Wait before processing the next batch
    if end < len(all_chunks):
        print("Waiting 15 seconds...")
        time.sleep(15)


print("\nSUCCESS: All chunks stored in ChromaDB!")

# STEP 6: Display results
print("\n========== VECTOR DATABASE RESULTS ==========")

print("Total chunks processed:", len(all_chunks))

print("Database location: ./chroma_db")

print("Collection: nasa_mars_research")

print("\nSUCCESS: NASA documents stored in ChromaDB!")
