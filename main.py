
import os

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

DATA_PATH = "data/"
CHROMA_PATH = "chroma_local/"

# Free local embedding model
embedding_function = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Free local LLM
model = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)


# 1. Load PDF documents
def load_documents(data_path):
    loader = DirectoryLoader(
        data_path,
        glob="*.pdf",
        loader_cls=PyPDFLoader
    )
    return loader.load()


# 2. Split documents into chunks
def split_documents(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        add_start_index=True
    )

    return text_splitter.split_documents(documents)


# 3. Create vector database
def create_database(chunks):
    db = Chroma.from_documents(
        chunks,
        embedding_function,
        persist_directory=CHROMA_PATH
    )

    print(f"Saved {len(chunks)} chunks.")
    return db


# 4. Prompt template
PROMPT_TEMPLATE = """
Answer the question using only the context below.

Context:
{context}

Question:
{question}

If the answer is not present in the context,
say that you could not find the answer in the PDFs.

Give a clear and accurate explanation.
"""


# 5. Retrieve documents and generate answers
def answer_question(query_text, db):
    """Return {"answer": str, "sources": [{"file", "page"}]}."""

    results = db.similarity_search(query_text, k=3)

    if not results:
        return {"answer": "Unable to find relevant information.", "sources": []}

    context_text = "\n\n---\n\n".join(
        [doc.page_content for doc in results]
    )

    prompt_template = ChatPromptTemplate.from_template(
        PROMPT_TEMPLATE
    )

    prompt = prompt_template.format(
        context=context_text,
        question=query_text
    )

    response = model.invoke(prompt)

    sources = [
        {
            "file": os.path.basename(doc.metadata.get("source", "Unknown")),
            "page": doc.metadata.get("page", 0) + 1,
        }
        for doc in results
    ]

    return {"answer": response.content, "sources": sources}


def query_rag(query_text, db):

    result = answer_question(query_text, db)

    # Display retrieved sources
    print("\nSources:")

    for src in result["sources"]:
        print(f"{src['file']} | Page {src['page']}")

    return result["answer"]


# 6. Main function
def main():

    db = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embedding_function
    )

    # Create database if it is empty
    if not db.get(limit=1)["ids"]:

        documents = load_documents(DATA_PATH)

        if not documents:
            print("No PDFs found.")
            return

        chunks = split_documents(documents)

        if not chunks:
            print("No extractable text found.")
            return

        db.add_documents(chunks)

        print(f"Saved {len(chunks)} chunks.")

    else:
        print("Existing database loaded.")

    print("\nPDF Chat Assistant is ready!")
    print("Type 'exit' to quit.\n")

    while True:

        query_text = input("You: ").strip()

        if query_text.lower() in ["exit", "quit"]:
            break

        if not query_text:
            continue

        response = query_rag(query_text, db)

        print(f"\nAI: {response}\n")


if __name__ == "__main__":
    main()
