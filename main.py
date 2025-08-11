from pathlib import Path
import logging
from langchain_community.document_loaders import ObsidianLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain.prompts import PromptTemplate, ChatPromptTemplate
from langchain.retrievers import MultiQueryRetriever
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
import ollama
import re
from PIL import Image
import pytesseract


# set up logging
logging.basicConfig(level=logging.INFO)

# Constants
DATA_DIR = Path("test_vault")
MODEL_NAME = "gemma3:4b"
EMBEDDING_MODEL = "nomic-embed-text"
VECTOR_STORE_NAME = "obsidian_rag"

# Load documents from the specified directory


def ingest_markdown(data_dir: Path):
    """Load markdown files from the specified directory."""
    if not Path(data_dir).exists():
        logging.error(f"Data directory {data_dir} does not exist.")
        return None

    else:
        logging.info(f"Loading documents from {data_dir}")
        loader = ObsidianLoader(data_dir)
        documents = loader.load()
        logging.info(f"Loaded {len(documents)} documents.")

    all_img_links = []
    for doc in documents:
        img_links = re.findall(r'!\[\[(.*?)\]\]', doc.page_content)
        all_img_links.extend(img_links)

    ocr_texts = []

    for img_link in all_img_links:
        img_path = Path(data_dir) / img_link
        if img_path.exists():
            try:
                img_text = pytesseract.image_to_string(Image.open(img_path))
                if img_text.strip():
                    ocr_texts.append(
                        f"[Image '{img_link}' text: {img_text.strip()}]")
            except Exception as e:
                logging.error(f"Error processing image {img_link}: {e}")

    for doc in documents:
        if ocr_texts:
            doc.page_content += "\n".join(ocr_texts)
            # doc.metadata["images"] = all_img_links

    return documents


# Split documents into chunks
def split_documents(documents):
    """Split documents into smaller chunks."""
    if not documents:
        logging.warning("No documents to split.")
        return None

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    logging.info(f"Split documents into {len(chunks)} chunks.")
    return chunks

# Create a vector store


def create_vector_store(chunks):
    """Create vector store from document chunks."""

    # Pull embedding model if not already available
    # ollama.pull(EMBEDDING_MODEL)

    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=OllamaEmbeddings(model=EMBEDDING_MODEL),
        persist_directory=VECTOR_STORE_NAME
    )

    logging.info(f"Vector store created with {len(chunks)} chunks.")
    return vector_db

# create Retriever


def create_retriever(vector_db, llm):
    """Create a multi query retriever."""

    QUERY_PROMPT = PromptTemplate(input_variables=["query"],
                                  template="""You are an AI language model assistant. Your task is to generate five
different versions of the given user question to retrieve relevant documents from
a vector database. By generating multiple perspectives on the user question, your
goal is to help the user overcome some of the limitations of the distance-based
similarity search. Provide these alternative questions separated by newlines.
Original question: {question}""",
                                  )

    retriever = MultiQueryRetriever.from_llm(
        vector_db.as_retriever(), llm=llm, prompt=QUERY_PROMPT)

    logging.info("Retriever created with multi-query capabilities.")
    return retriever

# create chain


def create_chain(retriever, llm):
    """Create chain that uses the retriever and LLM."""
    # RAG Prompt template
    template = """Answer the question based on the provided context: {context}
    Question: {question}"""

    prompt = ChatPromptTemplate.from_template(template)

    chain = ({"context": retriever, "question": RunnablePassthrough()}
             | prompt | llm | StrOutputParser())

    logging.info("Chain created with retriever and LLM.")
    return chain


# Main function to run the ingestion and splitting
def main():
    """Load and split markdown documents."""
    data = ingest_markdown(DATA_DIR)
    if data is None:
        logging.error("No data loaded. Exiting.")
        return

    # Split the loaded documents
    chunks = split_documents(data)

    # create vector store
    vector_db = create_vector_store(chunks)

    # initialize LLM
    llm = ChatOllama(model=MODEL_NAME)

    # create retriever
    retriever = create_retriever(vector_db, llm)

    # create chain
    chain = create_chain(retriever, llm)

    logging.info("Pipeline created successfully.")

    # Define the question
    question = "How does sharing of data happens in multiprocessing?"

    # Get the response
    response = chain.invoke(input=question)
    print(f"Response: {response}")


if __name__ == "__main__":
    main()
    logging.info("Script executed successfully.")
