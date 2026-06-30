import html
import polars as pl
import time
import sys
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document



from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from typing import List
import logging
import polars as pl
import os
import sys
import time


load_dotenv()

API_KEY = os.getenv("API_KEY")
BASE_URL = os.getenv("BASE_URL")
EMBEDDER_MODEL_NAME = os.getenv("EMBEDDER_MODEL_NAME")

BATCH_SIZE = 500
MAX_RETRIES = 3
RETRY_BACKOFF_FACTOR_SEC = 15

# System Logging Configuration
logging.basicConfig(
    filename="./logs/rag_audit.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)


def validate_environment() -> None:
    """Validates the presence of required environment variables."""
    if not API_KEY:
        logger.error("Missing required environment variable: OPENROUTER_API_KEY")
        sys.exit(1)


def extract_and_transform_data(file_path: str) -> List[Document]:
    """Loads data from a Parquet file, filters it, and transforms it into LangChain Documents.

    Args:
        file_path: Path to the source Parquet file.

    Returns:
        A list of LangChain Document objects ready for embedding.
    """
    logger.info("Extracting and filtering data from %s", file_path)
    
    try:
        df_all = pl.read_parquet(file_path)
    except Exception as e:
        logger.error("Failed to read Parquet file: %s", e)
        sys.exit(1)

    # Data Density Filter: Assures quality of texts going into the Vector Database
    df_filtered = df_all.filter(
        (pl.col("text").is_not_null()) & 
        (pl.col("text").str.len_chars() > 10) &
        (pl.col("User_id").is_not_null()) &
        (pl.col("authors").is_not_null())
    )

    logger.info("Total qualified documents for indexing: %d", df_filtered.shape[0])

    documents = []
    for row in df_filtered.iter_rows(named=True):
        # Document Enrichment: Injecting metadata directly into the context payload
        text_without_html_clauses = html.unescape(row["text"])
        enriched_content = f"Autor da Obra: {row['authors']}\nAvaliação do Leitor: {text_without_html_clauses}"
        
        doc = Document(
            page_content=enriched_content,
            metadata={
                "User_id": row["User_id"],
                "Title": row["Title"],
                "authors": row["authors"],
                "score": row["score"]
            }
        )
        documents.append(doc)

    return documents


def build_vector_index(documents: List[Document], output_path: str) -> None:
    """Builds a FAISS vector index using OpenAI embeddings and saves it to disk.

    Args:
        documents: List of LangChain Documents to index.
        output_path: Directory path to save the FAISS index binary.
    """
    logger.info("Initializing OpenAI Embeddings model...")
    embeddings = OpenAIEmbeddings(
        openai_api_key=API_KEY,
        openai_api_base=BASE_URL,
        model=EMBEDDER_MODEL_NAME,
        chunk_size=BATCH_SIZE
    )

    total_docs = len(documents)
    vector_store = None

    logger.info("Starting vectorization pipeline in batches of %d...", BATCH_SIZE)

    for i in range(0, total_docs, BATCH_SIZE):
        batch = documents[i:i + BATCH_SIZE]
        current_batch_end = min(i + BATCH_SIZE, total_docs)
        logger.info("Processing chunk %d to %d (out of %d)...", i, current_batch_end, total_docs)
        
        success = False
        for attempt in range(MAX_RETRIES):
            try:
                if vector_store is None:
                    vector_store = FAISS.from_documents(batch, embeddings)
                else:
                    vector_store.add_documents(batch)
                success = True
                break  
            except Exception as e:
                error_msg = str(e).lower()
                if "429" in error_msg or "rate_limit" in error_msg:
                    wait_time = (attempt + 1) * RETRY_BACKOFF_FACTOR_SEC
                    logger.warning(
                        "Rate limit hit (HTTP 429). Retrying in %d seconds (Attempt %d/%d)...", 
                        wait_time, attempt + 1, MAX_RETRIES
                    )
                    time.sleep(wait_time)
                else:
                    logger.error("Unexpected pipeline error during batch ingestion: %s", e)
                    sys.exit(1)
                    
        if not success:
            logger.error("Critical failure: Pipeline aborted due to consecutive Rate Limiting.")
            sys.exit(1)
            
        time.sleep(2)  # Throttle protection

    if vector_store:
        logger.info("Saving FAISS index binaries to %s...", output_path)
        vector_store.save_local(output_path)
        logger.info("Vector index successfully committed to disk.")


def main() -> None:
    """Main execution entrypoint."""
    validate_environment()
    
    input_file = "df_poc_dev_sample.parquet"
    output_dir = "faiss_index_poc_teste"
    
    documents = extract_and_transform_data(input_file)
    build_vector_index(documents, output_dir)


if __name__ == "__main__":
    main()