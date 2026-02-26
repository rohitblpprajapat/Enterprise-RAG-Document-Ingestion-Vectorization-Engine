# Enterprise RAG Document Ingestion & Vectorization ETL Pipeline

This project demonstrates a scalable backend for a Retrieval-Augmented Generation (RAG) system. It features an ETL pipeline constructed using PySpark to read raw documents from a mocked data lake (S3), extract and chunk the text, generate semantic vector embeddings via Hugging Face sentence transformers in a distributed Pandas UDF, and bulk-load the results into a PostgreSQL database with the `pgvector` extension.

## Architecture

1. **Extract**: Simulates an Amazon S3 datalake. Supported file formats include MD (markdown) and PDF. `pdfplumber` extracts content natively.
2. **Transform (PySpark & Pandas UDF)**: 
   - Uses PySpark for distributed text chunking processing. 
   - A PySpark `@pandas_udf` wraps the Hugging Face `all-MiniLM-L6-v2` transformer. This allows Spark to serialize batches of strings over Apache Arrow to Python workers where vector embeddings (size 384) are highly efficiently generated.
3. **Load (PostgreSQL & pgvector)**: Uses psycopg2's `execute_values` for rapid bulk insertion. A two-table schema establishes a 1-to-many relationship between `documents` and `document_chunks`.
4. **Verification**: Queries `postgres` using vector operators like cosine similarity (`<=>`) to search embedded vectors.

## Installation and Execution

### 1. Requirements

Ensure you have Python 3.9+, Docker, and Docker Compose installed.

### 2. Start PostgreSQL with pgvector

Launch the vector database:
```bash
docker-compose up -d
```
*Note: This utilizes `pgvector/pgvector:16` image and seeds the tables via `init_db.sql` automatically.*

### 3. Setup Python Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

Install pip dependencies:
```bash
pip install -r requirements.txt
```

### 4. Run the ETL Pipeline

This command initiates PySpark, loads from `s3_data/`, chunks files, executes the distributed Pandas UDF to generate embeddings, and loads into PostgreSQL.

```bash
python etl_pipeline.py
```

### 5. Verify via Semantic Search

Execute a sample cosine distance search ("What is Apache Spark?"):

```bash
python search_query.py
```
