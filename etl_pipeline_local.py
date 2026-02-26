import os
import glob
from datetime import datetime
import pandas as pd
import pdfplumber
from sentence_transformers import SentenceTransformer
import psycopg2
from psycopg2.extras import execute_values

# S3 mock directory
S3_MOCK_DIR = "s3_data"
DB_PARAMS = {
    "dbname": "rag_db",
    "user": "rag_user",
    "password": "rag_password",
    "host": "localhost",
    "port": "5432"
}

# --- EXTRACT PHASE ---
def extract_text_from_pdf(filepath):
    text = ""
    try:
        with pdfplumber.open(filepath) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    except Exception as e:
        print(f"Error reading PDF {filepath}: {e}")
    return text

def extract_text_from_md(filepath):
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        print(f"Error reading MD {filepath}: {e}")
        return ""

# --- TRANSFORM PHASE ---
def chunk_text(text, chunk_size=300, overlap=50):
    """Splits text into overlapping chunks of rough word counts."""
    if not text:
        return []
    words = text.split()
    chunks = []
    for i in range(0, max(1, len(words)), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks

# --- LOAD PHASE ---
def insert_into_postgres(df):
    """Inserts metadata into documents table and chunks into document_chunks using psycopg2."""
    records = df.to_dict('records')
    
    conn = None
    try:
        conn = psycopg2.connect(**DB_PARAMS)
        cur = conn.cursor()
        
        document_insert_sql = """
            INSERT INTO documents (filename, file_type, file_size, timestamp)
            VALUES %s RETURNING id, filename;
        """
        
        chunk_insert_sql = """
            INSERT INTO document_chunks (document_id, chunk_text, embedding)
            VALUES %s;
        """
        
        # Prepare document records
        documents = {}
        for record in records:
            filename = record['filename']
            if filename not in documents:
                documents[filename] = {
                    'filename': filename,
                    'file_type': record['file_type'],
                    'file_size': record['file_size'],
                    'timestamp': record['timestamp'],
                    'chunks': []
                }
            documents[filename]['chunks'].append({
                'chunk_text': record['chunk_text'],
                'embedding': record['embedding']
            })
            
        doc_values = [(d['filename'], d['file_type'], d['file_size'], d['timestamp']) for d in documents.values()]
        inserted_docs = execute_values(cur, document_insert_sql, doc_values, fetch=True)
        
        filename_to_id = {row[1]: row[0] for row in inserted_docs}
        
        chunk_values = []
        for d in documents.values():
            doc_id = filename_to_id.get(d['filename'])
            if doc_id is not None:
                for chunk in d['chunks']:
                    chunk_values.append((doc_id, chunk['chunk_text'], chunk['embedding']))
                
        execute_values(cur, chunk_insert_sql, chunk_values)
        
        conn.commit()
        print(f"Successfully loaded {len(documents)} documents and {len(chunk_values)} chunks to PostgreSQL.")
        
    except Exception as e:
        print(f"PostgreSQL Load Error: {e}")
        if conn:
            conn.rollback()
    finally:
        if conn:
            cur.close()
            conn.close()

def main():
    print("Starting ETL Pipeline (Local Python Mode)...")
    
    data = []
    print("Extracting documents from mock S3...")
    for filepath in glob.glob(f"{S3_MOCK_DIR}/*.*"):
        filename = os.path.basename(filepath)
        file_size = os.path.getsize(filepath)
        file_type = filename.split('.')[-1].lower()
        
        content = ""
        if file_type == 'pdf':
            content = extract_text_from_pdf(filepath)
        elif file_type == 'md':
            content = extract_text_from_md(filepath)
        else:
            continue
            
        chunks = chunk_text(content)
        for chunk in chunks:
            data.append({
                "filename": filename,
                "file_type": file_type,
                "file_size": file_size,
                "chunk_text": chunk,
                "timestamp": datetime.now()
            })
            
    df = pd.DataFrame(data)
    if df.empty:
         print("No documents found. Exiting.")
         return
         
    print("Generating sentence embeddings...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(df['chunk_text'].tolist(), show_progress_bar=False)
    
    # Format for pgvector
    df['embedding'] = [f"[{','.join(map(str, emb))}]" for emb in embeddings]
    
    print("Loading data into PostgreSQL...")
    insert_into_postgres(df)
    
    print("ETL Pipeline completed successfully.")

if __name__ == "__main__":
    main()
