import psycopg2
from sentence_transformers import SentenceTransformer

DB_PARAMS = {
    "dbname": "rag_db",
    "user": "rag_user",
    "password": "rag_password",
    "host": "localhost",
    "port": "5432"
}

def main():
    query = "What is Apache Spark?"
    print(f"Querying for: '{query}'")
    
    # 1. Generate embedding for the search query
    model = SentenceTransformer('all-MiniLM-L6-v2')
    query_embedding = model.encode(query, show_progress_bar=False)
    
    # Format as string for pgvector: "[0.1, 0.2, ...]"
    query_vector_str = "[" + ",".join(map(str, query_embedding)) + "]"
    
    # 2. Connect to PostgreSQL and perform vector similarity search
    conn = None
    try:
        conn = psycopg2.connect(**DB_PARAMS)
        cur = conn.cursor()
        
        # Utilizing Cosine Distance operator (<=>) provided by pgvector
        search_sql = """
            SELECT d.filename, c.chunk_text, c.embedding <=> %s::vector AS distance
            FROM document_chunks c
            JOIN documents d ON c.document_id = d.id
            ORDER BY distance ASC
            LIMIT 3;
        """
        
        cur.execute(search_sql, (query_vector_str,))
        results = cur.fetchall()
        
        print("\n--- Top Search Results ---")
        for i, row in enumerate(results):
            filename, chunk_text, distance = row
            print(f"\nResult {i+1} (Cosine Distance: {distance:.4f}) from {filename}:")
            print("-" * 40)
            print(chunk_text)
            print("-" * 40)
            
    except Exception as e:
        print(f"Database error: {e}")
    finally:
        if conn:
            cur.close()
            conn.close()

if __name__ == "__main__":
    main()
