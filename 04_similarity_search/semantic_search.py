import os
import argparse
import chromadb
from chromadb.utils import embedding_functions

def run_similarity_search(db_directory, schema_collection_name, subproblems_collection_name, output_file, top_k=3):
    print(f"[*] Connecting to Vector Database at {db_directory}")
    
    # Connect to ChromaDB
    chroma_client = chromadb.PersistentClient(path=db_directory)
    
    # Initialize the same local embedding function used in Step 3
    sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    
    # Load collections
    try:
        schema_col = chroma_client.get_collection(name=schema_collection_name, embedding_function=sentence_transformer_ef)
        subprobs_col = chroma_client.get_collection(name=subproblems_collection_name, embedding_function=sentence_transformer_ef)
    except ValueError as e:
        print(f"[!] Error loading collections: {e}")
        print("Please ensure Step 3 (Vectorization) has completed successfully and populated the database.")
        return

    print("[*] Loading sub-problems from the database...")
    # Fetch all sub-problems including their mathematical embeddings
    subprobs_data = subprobs_col.get(include=["embeddings", "documents"])
    
    subprob_ids = subprobs_data.get("ids", [])
    subprob_docs = subprobs_data.get("documents", [])
    subprob_embeddings = subprobs_data.get("embeddings", [])
    
    if not subprob_ids:
        print("[!] No sub-problems found in the collection. Have you ingested them yet?")
        return
        
    print(f"[*] Found {len(subprob_ids)} sub-problems. Running Cosine Similarity search against enriched schema components...\n")
    
    # We query the schema collection using the exact mathematical embeddings of the sub-problems
    results = schema_col.query(
        query_embeddings=subprob_embeddings,
        n_results=top_k
    )
    
    # Prepare the markdown report
    report_lines = [
        "# RAG Similarity Search Results",
        "This report maps each sub-problem to the most relevant database schema components based on semantic similarity.",
        ""
    ]
    
    for i, sp_id in enumerate(subprob_ids):
        sp_text = subprob_docs[i]
        report_lines.append(f"## Sub-Problem: {sp_id}")
        report_lines.append(f"**Statement:**\n{sp_text}\n")
        report_lines.append("### Top Matching Schema Components:")
        
        # Results contain lists of lists because we passed multiple query texts
        match_ids = results['ids'][i]
        match_docs = results['documents'][i]
        match_distances = results['distances'][i] # Lower distance = higher similarity
        
        for j in range(len(match_ids)):
            report_lines.append(f"**Match {j+1}:** (ID: `{match_ids[j]}`) - Distance: {match_distances[j]:.4f}")
            report_lines.append("```text")
            report_lines.append(match_docs[j])
            report_lines.append("```\n")
            
        report_lines.append("---\n")
        
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
        
    print(f"[SUCCESS] Similarity search complete! Report saved to: {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run cosine similarity search between sub-problems and schema components")
    parser.add_argument("-d", "--db-dir", required=True, help="Path to the ChromaDB directory")
    parser.add_argument("-o", "--output", default="similarity_report.md", help="Path to save the markdown report")
    parser.add_argument("-k", "--top-k", type=int, default=3, help="Number of top schema matches to retrieve per sub-problem")
    
    args = parser.parse_args()
    
    SCHEMA_COLLECTION = "gemini_schema_collection"
    SUBPROBLEMS_COLLECTION = "gemini_subproblems_collection"
    
    run_similarity_search(args.db_dir, SCHEMA_COLLECTION, SUBPROBLEMS_COLLECTION, args.output, args.top_k)
