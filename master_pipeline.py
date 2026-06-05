import os
import argparse
import subprocess
from dotenv import load_dotenv

def main():
    parser = argparse.ArgumentParser(description="Master Pipeline: Orchestrating Sub-div, RAG-schema, and Embeddings")
    parser.add_argument("--problem-statement", "-p", required=True, help="Path to input markdown file containing problem statement")
    parser.add_argument("--schema-csv", "-s", required=True, help="Path to input schema CSV file")
    
    args = parser.parse_args()
    
    # Ensure root .env is loaded
    load_dotenv()
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Define script paths
    sub_div_script = os.path.join(base_dir, "sub-div", "pipeline.py")
    rag_schema_script = os.path.join(base_dir, "RAG-schema", "rag_schema.py")
    embeddings_script = os.path.join(base_dir, "embeddings-Rag", "gemini_pipeline.py")
    
    # Output paths
    sub_div_output = os.path.join(base_dir, "sub-div", "output")
    enriched_schema_output = os.path.join(base_dir, "RAG-schema", "enriched_schema_master.csv")
    
    # Step 1: Sub-div
    print("="*50)
    print("STEP 1: Sub-dividing Problem Statement")
    print("="*50)
    subprocess.run(["python", sub_div_script, "-i", args.problem_statement, "-o", sub_div_output], check=True)
    
    # Step 2: RAG Schema Enrichment
    print("\n" + "="*50)
    print("STEP 2: Enriching Schema with NLP (Gemini)")
    print("="*50)
    subprocess.run(["python", rag_schema_script, "-i", args.schema_csv, "-o", enriched_schema_output], check=True)
    
    # Step 3: Embeddings
    print("\n" + "="*50)
    print("STEP 3: Generating Embeddings for Enriched Schema & Sub-problems")
    print("="*50)
    subprocess.run(["python", embeddings_script, "-i", enriched_schema_output, "-j", sub_div_output], cwd=os.path.join(base_dir, "embeddings-Rag"), check=True)
    
    print("\n" + "="*50)
    print("Master Pipeline Completed Successfully!")
    print(f"-> Sub-problems JSONs saved in: {sub_div_output}")
    print(f"-> Enriched Schema saved to: {enriched_schema_output}")
    print(f"-> Embeddings DB created/updated at: {os.path.join(base_dir, 'embeddings-Rag', 'chroma_gemini_db')}")
    print("="*50)

if __name__ == "__main__":
    main()
