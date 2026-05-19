## Clinical Document RAG Pipeline

A local Retrieval-Augmented Generation (RAG) pipeline designed for parsing, vectorizing, and querying Medical Clinical Research Organization (CRO) documents.

### Usage

1. Vectorize the document (page wise) & retreival using cosine similarity.
```
python .\paged_rag_pipeline.py -q "list of abbreviations"  -i "../data/SAP_005_gemma.json" -o "../data/SAP_005_embeddings_gemma.json"
```
2. Generating LLM response to the query based on retrieved pages. 
```
 python .\llm_generation.py -q "list of abbreviations" 
```

Vectorized the document with text chunks (To debug).
```
python .\chunked_rag_pipeline.py build --pdf ../data/SAP_005.pdf --output ../data/vector_db_gemma.json     

python .\chunked_rag_pipeline.py query --db ../data/vector_db_gemma.json --query "List of abbreviations" --top-k 3     
```

