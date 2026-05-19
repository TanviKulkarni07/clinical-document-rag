import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from paged_rag_pipeline import retrieve_relevant_context


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description= "Retrieve the most relevant page(s) from the vectorized JSON document"
        " and generate an LLM response based on the retrieved content. " \
        "This script demonstrates how to integrate a local LLM for generation in a RAG pipeline."
    )

    parser.add_argument(
        "--vector_db_path",
        "-i",
        default="../data/SAP_005_embeddings_gemma.json",
        help="Path to the vectorized JSON document.",
    )

    parser.add_argument(
        "--query",
        "-q",
        required=True,
        help="The user query to search for in the document embeddings.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of top matching pages to return.",
    )

    return parser.parse_args()

def generate_rag_response(query, retrieved_chunks):
    """Takes retrieved text chunks, formats a prompt, and generates an LLM response."""
    
    print("\n[*] Loading Local LLM for Generation...")
    # Using Microsoft's Phi-3-mini because it is small, fast, and highly capable
    # For production CRO, you might swap this for 'meta-llama/Meta-Llama-3-8B-Instruct'
    model_id = "microsoft/Phi-3-mini-4k-instruct"
    
    # Load tokenizer and model onto the GPU (cuda)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, 
        dtype=torch.float16, 
        device_map="auto" # Automatically uses your GPU
    )
    
    print("[*] Assembling context and prompting the LLM...")
    
    # 1. Stitch the retrieved chunks together into a single string
    context_text = ""
    for idx, chunk in enumerate(retrieved_chunks):
        context_text += f"--- Section {idx + 1} (Page {chunk['page_number']}) ---\n"
        context_text += chunk['content'] + "\n\n"
        
    # 2. Build the strict prompt template
    prompt = f"""You are a strict clinical data assistant. Answer the user's question using ONLY the provided text from the clinical trial document below.
    If the provided text does not contain the answer, output exactly: "Information not found in the retrieved document sections." Do not guess or use outside knowledge.
    
    --- RETRIEVED DOCUMENT SECTIONS ---
    {context_text}
    
    --- USER QUESTION ---
    {query}
    
    Answer:"""

    # 3. Tokenize the prompt and send it to the GPU
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    
    # 4. Generate the response
    # We set temperature=0.1 to make the LLM deterministic and factual
    outputs = model.generate(
        **inputs,
        max_new_tokens=300,       # Max length of the generated answer
        temperature=0.1,          # Low temperature = no hallucinations
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )
    
    # 5. Decode the output back into human-readable text
    # We slice [inputs.input_ids.shape[1]:] to remove the prompt from the final printed output
    generated_text = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    
    print("\n" + "="*50)
    print("🤖 LLM GENERATED RESPONSE:")
    print("="*50)
    print(generated_text.strip())
    print("="*50)

def main() -> int:
    args = parse_args()
    matches = retrieve_relevant_context(args.query, args.vector_db_path, top_k=args.top_k)
    # 
    # 2. Pass those matches directly into the LLM function
    generate_rag_response(args.query, matches)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())