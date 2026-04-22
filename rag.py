import os
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import torch

model_name = "mistralai/Mistral-7B-Instruct-v0.2"

tokenizer = AutoTokenizer.from_pretrained(model_name)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4"
)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True
)


def query_llm(prompt):
    formatted_prompt = f"<s>[INST] {prompt} [/INST]"

    inputs = tokenizer(
        formatted_prompt,
        return_tensors="pt",
        truncation=True,
        max_length=2048
    ).to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=120,
        do_sample=True,
        temperature=0.3,
        top_p=0.9,
        repetition_penalty=1.1
    )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)


    
    response = response.split("[/INST]")[-1].strip()

    return response

loader = PyMuPDFLoader("sample.pdf")
documents = loader.load()
print(f"Loaded {len(documents)} pages")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
texts = text_splitter.split_documents(documents)
print(f"Created {len(texts)} chunks")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = FAISS.from_documents(texts, embeddings)
print("Vector database created")
print("\nRAG system ready!\n")

while True:
    query = input("Ask a question (or type 'exit'): ")
    if query.lower() == "exit":
        break
    docs = db.similarity_search(query, k=5)
    context = "\n\n".join([
    f"Source {i+1}:\n{doc.page_content[:500]}"
    for i, doc in enumerate(docs)
])

    prompt = f"""
You are a professional financial analyst.

TASK:
Evaluate the company's condition and give a clear judgment.

RULES:
- Answer in MAXIMUM 3 sentences
- Clearly say if the company looks STRONG, MODERATE, or RISKY
- Explain WHY briefly using financial or risk insights
- If unclear, say "Not clearly specified"
- Use ONLY the given context

Context:
{context}

Question: {query}

Final Answer:
"""
    try:
        answer = query_llm(prompt)
        print("\nAnswer:", answer.strip(), "\n")
    except Exception as e:
        print("\nError:", e)
