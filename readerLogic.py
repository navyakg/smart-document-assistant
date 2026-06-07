import numpy as np
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
import faiss
from langchain_core.documents import Document
from transformers import pipeline

# Step 1: Load PDF
reader=PdfReader("C:/Users/Navya/iso27001.pdf")
text=""
for page in reader.pages:
    text+=page.extract_text()

print(text[:500])

# Step 2: Split text
splitter=RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks=splitter.split_text(text)
print(f"After chunking: {len(chunks)} document(s)")

# Step 3: Wrap into Documents
docs = [Document(page_content=chunk) for chunk in chunks]
print(type(docs[0]))
print(docs[0])

# Step 4: Generate embeddings (returns list of lists)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectors = embeddings.embed_documents([doc.page_content for doc in docs])

# Convert to NumPy array
vectors_np = np.array(vectors).astype("float32")

# Step 5: FAISS index
dimension = vectors_np.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(vectors_np)

# Step 6: Retrieval function
def retrieve(query, k=3):
    q_vector = np.array([embeddings.embed_query(query)]).astype("float32")
    D, I = index.search(q_vector, k)
    return [docs[i] for i in I[0]]

# Step 7: Hugging Face LLM
pipe = pipeline("text2text-generation", model="google/flan-t5-base")
llm = HuggingFacePipeline(pipeline=pipe)

def ask(query):
    retrieved_docs = retrieve(query)
    context = "\n\n".join([d.page_content for d in retrieved_docs])
    prompt = f"Answer the question based on the context:\n\n{context}\n\nQuestion: {query}"
    return llm.invoke(prompt)

# Example
print(ask("Summarize chapter 2 in 50 words"))
