import streamlit as st
import numpy as np
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from transformers import pipeline
from langchain_core.documents import Document
import faiss

# --- Streamlit UI ---
st.title("📚 Smart Document Assistant")
st.write("Upload a PDF and chat with it!")

uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

if uploaded_file is not None:
    # Step 1: Load PDF
    reader = PdfReader(uploaded_file)
    text = "".join(page.extract_text() for page in reader.pages)

    # Step 2: Split text
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_text(text)
    docs = [Document(page_content=chunk) for chunk in chunks]

    # Step 3: Embeddings
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectors = embeddings.embed_documents([doc.page_content for doc in docs])
    vectors_np = np.array(vectors).astype("float32")

    # Step 4: FAISS index
    dimension = vectors_np.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(vectors_np)

    # Step 5: Retrieval function
    def retrieve(query, k=3):
        q_vector = np.array([embeddings.embed_query(query)]).astype("float32")
        D, I = index.search(q_vector, k)
        return [docs[i] for i in I[0]]

    # Step 6: Hugging Face LLM
    pipe = pipeline("text2text-generation", model="google/flan-t5-base")
    llm = HuggingFacePipeline(pipeline=pipe)

    # Chat interface
    query = st.text_input("Ask a question about your PDF:")
    if query:
        retrieved_docs = retrieve(query)
        context = "\n\n".join([d.page_content for d in retrieved_docs])
        prompt = f"Answer the question based on the context:\n\n{context}\n\nQuestion: {query}"
        answer = llm.invoke(prompt)
        st.markdown("### 📖 Answer")
        st.write(answer)
