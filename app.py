import os
import io
import base64
import fitz  # PyMuPDF
import numpy as np
import torch
from PIL import Image
import streamlit as st
from dotenv import load_dotenv

# LangChain for document splitting and FAISS vectorstore
from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

# HuggingFace CLIP
from transformers import CLIPProcessor, CLIPModel

# Gemini
import google.generativeai as genai
from google.generativeai.types import GenerationConfig

# ---------------------------
# Load Environment
# ---------------------------
load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# ---------------------------
# Initialize CLIP Model
# ---------------------------
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
clip_model.eval()

# Detect device (GPU if available)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
clip_model.to(device)

# ---------------------------
# Storage
# ---------------------------
all_docs = []
all_embeddings = []
image_data_store = {}
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)

# ---------------------------
# Embedding Functions
# ---------------------------
def embed_image(image_data):
    if isinstance(image_data, str):
        image = Image.open(image_data).convert("RGB")
    else:
        image = image_data

    inputs = clip_processor(images=image, return_tensors="pt")
    # Move to device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        features = clip_model.get_image_features(**inputs)
        features = features / features.norm(dim=-1, keepdim=True)
        return features.squeeze().cpu().numpy()

def embed_text(text):
    inputs = clip_processor(
        text=text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=77
    )

    # Move tensors to same device and dtype
    inputs = {
        k: v.to(device, dtype=torch.long) if v.dtype in (torch.int32, torch.int64) else v.to(device)
        for k, v in inputs.items()
    }

    with torch.no_grad():
        features = clip_model.get_text_features(**inputs)
        features = features / features.norm(dim=-1, keepdim=True)
        return features.squeeze().cpu().numpy()

# ---------------------------
# PDF Processing
# ---------------------------
def process_pdf(pdf_file):
    global all_docs, all_embeddings, image_data_store
    all_docs, all_embeddings, image_data_store = [], [], {}

    doc = fitz.open(stream=pdf_file.read(), filetype="pdf")
    for i, page in enumerate(doc):
        text = page.get_text()
        if text.strip():
            temp_doc = Document(page_content=text, metadata={"page": i, "type": "text"})
            text_chunks = splitter.split_documents([temp_doc])
            for chunk in text_chunks:
                emb = embed_text(chunk.page_content)
                all_embeddings.append(emb)
                all_docs.append(chunk)

        for img_index, img in enumerate(page.get_images(full=True)):
            try:
                xref = img[0]
                base_image = doc.extract_image(xref)
                image_bytes = base_image["image"]
                pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

                image_id = f"page_{i}_img_{img_index}"
                buffered = io.BytesIO()
                pil_image.save(buffered, format="PNG")
                img_base64 = base64.b64encode(buffered.getvalue()).decode()
                image_data_store[image_id] = img_base64

                emb = embed_image(pil_image)
                all_embeddings.append(emb)

                image_doc = Document(
                    page_content=f"[Image: {image_id}]",
                    metadata={"page": i, "type": "image", "image_id": image_id}
                )
                all_docs.append(image_doc)

            except Exception as e:
                print(f"Error processing image {img_index} on page {i}: {e}")
                continue

    doc.close()
    embeddings_array = np.array(all_embeddings)
    vector_store = FAISS.from_embeddings(
        text_embeddings=[(doc.page_content, emb) for doc, emb in zip(all_docs, embeddings_array)],
        embedding=None,
        metadatas=[doc.metadata for doc in all_docs]
    )
    return vector_store

# ---------------------------
# Retrieval
# ---------------------------
def retrieve_multimodal(query, vector_store, k=5):
    query_embedding = embed_text(query)
    results = vector_store.similarity_search_by_vector(query_embedding, k=k)
    return results

# ---------------------------
# Gemini-based Message Constructor
# ---------------------------
def create_multimodal_message(query, retrieved_docs):
    prompt_parts = [f"Question: {query}", "\nContext:\n"]

    for doc in retrieved_docs:
        if doc.metadata.get("type") == "text":
            prompt_parts.append(f"[Page {doc.metadata['page']}]: {doc.page_content}")
        elif doc.metadata.get("type") == "image":
            prompt_parts.append(f"[Image on page {doc.metadata['page']}]")

    prompt_parts.append("\nPlease answer based on the provided text and images.")
    return "\n\n".join(prompt_parts)

# ---------------------------
# Main App (Streamlit with Gemini)
# ---------------------------
st.set_page_config(page_title="📑 RAG App with Gemini", layout="wide")
st.title("📑 Advanced RAG - myOnsite Healthcare")

uploaded_pdf = st.file_uploader("Upload a PDF", type=["pdf"])
if uploaded_pdf:
    st.success("✅ PDF uploaded! Processing...")
    vector_store = process_pdf(uploaded_pdf)

    # Initialize Gemini model
    model = genai.GenerativeModel("gemini-2.0-flash")  # or "gemini-2.0-pro" if you need higher quality

    query = st.text_input("Ask a question about the document:")
    if st.button("Get Answer") and query:
        with st.spinner("Retrieving and generating answer..."):
            context_docs = retrieve_multimodal(query, vector_store)
            prompt = create_multimodal_message(query, context_docs)

            # Send request to Gemini
            response = model.generate_content(prompt)

            # Show retrieved context
            st.subheader("🔍 Retrieved Context")
            for doc in context_docs:
                if doc.metadata["type"] == "text":
                    st.write(f"📄 Page {doc.metadata['page']}: {doc.page_content[:300]}...")
                else:
                    st.write(f"🖼️ Image from Page {doc.metadata['page']}")
                    img_base64 = image_data_store.get(doc.metadata["image_id"])
                    if img_base64:
                        st.image(base64.b64decode(img_base64))

            # Show Gemini's answer
            st.subheader("💡 Answer from Gemini")
            st.write(response.text)
