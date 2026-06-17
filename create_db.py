from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import os

documents = []

pdf_folder = "documents"

for file in os.listdir(pdf_folder):

    if file.endswith(".pdf"):

        loader = PyPDFLoader(
            os.path.join(pdf_folder, file)
        )

        documents.extend(
            loader.load()
        )

print(
    f"Loaded {len(documents)} pages"
)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

docs = splitter.split_documents(
    documents
)

print(
    f"Created {len(docs)} chunks"
)

embedding = HuggingFaceEmbeddings(
    model_name=
    "sentence-transformers/all-MiniLM-L6-v2"
)

db = FAISS.from_documents(
    docs,
    embedding
)

db.save_local(
    "vectorstore"
)

print(
    "Vector Database Created"
)