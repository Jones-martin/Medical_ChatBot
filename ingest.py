from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import FakeEmbeddings
from langchain_core.documents import Document


with open("data/medical_data.txt", "r", encoding="utf-8") as f:
    text = f.read()

docs = [Document(page_content=text)]

embeddings = FakeEmbeddings(size=384)

db = FAISS.from_documents(docs, embeddings)
db.save_local("vectorstore")

print("RAG knowledge indexed!")
