from flask import Flask, request, jsonify, send_file
import os
import fitz  # PyMuPDF
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.llms import OpenAI
from langchain.chains import RetrievalQA
from langchain.docstore.document import Document
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Setup embedding model and vector store path
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
VECTORSTORE_DIR = "vectorstore"

def extract_text_from_pdf(file):
    doc = fitz.open(stream=file.read(), filetype="pdf")
    return "".join([page.get_text() for page in doc])

def create_or_load_vectorstore(text):
    # Split text
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    docs = [Document(page_content=chunk) for chunk in text_splitter.split_text(text)]

    # Load or create vectorstore
    if os.path.exists(VECTORSTORE_DIR):
        db = FAISS.load_local(VECTORSTORE_DIR, embedding_model, allow_dangerous_deserialization=True)
        db.add_documents(docs)
    else:
        db = FAISS.from_documents(docs, embedding_model)
        db.save_local(VECTORSTORE_DIR)

    return db

@app.route("/")
def index():
    return send_file("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    try:
        file = request.files.get("file")
        question = request.form.get("question")

        if not question:
            return jsonify({"error": "Question is required"}), 400

        if file:
            if file.filename.endswith(".pdf"):
                content = extract_text_from_pdf(file)
            else:
                content = file.read().decode("utf-8")
        else:
            return jsonify({"error": "File is required"}), 400

        # Create or load vector store
        vectorstore = create_or_load_vectorstore(content)

        # Setup LLM and RAG chain
        retriever = vectorstore.as_retriever()
        qa_chain = RetrievalQA.from_chain_type(
            llm=OpenAI(model_name="gpt-3.5-turbo", temperature=0), 
            retriever=retriever
        )

        answer = qa_chain.run(question)
        return jsonify({"answer": answer})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)
