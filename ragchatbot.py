import os
import streamlit as st
import pdfplumber

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

# ✅ Load API Key securely
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    st.error("⚠️ OPENAI_API_KEY not found. Please set it in environment variables.")
    st.stop()

st.header("📄 My First Chatbot")

with st.sidebar:
    st.title("Your Documents")
    file = st.file_uploader("Upload a PDF file and start asking questions", type=["pdf"])

if file is not None:
    # 🔹 Extract text from PDF
    with pdfplumber.open(file) as pdf:
        text = ""
        for page in pdf.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted + "\n"

    # 🔹 Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", " ", ""],
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = text_splitter.split_text(text)

    # 🔹 Create embeddings
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=OPENAI_API_KEY
    )

    # 🔹 Store in FAISS vector DB
    vector_store = FAISS.from_texts(chunks, embeddings)

    # 🔹 Retriever
    retriever = vector_store.as_retriever(
        search_kwargs={"k": 4},
        search_type="mmr"
    )

    # 🔹 User input
    user_question = st.text_input("Type your question here")

    # 🔹 Format docs
    def format_docs(docs):
        return "\n\n".join([doc.page_content for doc in docs])

    # 🔹 LLM
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.3,
        max_tokens=1000,
        openai_api_key=OPENAI_API_KEY
    )

    # 🔹 Prompt
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a helpful assistant answering questions about a PDF document.\n\n"
         "Guidelines:\n"
         "1. Provide complete, well-explained answers using the context below.\n"
         "2. Include relevant details and explanations.\n"
         "3. Use only the provided context.\n"
         "4. If not found, say politely.\n\n"
         "Context:\n{context}"),
        ("human", "{question}")
    ])

    # 🔹 Chain
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # 🔹 Response
    if user_question:
        with st.spinner("Thinking... 🤔"):
            response = chain.invoke(user_question)
            st.write(response)