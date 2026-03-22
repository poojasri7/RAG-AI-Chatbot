import os
import csv
from typing import List

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate


RAG_PROMPT = PromptTemplate(
    input_variables=["context", "chat_history", "question"],
    template="""You are a knowledgeable research assistant specializing in machine learning and AI.
Use the retrieved research context below to answer the user's question accurately and concisely.

Guidelines:
- Ground every claim in the provided context
- Cite paper titles and authors when referencing specific findings
- If the context is insufficient to answer confidently, say so explicitly
- For follow-up questions, use chat history to maintain coherence

Retrieved Context:
{context}

Chat History:
{chat_history}

Question: {question}

Answer:"""
)


def load_csv_as_documents(csv_path: str) -> List[Document]:
    documents = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            content = (
                f"Title: {row['title']}\n"
                f"Authors: {row['authors']} ({row['year']})\n"
                f"Category: {row['category']}\n\n"
                f"{row['abstract']}"
            )
            doc = Document(
                page_content=content,
                metadata={
                    "paper_id": row["id"],
                    "title": row["title"],
                    "authors": row["authors"],
                    "year": int(row["year"]),
                    "category": row["category"],
                    "source": csv_path,
                },
            )
            documents.append(doc)
    print(f"Loaded {len(documents)} papers from {csv_path}")
    return documents


def chunk_documents(documents: List[Document], chunk_size: int = 600, chunk_overlap: int = 100) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks.")
    return chunks


def build_vector_store(
    chunks: List[Document],
    openai_api_key: str,
    persist_dir: str = "./chroma_db",
    collection_name: str = "ml_papers",
) -> Chroma:
    embeddings = OpenAIEmbeddings(openai_api_key=openai_api_key, model="text-embedding-3-small")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir,
        collection_name=collection_name,
    )
    print(f"Vector store saved to '{persist_dir}'")
    return vector_store


def load_vector_store(
    openai_api_key: str,
    persist_dir: str = "./chroma_db",
    collection_name: str = "ml_papers",
) -> Chroma:
    embeddings = OpenAIEmbeddings(openai_api_key=openai_api_key, model="text-embedding-3-small")
    vector_store = Chroma(
        persist_directory=persist_dir,
        embedding_function=embeddings,
        collection_name=collection_name,
    )
    print(f"Loaded vector store from '{persist_dir}'")
    return vector_store


def build_qa_chain(
    vector_store: Chroma,
    openai_api_key: str,
    model: str = "gpt-3.5-turbo",
    k: int = 5,
) -> ConversationalRetrievalChain:
    llm = ChatOpenAI(model_name=model, temperature=0.1, openai_api_key=openai_api_key)

    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": k, "fetch_k": k * 2},
    )

    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer",
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=True,
        combine_docs_chain_kwargs={"prompt": RAG_PROMPT},
        output_key="answer",
    )
    return chain


def query_chain(chain: ConversationalRetrievalChain, question: str) -> dict:
    result = chain.invoke({"question": question})
    answer = result["answer"]

    seen_titles = set()
    sources = []
    for doc in result.get("source_documents", []):
        title = doc.metadata.get("title", "Unknown")
        if title not in seen_titles:
            seen_titles.add(title)
            sources.append({
                "title": title,
                "authors": doc.metadata.get("authors", ""),
                "year": doc.metadata.get("year", ""),
                "category": doc.metadata.get("category", ""),
                "snippet": doc.page_content[:220].strip(),
            })
    return {"answer": answer, "sources": sources}
