import argparse
import os

from src.rag_pipeline import (
    load_csv_as_documents,
    chunk_documents,
    build_vector_store,
    load_vector_store,
    build_qa_chain,
    query_chain,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="./data/ml_papers.csv")
    parser.add_argument("--chroma_dir", default="./chroma_db")
    parser.add_argument("--load_index", action="store_true")
    parser.add_argument("--api_key", default=os.getenv("OPENAI_API_KEY"))
    parser.add_argument("--model", default="gpt-3.5-turbo")
    args = parser.parse_args()

    if not args.api_key:
        print("Error: set OPENAI_API_KEY or pass --api_key")
        return

    if args.load_index:
        vs = load_vector_store(args.api_key, args.chroma_dir)
    else:
        docs = load_csv_as_documents(args.csv)
        chunks = chunk_documents(docs)
        vs = build_vector_store(chunks, args.api_key, args.chroma_dir)

    chain = build_qa_chain(vs, args.api_key, args.model)
    print("Ready! Type 'exit' to quit, 'clear' to reset chat.\n")

    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not q:
            continue
        if q.lower() in {"exit", "quit"}:
            break
        if q.lower() == "clear":
            chain.memory.clear()
            print("[Chat history cleared]\n")
            continue

        result = query_chain(chain, q)
        print(f"\nAssistant: {result['answer']}\n")
        if result["sources"]:
            print("Sources:")
            for s in result["sources"]:
                print(f"  • {s['title']} ({s['authors']}, {s['year']}) [{s['category']}]")
        print()


if __name__ == "__main__":
    main()
