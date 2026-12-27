# from src.complete_agentic_ai_course_03.data_loader import load_all_documents
# from src.complete_agentic_ai_course_03.embedding import EmbeddingPipeline

# if __name__ == "__main__":
#     docs = load_all_documents("data")
#     chunks = EmbeddingPipeline().chunk_documents(docs)
#     chunkvectors = EmbeddingPipeline().embed_chunks(chunks)
#     print(chunkvectors)
#     # if len(chunkvectors) > 0:
#     #     print(f"the length of chunkvectors is {len(chunkvectors)}")
#     # else:
#     #     print("nothing")


from src.complete_agentic_ai_course_03.search import RAGSearch

# Example usage
if __name__ == "__main__":
    # Builds faiss_store from the data folder the first time, then loads it after that
    rag_search = RAGSearch()
    query = "What is Prime school?"
    summary = rag_search.search_and_summarize(query, top_k=3)
    print("Summary:", summary)
