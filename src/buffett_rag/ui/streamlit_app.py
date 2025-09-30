import streamlit as st
from buffett_rag.config.settings import Settings
from buffett_rag.pipeline.rag_pipeline import RAGPipeline


@st.cache_resource(show_spinner=False)
def get_pipeline():
    s = Settings()
    p = RAGPipeline(s)
    p.build_index()
    return p


def main():
    st.title("Warren Buffett Partnership Letters Q&A")

    # Initialize cached pipeline
    pipeline = get_pipeline()

    # Main interface
    question = st.text_input("Ask a question about Buffett's partnership letters:")

    if st.button("Ask"):
        if question:
            result = pipeline.query(question)

            # Display answer
            st.subheader("Answer")
            st.write(result.answer)

            # Display retrieved chunks
            st.subheader("Sources")
            for i, chunk in enumerate(result.retrieved_chunks):
                similarity_text = (
                    f" (similarity: {chunk.similarity_score:.3f})"
                    if chunk.similarity_score > 0
                    else ""
                )
                st.write(
                    f"**p. {chunk.chunk.page_number}**{similarity_text} — {chunk.chunk.text[:200]}..."
                )

    # Sidebar
    with st.sidebar:
        s = pipeline.settings
        st.subheader("Configuration")
        st.write(f"Embedding Model: {s.openai_embed_model}")
        st.write(f"Chat Model: {s.openai_chat_model}")
        st.write(f"Top K: {s.top_k}")

        st.subheader("Source Document")
        st.markdown(
            "[Buffett Partnership Letters PDF](https://www.ivey.uwo.ca/media/2975913/buffett-partnership-letters.pdf)"
        )


if __name__ == "__main__":
    main()
