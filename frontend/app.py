import requests
import streamlit as st

API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="FinRAG — Financial Intelligence",
    page_icon="",
    layout="wide",
)

st.markdown("""
<style>
    .main-title { font-size: 2.2rem; font-weight: 700; color: #1a1a2e; }
    .subtitle   { font-size: 1rem; color: #555; margin-bottom: 1.5rem; }
    .answer-box { background: #f0f4ff; border-left: 4px solid #4361ee;
                  padding: 1.2rem; border-radius: 8px; margin-top: 1rem; }
    .source-tag { display: inline-block; background: #e8f4ea; color: #2d6a4f;
                  border-radius: 4px; padding: 2px 8px; font-size: 0.8rem;
                  margin: 2px; }
    .sub-query  { background: #fff3cd; border-radius: 4px; padding: 4px 10px;
                  font-size: 0.85rem; margin: 3px 0; }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">FinRAG</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Agentic Financial Intelligence powered by Fine-tuned LLaMA 3 + RAG</div>',
    unsafe_allow_html=True,
)

tab_query, tab_ingest, tab_stats = st.tabs(["Query", "Upload Documents", "System Stats"])

with tab_query:
    st.subheader("Ask a Financial Question")

    example_queries = [
        "What were the key revenue drivers in the latest earnings report?",
        "Summarize the risk factors mentioned in the 10-K filing.",
        "What is the debt-to-equity ratio and how has it changed?",
        "What growth strategies did management outline for next year?",
    ]

    selected_example = st.selectbox(
        "Or choose an example query:",
        [""] + example_queries,
        index=0,
    )

    query_input = st.text_area(
        "Your Question",
        value=selected_example,
        height=100,
        placeholder="e.g. What were the main revenue drivers in Q3?",
    )

    col1, col2 = st.columns([1, 5])
    with col1:
        top_k = st.number_input("Top-K Sources", min_value=1, max_value=10, value=5)
    with col2:
        st.write("")

    if st.button("Analyze", type="primary", use_container_width=False):
        if not query_input.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Agents working..."):
                try:
                    response = requests.post(
                        f"{API_URL}/query",
                        json={"query": query_input, "top_k": top_k},
                        timeout=120,
                    )
                    response.raise_for_status()
                    data = response.json()

                    st.markdown("#### Answer")
                    answer_parts = data["answer"].split("---")
                    main_answer = answer_parts[0].strip()
                    # Markdown goes through st.markdown on its own: wrapping the
                    # answer in an HTML div makes Streamlit print the asterisks
                    # and list dashes instead of rendering them.
                    with st.container(border=True):
                        st.markdown(main_answer)

                    if data.get("sub_queries"):
                        with st.expander("Query Decomposition"):
                            for sq in data["sub_queries"]:
                                st.markdown(
                                    f'<div class="sub-query">{sq}</div>',
                                    unsafe_allow_html=True,
                                )

                    if data.get("sources"):
                        with st.expander("Source Documents"):
                            for src in data["sources"]:
                                score = src.get("score", 0)
                                st.markdown(
                                    f'<span class="source-tag">'
                                    f'{src["source"]} — {score:.2f}'
                                    f'</span>',
                                    unsafe_allow_html=True,
                                )

                except requests.exceptions.ConnectionError:
                    st.error("Cannot connect to the API. Make sure the server is running on port 8000.")
                except Exception as e:
                    st.error(f"Error: {str(e)}")

with tab_ingest:
    st.subheader("Upload Financial Documents")
    st.info("Supported formats: PDF, DOCX, TXT")

    uploaded_files = st.file_uploader(
        "Drop your documents here",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
    )

    if st.button("Ingest Documents", type="primary") and uploaded_files:
        with st.spinner("Uploading and ingesting..."):
            try:
                files = [
                    ("files", (f.name, f.getvalue(), f.type))
                    for f in uploaded_files
                ]
                response = requests.post(f"{API_URL}/ingest", files=files, timeout=60)
                response.raise_for_status()
                st.success(response.json()["message"])
            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to the API.")
            except Exception as e:
                st.error(f"Error: {str(e)}")

with tab_stats:
    st.subheader("System Statistics")
    if st.button("Refresh Stats"):
        try:
            response = requests.get(f"{API_URL}/stats", timeout=10)
            response.raise_for_status()
            stats = response.json()
            col1, col2 = st.columns(2)
            col1.metric("Documents in Vector Store", stats.get("total_documents", 0))
            col2.metric("Collection", stats.get("collection_name", "N/A"))
        except requests.exceptions.ConnectionError:
            st.error("Cannot connect to the API.")
        except Exception as e:
            st.error(f"Error: {str(e)}")
