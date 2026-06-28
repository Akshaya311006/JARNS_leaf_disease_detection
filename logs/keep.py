# Add these imports at the top of your file (after existing imports)
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("chromadb_integration")

# Add after your existing environment variables
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_store")
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "crop_disease_embeddings")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "intfloat/e5-small-v2")

# ================== CHROMADB CONNECTION FUNCTIONS ==================

@st.cache_resource
def load_embedding_model():
    """Load the sentence transformer model (cached)"""
    try:
        logger.info(f"Loading embedding model: {EMBEDDING_MODEL_NAME}")
        return SentenceTransformer(EMBEDDING_MODEL_NAME)
    except Exception as e:
        logger.error(f"Failed to load embedding model: {e}")
        return None

@st.cache_resource
def get_chroma_client():
    """Initialize ChromaDB client (cached)"""
    try:
        logger.info(f"Connecting to ChromaDB at: {CHROMA_PERSIST_DIR}")
        client = chromadb.PersistentClient(
            path=CHROMA_PERSIST_DIR,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=False
            )
        )
        return client
    except Exception as e:
        logger.error(f"Failed to connect to ChromaDB: {e}")
        return None

def get_chroma_collection():
    """Get the ChromaDB collection"""
    try:
        client = get_chroma_client()
        if client is None:
            return None
        
        # Try to get existing collection
        collection = client.get_collection(name=CHROMA_COLLECTION_NAME)
        logger.info(f"Connected to collection: {CHROMA_COLLECTION_NAME} with {collection.count()} documents")
        return collection
    except Exception as e:
        logger.error(f"Failed to get collection: {e}")
        return None

def verify_chromadb_connection():
    """
    Verify ChromaDB connection and return status info.
    Returns: dict with status, collection_count, and error (if any)
    """
    try:
        client = get_chroma_client()
        if client is None:
            return {
                "connected": False,
                "collection_exists": False,
                "document_count": 0,
                "error": "Failed to initialize ChromaDB client"
            }
        
        collection = client.get_collection(name=CHROMA_COLLECTION_NAME)
        count = collection.count()
        
        return {
            "connected": True,
            "collection_exists": True,
            "document_count": count,
            "error": None
        }
    except Exception as e:
        return {
            "connected": False,
            "collection_exists": False,
            "document_count": 0,
            "error": str(e)
        }

# ================== RAG RETRIEVAL FUNCTION ==================

def retrieve_for_llm(
    question: str,
    session_recs: list,
    crop: str = None,
    disease_keys: list = None,
    top_k: int = 4
) -> dict:
    """
    Retrieve context from both ChromaDB and session recommendations.
    
    Args:
        question: User's query
        session_recs: Recommendations from JSON files (session state)
        crop: Crop type filter (optional)
        disease_keys: Disease names to filter by (optional)
        top_k: Number of documents to retrieve from ChromaDB
    
    Returns:
        dict with merged context including:
        - session_recommendations: From JSON files
        - retrieved_documents: From ChromaDB
        - citations: Metadata from ChromaDB
        - query_embedding_meta: Debug info
    """
    logger.info(f"[RAG] Query received: {question!r}")

    merged = {
        "session_recommendations": session_recs or [],
        "retrieved_documents": [],
        "citations": [],
        "query_embedding_meta": {"query_sample": question[:200]},
    }

    try:
        # Get ChromaDB collection
        collection = get_chroma_collection()
        if collection is None:
            logger.warning("[RAG] ChromaDB collection not available")
            merged["query_embedding_meta"]["error"] = "ChromaDB collection unavailable"
            return merged

        # Load embedding model
        model = load_embedding_model()
        if model is None:
            logger.warning("[RAG] Embedding model not available")
            merged["query_embedding_meta"]["error"] = "Embedding model unavailable"
            return merged

        # Generate query embedding
        logger.info("[RAG] Generating query embedding...")
        q_emb = model.encode(question, convert_to_numpy=True)
        q_emb_list = q_emb.tolist() if hasattr(q_emb, "tolist") else list(q_emb)

        # Build metadata filters (optional)
        where_clause = None
        if crop:
            where_clause = {"crop": crop}
        
        # Query ChromaDB
        logger.info(f"[RAG] Querying ChromaDB for top {top_k} results...")
        results = collection.query(
            query_embeddings=[q_emb_list],
            n_results=top_k,
            where=where_clause  # Filter by crop if provided
        )

        # Extract results
        docs = []
        metas = []
        ids = []
        distances = []
        
        if isinstance(results.get("documents"), list) and len(results["documents"]) > 0:
            docs = results["documents"][0] or []
        if isinstance(results.get("metadatas"), list) and len(results["metadatas"]) > 0:
            metas = results["metadatas"][0] or []
        if isinstance(results.get("ids"), list) and len(results["ids"]) > 0:
            ids = results["ids"][0] or []
        if isinstance(results.get("distances"), list) and len(results["distances"]) > 0:
            distances = results["distances"][0] or []

        logger.info(f"[RAG] Retrieved {len(docs)} documents from ChromaDB")
        logger.info(f"[RAG] Document IDs: {ids}")

        # Store in merged context
        merged["retrieved_documents"] = docs
        merged["citations"] = metas
        merged["query_embedding_meta"].update({
            "num_retrieved": len(docs),
            "ids": ids,
            "distances": distances
        })

    except Exception as e:
        logger.exception("[RAG ERROR] Exception during retrieval")
        merged["query_embedding_meta"]["error"] = str(e)

    return merged

# ================== UPDATED DETECTION BUTTON LOGIC ==================

# Replace your detection button code with this:
if st.button(T["detect_button"], type="primary", use_container_width=True):
    with st.spinner(T["analysis_spinner"]):
        
        # 1. Run disease detection
        if USE_MOCK_DETECTOR:
            detected = detect_disease_mock(st.session_state.leaf_image, debug=True)
            demo_stream = load_demo_stream_rag(detected, crop_hint="tomato")
            first_label = detected[0][0] if detected else "Unknown"
            disease_name = first_label.replace("_", " ")
        else:
            processor, model = load_model()
            disease_name, prevention_steps = detect_disease(
                st.session_state.leaf_image, model, processor, T
            )

        # 2. Prepare context for LLM
        stream_rag = st.session_state.get("stream_rag", {})
        session_recs = stream_rag.get("recommendations", [])
        crop = stream_rag.get("shc", {}).get("crop") if stream_rag.get("shc") else None
        
        # LLM query
        llm_question = (
            f"What are the immediate steps and precautions for "
            f"{disease_name} on {crop or 'tomato'}?"
        )

        # 3. Retrieve from ChromaDB + session recommendations
        st.info("🔍 Retrieving from ChromaDB...")
        context = retrieve_for_llm(
            question=llm_question,
            session_recs=session_recs,
            crop=crop,
            top_k=4
        )
        
        # Debug info
        num_retrieved = context.get("query_embedding_meta", {}).get("num_retrieved", 0)
        st.success(f"✅ Retrieved {num_retrieved} documents from ChromaDB")
        
        # 4. Call Gemini to generate structured advice
        try:
            st.info("🤖 Generating recommendations with Gemini...")
            full_advisory_json = call_gemini_structured(llm_question, context)
            st.success("✅ Recommendations generated successfully!")
        except Exception as e:
            st.error(f"❌ LLM advisory generation failed: {e}")
            full_advisory_json = {
                "do_now": ["Could not generate specific advice."],
                "precautions": [],
                "why": "Error during generation",
                "sources": []
            }

        # 5. Store results
        st.session_state.llm_advisory = full_advisory_json
        st.session_state.disease_result = (
            disease_name,
            full_advisory_json.get("precautions", ["No precautions found"])
        )

# ================== SIDEBAR DIAGNOSTICS ==================

# Add this to your sidebar (after language selection)
with st.sidebar:
    st.markdown("### 🔧 System Diagnostics")
    
    if st.button("🔍 Check ChromaDB Status", use_container_width=True):
        with st.spinner("Checking..."):
            status = verify_chromadb_connection()
        
        if status["connected"]:
            st.success("✅ ChromaDB Connected")
            st.metric("Documents in Collection", status['document_count'])
            
            if status['document_count'] == 0:
                st.warning("⚠️ Collection is empty!")
        else:
            st.error(f"❌ Connection Failed")
            st.error(f"Error: {status['error']}")
            st.info(f"Expected path: `{CHROMA_PERSIST_DIR}`")
    
    # Show current ChromaDB path
    st.text_input(
        "ChromaDB Directory",
        value=CHROMA_PERSIST_DIR,
        disabled=True,
        key="chroma_path_display"
    )

# ================== FLOATING CHAT WITH CHROMADB ==================

# Update your chat submission logic:
if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})

    stream_rag = st.session_state.get("stream_rag", {})
    session_recs = stream_rag.get("recommendations", [])
    crop = stream_rag.get("shc", {}).get("crop") if stream_rag.get("shc") else None

    with st.spinner("🔍 Retrieving relevant advisories..."):
        try:
            # Retrieve from ChromaDB
            context = retrieve_for_llm(
                question=user_input,
                session_recs=session_recs,
                crop=crop,
                top_k=4
            )
            
            # Show retrieval status
            num_docs = len(context.get("retrieved_documents", []))
            if num_docs > 0:
                st.toast(f"✅ Found {num_docs} relevant documents", icon="🔍")
        except Exception as e:
            st.error(f"Retrieval failed: {e}")
            context = {
                "session_recommendations": session_recs,
                "retrieved_documents": [],
                "citations": []
            }

    with st.spinner("🤖 Preparing answer..."):
        try:
            answer_text = call_gemini_chat(user_input, context)
        except Exception as e:
            st.error(f"LLM call failed: {e}")
            answer_text = "I couldn't fetch an answer right now. Please try again."

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer_text
    })

    st.rerun()