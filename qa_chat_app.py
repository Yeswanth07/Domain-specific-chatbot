# Installation:
# pip install streamlit transformers sentence-transformers faiss-cpu matplotlib
# Run:
# streamlit run app.py

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import time
import faiss
from transformers import pipeline
from sentence_transformers import SentenceTransformer
import warnings
warnings.filterwarnings("ignore")

# Sample domain-specific documents (healthcare domain)
SAMPLE_DOCUMENTS = [
    "Diabetes is a group of metabolic disorders characterized by a high blood sugar level over a prolonged period. Type 1 diabetes results from failure to produce enough insulin. Type 2 diabetes begins with insulin resistance.",
    "Hypertension, also known as high blood pressure, is a long-term medical condition in which the blood pressure in the arteries is persistently elevated. It usually does not cause symptoms but increases risk of heart disease and stroke.",
    "COVID-19 is an infectious disease caused by the SARS-CoV-2 virus. Most people infected with the virus will experience mild to moderate respiratory illness and recover without requiring special treatment.",
    "Alzheimer's disease is a progressive disorder that causes brain cells to waste away and die. It's the most common cause of dementia, characterized by memory loss and cognitive decline.",
    "Pneumonia is an infection that inflames air sacs in one or both lungs, which may fill with fluid. Various organisms including bacteria, viruses and fungi can cause pneumonia."
]

@st.cache_resource
def load_base_model():
    """Load the base BERT QA model"""
    return pipeline("question-answering", model="bert-large-uncased-whole-word-masking-finetuned-squad")

@st.cache_resource
def setup_rag_components():
    """Setup RAG components: embedding model and FAISS index"""
    # Load sentence transformer for embeddings
    embedding_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    
    # Generate embeddings for sample documents
    doc_embeddings = embedding_model.encode(SAMPLE_DOCUMENTS)
    
    # Create FAISS index
    dimension = doc_embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)  # Inner product similarity
    
    # Normalize embeddings for cosine similarity
    faiss.normalize_L2(doc_embeddings)
    index.add(doc_embeddings.astype('float32'))
    
    # Load QA model for RAG
    qa_model = pipeline("question-answering", model="bert-large-uncased-whole-word-masking-finetuned-squad")
    
    return embedding_model, index, qa_model

def retrieve_context(question, embedding_model, index, top_k=2):
    """Retrieve top-k relevant documents for the question"""
    # Encode question
    question_embedding = embedding_model.encode([question])
    faiss.normalize_L2(question_embedding)
    
    # Search in FAISS index
    scores, indices = index.search(question_embedding.astype('float32'), top_k)
    
    # Get retrieved documents
    retrieved_docs = [SAMPLE_DOCUMENTS[idx] for idx in indices[0]]
    retrieved_scores = scores[0]
    
    return retrieved_docs, retrieved_scores

def generate_base_answer(question, base_model):
    """Generate answer using base BERT model only"""
    start_time = time.time()
    
    # Use a generic context since base model needs some context
    generic_context = "This is a general knowledge question that requires domain expertise to answer accurately."
    
    try:
        result = base_model(question=question, context=generic_context)
        answer = result['answer']
        confidence = result['score']
    except:
        answer = "Unable to generate answer with base model"
        confidence = 0.0
    
    latency = time.time() - start_time
    
    return answer, confidence, latency

def generate_rag_answer(question, embedding_model, index, qa_model):
    """Generate answer using BERT+RAG pipeline"""
    start_time = time.time()
    
    # Retrieve relevant context
    retrieved_docs, scores = retrieve_context(question, embedding_model, index, top_k=2)
    
    # Combine retrieved documents as context
    combined_context = " ".join(retrieved_docs)
    
    try:
        # Generate answer using retrieved context
        result = qa_model(question=question, context=combined_context)
        answer = result['answer']
        confidence = result['score']
    except:
        answer = "Unable to generate answer with RAG model"
        confidence = 0.0
    
    latency = time.time() - start_time
    
    return answer, confidence, latency, retrieved_docs

def compute_simulated_metrics():
    """Compute simulated KPIs for demonstration"""
    # Simulated metrics based on typical performance differences
    base_metrics = {
        "Exact Match": 0.65,
        "F1 Score": 0.72,
        "Latency": 0.45,  # seconds
        "Memory": 420  # MB
    }
    
    rag_metrics = {
        "Exact Match": 0.78,
        "F1 Score": 0.84,
        "Latency": 0.82,  # seconds (higher due to retrieval)
        "Memory": 580  # MB (higher due to additional components)
    }
    
    return base_metrics, rag_metrics

def create_latency_confidence_chart(base_latency, base_conf, rag_latency, rag_conf):
    """Create bar chart comparing latency and confidence"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Latency comparison
    models = ['Base BERT', 'BERT+RAG']
    latencies = [base_latency, rag_latency]
    
    ax1.bar(models, latencies, color=['#ff7f0e', '#1f77b4'], alpha=0.7)
    ax1.set_ylabel('Latency (seconds)')
    ax1.set_title('Response Latency Comparison')
    ax1.grid(axis='y', alpha=0.3)
    
    # Confidence comparison
    confidences = [base_conf, rag_conf]
    
    ax2.bar(models, confidences, color=['#ff7f0e', '#1f77b4'], alpha=0.7)
    ax2.set_ylabel('Confidence Score')
    ax2.set_title('Confidence Score Comparison')
    ax2.set_ylim(0, 1)
    ax2.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    return fig

def create_radar_chart(base_metrics, rag_metrics):
    """Create radar chart comparing all KPIs"""
    categories = ['Exact Match', 'F1 Score', 'Latency (inv)', 'Memory (inv)']
    
    # Invert latency and memory for better visualization (lower is better)
    base_values = [
        base_metrics['Exact Match'],
        base_metrics['F1 Score'],
        1 - (base_metrics['Latency'] / 2),  # Normalize and invert
        1 - (base_metrics['Memory'] / 1000)  # Normalize and invert
    ]
    
    rag_values = [
        rag_metrics['Exact Match'],
        rag_metrics['F1 Score'],
        1 - (rag_metrics['Latency'] / 2),  # Normalize and invert
        1 - (rag_metrics['Memory'] / 1000)  # Normalize and invert
    ]
    
    # Number of variables
    N = len(categories)
    
    # Compute angle for each category
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]  # Complete the circle
    
    # Add first value at the end to close the polygon
    base_values += base_values[:1]
    rag_values += rag_values[:1]
    
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))
    
    # Plot Base BERT
    ax.plot(angles, base_values, 'o-', linewidth=2, label='Base BERT', color='#ff7f0e')
    ax.fill(angles, base_values, alpha=0.25, color='#ff7f0e')
    
    # Plot BERT+RAG
    ax.plot(angles, rag_values, 'o-', linewidth=2, label='BERT+RAG', color='#1f77b4')
    ax.fill(angles, rag_values, alpha=0.25, color='#1f77b4')
    
    # Add category labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories)
    
    # Set y-axis limits
    ax.set_ylim(0, 1)
    
    # Add legend and title
    ax.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1))
    ax.set_title('Model Performance Comparison\n(Higher values are better)', size=14, pad=20)
    
    return fig

def main():
    """Main Streamlit application"""
    
    # Page configuration
    st.set_page_config(
        page_title="QA Chatbot Comparison",
        page_icon="🤖",
        layout="wide"
    )
    
    # Sidebar
    with st.sidebar:
        st.title("🤖 QA Chatbot Comparison")
        st.markdown("---")
        st.markdown("### About")
        st.markdown("This application compares two question-answering approaches:")
        st.markdown("- **Base BERT**: Standard BERT QA model")
        st.markdown("- **BERT+RAG**: BERT enhanced with Retrieval-Augmented Generation")
        
        st.markdown("### Instructions")
        st.markdown("1. Enter your question in the input field")
        st.markdown("2. Click 'Get Answer' to see responses from both models")
        st.markdown("3. Compare the results and performance metrics")
        
        st.markdown("### Domain")
        st.markdown("The RAG system is enhanced with healthcare domain knowledge including information about:")
        st.markdown("- Diabetes and metabolic disorders")
        st.markdown("- Hypertension and cardiovascular health")
        st.markdown("- COVID-19 and infectious diseases")
        st.markdown("- Alzheimer's and neurological conditions")
        st.markdown("- Pneumonia and respiratory conditions")
    
    # Main content
    st.title("Question Answering: Base BERT vs BERT+RAG")
    st.markdown("Compare the performance of standard BERT QA model with RAG-enhanced version")
    
    # Load models (with caching)
    with st.spinner("Loading models... This may take a moment."):
        base_model = load_base_model()
        embedding_model, faiss_index, rag_qa_model = setup_rag_components()
    
    # Question input
    question = st.text_input("Enter your question:", placeholder="e.g., What is diabetes?")
    
    # Get answer button
    if st.button("Get Answer", type="primary"):
        if question.strip():
            with st.spinner("Generating answers..."):
                # Generate answers from both models
                base_answer, base_conf, base_latency = generate_base_answer(question, base_model)
                rag_answer, rag_conf, rag_latency, retrieved_context = generate_rag_answer(
                    question, embedding_model, faiss_index, rag_qa_model
                )
            
            # Display results in two columns
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("🔹 Base BERT")
                st.markdown("**Answer:**")
                st.info(base_answer)
                
                st.markdown("**Metrics:**")
                st.metric("Confidence", f"{base_conf:.3f}")
                st.metric("Latency", f"{base_latency:.3f}s")
            
            with col2:
                st.subheader("🔸 BERT + RAG")
                st.markdown("**Answer:**")
                st.success(rag_answer)
                
                st.markdown("**Metrics:**")
                st.metric("Confidence", f"{rag_conf:.3f}")
                st.metric("Latency", f"{rag_latency:.3f}s")
                
                st.markdown("**Retrieved Context:**")
                with st.expander("View Retrieved Documents"):
                    for i, doc in enumerate(retrieved_context, 1):
                        st.markdown(f"**Document {i}:** {doc}")
            
            # Success message
            st.success(f"✅ Answers generated successfully! Total time: {base_latency + rag_latency:.3f}s")
            
            # Visualizations
            st.markdown("---")
            st.subheader("📊 Performance Analysis")
            
            # Current query metrics
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Current Query Metrics**")
                fig1 = create_latency_confidence_chart(base_latency, base_conf, rag_latency, rag_conf)
                st.pyplot(fig1)
            
            with col2:
                st.markdown("**Overall Performance Comparison**")
                base_kpis, rag_kpis = compute_simulated_metrics()
                fig2 = create_radar_chart(base_kpis, rag_kpis)
                st.pyplot(fig2)
            
            # KPI Table
            st.markdown("**Detailed Performance Metrics**")
            kpi_data = {
                "Metric": ["Exact Match", "F1 Score", "Latency (s)", "Memory (MB)"],
                "Base BERT": [f"{base_kpis['Exact Match']:.3f}", 
                             f"{base_kpis['F1 Score']:.3f}",
                             f"{base_kpis['Latency']:.3f}",
                             f"{base_kpis['Memory']} MB"],
                "BERT+RAG": [f"{rag_kpis['Exact Match']:.3f}",
                            f"{rag_kpis['F1 Score']:.3f}",
                            f"{rag_kpis['Latency']:.3f}",
                            f"{rag_kpis['Memory']} MB"]
            }
            st.table(kpi_data)
            
        else:
            st.warning("Please enter a question to get started!")
    
    # Footer
    st.markdown("---")
    st.markdown("**Note:** This demo uses simulated performance metrics for EM and F1 scores. In a production environment, these would be computed against ground truth answers.")

if __name__ == "__main__":
    main()