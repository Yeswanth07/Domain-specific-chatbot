# QA Chatbot Comparison: Base BERT vs BERT+RAG

A comprehensive Streamlit application that compares the performance of standard BERT question-answering models with Retrieval-Augmented Generation (RAG) enhanced versions.

## 🎯 Overview

This project demonstrates the difference between traditional question-answering models and modern RAG-enhanced approaches through an interactive web interface. Users can ask questions and see side-by-side comparisons of both approaches with detailed performance metrics and visualizations.

## 🏗️ Architecture

### Base BERT Model
- **Model**: `bert-large-uncased-whole-word-masking-finetuned-squad`
- **Approach**: Direct question-answering using pre-trained BERT
- **Context**: Uses generic context for answer generation

### BERT+RAG Model
- **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2`
- **Retrieval**: FAISS vector similarity search (with sklearn fallback)
- **QA Model**: Same BERT model enhanced with retrieved context
- **Knowledge Base**: Healthcare domain documents

## 🚀 Features

- **Interactive Interface**: Clean Streamlit web interface with sidebar navigation
- **Real-time Comparison**: Side-by-side answer comparison with confidence scores
- **Performance Metrics**: Latency measurement, confidence scoring, and simulated KPIs
- **Rich Visualizations**: 
  - Bar charts for latency and confidence comparison
  - Radar charts for multi-dimensional performance analysis
  - Performance metrics table
- **Context Retrieval**: View retrieved documents used by the RAG model
- **Fallback Support**: Works with or without FAISS installation

## 📊 Metrics & Evaluation

### Real-time Metrics
- **Confidence Score**: Model's confidence in the generated answer
- **Response Latency**: Time taken to generate each answer
- **Retrieved Context**: Documents used by RAG model

### Simulated KPIs
- **Exact Match (EM)**: Percentage of predictions that match ground truth exactly
- **F1 Score**: Harmonic mean of precision and recall
- **Memory Footprint**: Estimated memory usage of each model
- **Latency Comparison**: Response time analysis

## 🛠️ Installation

### Prerequisites
- Python 3.7 or higher
- pip package manager

### Quick Start

1. **Clone or download the project**
   ```bash
   # Save the app.py file to your local directory
   ```

2. **Install dependencies**
   
   **Option A: With FAISS (Recommended)**
   ```bash
   pip install streamlit transformers sentence-transformers faiss-cpu matplotlib sklearn
   ```
   
   **Option B: Without FAISS (Fallback)**
   ```bash
   pip install streamlit transformers sentence-transformers matplotlib sklearn
   ```

3. **Run the application**
   ```bash
   streamlit run app.py
   ```

4. **Open your browser**
   - The app will automatically open at `http://localhost:8501`
   - If it doesn't open automatically, navigate to the URL shown in the terminal

## 💡 Usage Guide

### Basic Usage
1. **Enter your question** in the text input field
2. **Click "Get Answer"** to generate responses from both models
3. **Compare the results** in the two-column layout
4. **Analyze performance** using the generated charts and metrics

### Sample Questions
Try these healthcare domain questions for best results:
- "What is diabetes?"
- "How does hypertension affect the heart?"
- "What are the symptoms of COVID-19?"
- "What causes Alzheimer's disease?"
- "How is pneumonia treated?"

### Understanding Results
- **Base BERT**: Shows answer with confidence and latency
- **BERT+RAG**: Shows enhanced answer with retrieved context documents
- **Visualizations**: Compare performance across multiple dimensions
- **Retrieved Context**: View which documents influenced the RAG answer

## 🏥 Domain Knowledge

The RAG system includes healthcare domain knowledge covering:
- **Diabetes** and metabolic disorders
- **Hypertension** and cardiovascular health  
- **COVID-19** and infectious diseases
- **Alzheimer's disease** and neurological conditions
- **Pneumonia** and respiratory conditions

## 📁 Project Structure

```
qa-chatbot-comparison/
│
├── app.py                 # Main Streamlit application
├── README.md             # Project documentation
└── requirements.txt      # Python dependencies (optional)
```

## 🔧 Technical Details

### Model Loading & Caching
- Uses Streamlit's `@st.cache_resource` for efficient model loading
- Models are loaded once and reused across sessions
- Automatic fallback handling for missing dependencies

### Vector Similarity Search
- **Primary**: FAISS IndexFlatIP for fast similarity search
- **Fallback**: sklearn cosine_similarity when FAISS unavailable
- Normalized embeddings for accurate cosine similarity

### Performance Optimization
- Cached model loading reduces startup time
- Efficient vector operations for fast retrieval
- Minimal memory footprint with smart resource management

## 🎨 Visualizations

### Bar Charts
- **Latency Comparison**: Response time for both models
- **Confidence Comparison**: Model confidence scores

### Radar Chart
- **Multi-dimensional Analysis**: EM, F1, Latency, Memory usage
- **Visual Performance Comparison**: Easy-to-understand performance overview

### Metrics Table
- **Detailed KPIs**: Comprehensive performance breakdown
- **Comparative Analysis**: Side-by-side metric comparison

## 🔍 Troubleshooting

### Common Issues

**ModuleNotFoundError: No module named 'faiss'**
- Solution: Install with `pip install faiss-cpu` or use the sklearn fallback

**Model loading takes too long**
- Solution: First run downloads models (~420MB), subsequent runs use cache

**Poor answer quality**
- Solution: Try healthcare-related questions that match the domain knowledge

**Memory issues**
- Solution: Close other applications, ensure sufficient RAM (>2GB recommended)

### Error Handling
- Graceful fallbacks for missing dependencies
- Error messages for failed model operations
- Automatic retry mechanisms for network issues

## 🚧 Limitations

- **Simulated Metrics**: EM and F1 scores are simulated for demonstration
- **Domain Specific**: RAG works best with healthcare questions
- **Limited Knowledge Base**: Only 5 sample documents in the vector store
- **No Persistence**: Retrieved contexts reset between sessions

## 🔮 Future Enhancements

### Potential Improvements
- **Expanded Knowledge Base**: Add more domain-specific documents
- **Real Evaluation Metrics**: Implement ground truth evaluation
- **Multi-domain Support**: Add support for multiple knowledge domains
- **Advanced RAG**: Implement more sophisticated retrieval strategies
- **User Feedback**: Add rating system for answer quality
- **Export Results**: Save comparisons and metrics to files

### Advanced Features
- **Custom Document Upload**: Allow users to add their own documents
- **Model Fine-tuning**: Option to fine-tune models on custom data
- **Batch Processing**: Support for multiple questions at once
- **API Integration**: RESTful API for programmatic access

## 📝 License

This project is provided as-is for educational and research purposes. Please ensure compliance with model licenses:
- BERT models: Apache 2.0 License
- Sentence Transformers: Apache 2.0 License
- Other dependencies: Check individual licenses

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Additional evaluation metrics
- More sophisticated RAG implementations
- Extended domain knowledge bases
- UI/UX enhancements
- Performance optimizations

## 📞 Support

For issues or questions:
1. Check the troubleshooting section
2. Ensure all dependencies are correctly installed
3. Verify Python version compatibility (3.7+)
4. Review error messages for specific guidance

---

**Note**: This is a demonstration application designed to showcase the differences between traditional QA models and RAG-enhanced approaches. For production use, consider implementing proper evaluation datasets, expanded knowledge bases, and robust error handling.
