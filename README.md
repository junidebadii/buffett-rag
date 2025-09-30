# 📊 Buffett RAG: Partnership Letters Q&A System

A minimal, production-ready Python RAG system that performs document search over Warren Buffett's Partnership Letters and answers questions with inline citations. Features a clean Streamlit UI and is designed for easy forking and deployment.

![Python Version](https://img.shields.io/badge/python-3.11%2B-blue)
![LangChain](https://img.shields.io/badge/langchain-0.2%2B-green)
![License](https://img.shields.io/badge/license-Educational-orange)

## 🚀 60-Second Quickstart

```bash
# 1. Fork this repository on GitHub and clone your fork
git clone https://github.com/YOUR_USERNAME/buffett-rag.git
cd buffett-rag
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 2. Install dependencies
make install

# 3. Configure API key
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY=sk-...

# 4. Launch the app
make run-app
```

Open http://localhost:8501 in your browser and start asking questions about Warren Buffett's partnership letters!

## 🔑 **Getting Your OpenAI API Key**

1. **Sign up** at [OpenAI Platform](https://platform.openai.com/)
2. **Navigate** to API Keys section
3. **Create** a new API key
4. **Copy** the key (starts with `sk-proj-...` or `sk-...`)
5. **Add** to your `.env` file: `OPENAI_API_KEY=your_key_here`

**Cost**: Typical usage costs $0.01-0.10 per query (embeddings + chat completion).

## ✨ Features

- **📚 Smart Document Search**: Semantic search over Warren Buffett's Partnership Letters
- **🔍 Inline Citations**: Every answer includes precise page references like "(Buffett Letters, p. 37)"
- **⚡ Fast Retrieval**: FAISS vector search with similarity scores
- **🎯 Accurate Answers**: GPT-4o-mini with citation-aware prompts (temperature=0)
- **💾 Persistent Index**: FAISS index cached between runs for speed
- **🖥️ Clean UI**: Minimal Streamlit interface with sidebar configuration
- **🧪 Production Ready**: Full test suite, linting, and type checking

## 📋 Requirements

- **Python**: 3.11 or higher
- **OpenAI API Key**: Required for embeddings and chat completions
- **Memory**: ~2GB RAM for FAISS index
- **Storage**: ~50MB for PDF and index files

## 🛠️ Installation

### Option 1: Quick Install (Recommended)

```bash
git clone <your-repo-url>
cd buffett-rag
make install
```

### Option 2: Manual Install

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install project in development mode
pip install -e ".[dev]"

# Set up pre-commit hooks
pre-commit install
```

## ⚙️ Configuration

### Environment Variables

Copy `.env.example` to `.env` and configure:

```env
# Required
OPENAI_API_KEY=sk-your-key-here

# Optional (defaults shown)
OPENAI_EMBED_MODEL=text-embedding-3-small
OPENAI_CHAT_MODEL=gpt-4o-mini
CHUNK_SIZE=1200
CHUNK_OVERLAP=150
TOP_K=4
TEMPERATURE=0.0
```

### Available Commands

```bash
make install      # Install dependencies and setup
make run-app      # Launch Streamlit application  
make index        # Build/rebuild FAISS index
make test         # Run test suite
make lint         # Format code and run linters
make clean        # Clear cache and data files
```

## 🎯 Usage

### Web Interface

1. **Start the app**: `make run-app`
2. **Ask questions** about Warren Buffett's partnership strategies
3. **View answers** with inline citations and source snippets
4. **Check sidebar** for model configuration and source links

### Example Questions

```
"What was Buffett's investment philosophy in the early partnerships?"
"How did Buffett calculate performance fees?"
"What companies did Buffett invest in during the 1960s?"
"Why did Buffett close the partnerships in 1969?"
```

### Citation Format

Answers include precise citations:
- Single page: `"...return policy changed..." (Buffett Letters, p. 37)`
- Multiple pages: `"...investment approach..." (Buffett Letters, pp. 12, 17, 21)`
- Page ranges: `"...partnership structure..." (Buffett Letters, pp. 45–47)`

## 🏗️ Architecture

### Deterministic Pipeline
```
PDF Download → Text Extraction → Chunking → Embedding → FAISS Storage → Retrieval → Generation
```

### Tech Stack
- **LangChain 0.2+**: Document processing and LLM orchestration
- **OpenAI**: text-embedding-3-small + gpt-4o-mini
- **FAISS**: Vector similarity search
- **Streamlit**: Web interface
- **Pydantic**: Configuration management
- **Ruff**: Code formatting and linting

### Project Structure
```
buffett-rag/
├── src/buffett_rag/           # Main application code
│   ├── config/                # Configuration management
│   ├── data/                  # PDF loading and processing
│   ├── embeddings/            # OpenAI embedding integration
│   ├── storage/               # FAISS vector store
│   ├── retrieval/             # Document retrieval and citations
│   ├── generation/            # LLM answer generation
│   ├── pipeline/              # RAG pipeline orchestration
│   └── ui/                    # Streamlit interface
├── tests/                     # Test suite
├── data/                      # PDF storage (created on first run)
├── .cache/index/              # FAISS index persistence
└── pyproject.toml             # Project configuration
```

## 🧪 Development

### Running Tests

```bash
# Run all tests
make test

# Run specific test file
pytest tests/test_citations.py -v

# Run with coverage
pytest tests/ --cov=src/buffett_rag --cov-report=html
```

### Code Quality

```bash
# Format and lint
make lint

# Manual commands
ruff format .           # Format code
ruff check . --fix      # Lint and fix
mypy src/              # Type checking
```

### Testing Individual Components

```python
# Test citation formatting
from buffett_rag.retrieval.citations import CitationFormatter
formatter = CitationFormatter()
print(formatter.format_citation([5, 7, 10]))  # (Buffett Letters, pp. 6, 8, 11)

# Test PDF loading
from buffett_rag.data.loader import BuffettLettersLoader
from buffett_rag.config.settings import Settings
loader = BuffettLettersLoader(Settings())
docs = loader.load_documents()
```

## 📊 Performance

- **Index Building**: ~2-3 minutes (first time only)
- **Query Response**: <2 seconds with cached index
- **Memory Usage**: ~500MB base + ~1.5GB for FAISS index
- **Accuracy**: Citation-enforced responses with GPT-4o-mini

## 🔒 Privacy & Fair Use

### Educational Use Only
This project is designed for educational and research purposes. The Warren Buffett Partnership Letters are used under fair use provisions for educational analysis. Users should respect copyright and fair use guidelines.

### Data Handling
- PDF documents are cached locally in `./data/`
- FAISS embeddings stored in `.cache/index/`
- No user queries or responses are stored or transmitted
- OpenAI API calls follow OpenAI's usage policies

## 🐛 Troubleshooting

### Common Issues

**"ModuleNotFoundError: No module named 'buffett_rag'"**
```bash
# Ensure you're in the virtual environment and run:
pip install -e .
```

**"OPENAI_API_KEY not found"**
```bash
# Check your .env file:
cat .env | grep OPENAI_API_KEY
# Copy from example if missing:
cp .env.example .env
# Then edit .env with your API key
```

**"FAISS index not found"**
```bash
# Rebuild the index:
make index
# Or clean and rebuild:
make clean && make index
```

**"Streamlit connection error"**
```bash
# Check if port 8501 is available:
lsof -i :8501
# Kill process if needed, then restart:
make run-app
```

### Performance Issues

- **Slow queries**: Index may not be loaded. Run `make index` to rebuild.
- **High memory usage**: This is normal for FAISS. Reduce `TOP_K` in `.env` if needed.
- **API rate limits**: Reduce concurrent requests or upgrade OpenAI plan.

## 🤝 Contributing

1. **Fork** the repository
2. **Create** a feature branch: `git checkout -b feature-name`
3. **Make** your changes with tests
4. **Run** quality checks: `make lint && make test`
5. **Commit** changes: `git commit -m "Add feature"`
6. **Push** branch: `git push origin feature-name`
7. **Open** a Pull Request

### Development Guidelines
- Follow existing code structure and patterns
- Add tests for new functionality
- Update documentation for API changes
- Ensure all linting and tests pass

## 📄 License

This project is released for educational purposes. See the source code and documentation for specific usage guidelines.

**Fair Use Notice**: This project is intended for educational and research purposes only. The Warren Buffett Partnership Letters are used under fair use provisions for educational analysis.

## 🙏 Acknowledgments

- **Warren Buffett** for the insightful partnership letters
- **Ivey Business School** for hosting the PDF
- **LangChain** for the excellent RAG framework
- **OpenAI** for embeddings and language models
- **Streamlit** for the intuitive web framework

---

**Ready to explore Warren Buffett's investment wisdom? [Get started](#-60-second-quickstart) now!**
