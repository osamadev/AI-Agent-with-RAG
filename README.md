# Document Assistant Project (AI Agentic System using LangGraph + LangChain)

A multi-agent Document Assistant that can:
- Answer Q&A over your documents with citations
- Summarize documents
- Perform calculations (with a safe calculator tool)

## Features
- **LangGraph**-based multi-agent workflow (intent → agent → memory)
- **Structured output** via Pydantic schemas for reliability
- **Retrieval** using FAISS over local `data/` directory
- **Conversation memory** saved per session under `sessions/`
- **Safe calculator** tool with input validation

## Project Structure
```
doc_assistant_project/
├── src/
│   ├── schemas.py        # Pydantic models
│   ├── retrieval.py      # Document retrieval
│   ├── tools.py          # Agent tools
│   ├── prompts.py        # Prompt templates
│   ├── agent.py          # LangGraph workflow
│   └── assistant.py      # Main agent orchestration
├── sessions/             # Saved conversation sessions
├── main.py               # Entry point
├── requirements.txt      # Dependencies
├── .env.example          # Example env vars
└── README.md             # Readme file 
```

## Prerequisites
- Python 3.9+
- An OpenAI API key

## Setup
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# Edit .env and add OpenAI API key
```

## Running
```bash
python main.py
```
- On first run, the app will build a FAISS index from files under `./data/` if present.
- You can force a rebuild with: `python main.py --reindex`

## Notes
- Uses `ChatOpenAI` + `OpenAIEmbeddings` (LangChain wrappers). Set `OPENAI_API_KEY` in `.env`.
- Tested prompts rely on structured outputs.
- Session files are stored as JSON in `sessions/` (one per session id).

## Safety
- Calculator tool validates expressions using `ast` and only allows +, -, *, /, //, %, **, and parentheses.
- Retrieval is local from the the documents added to the `./data/` folder.
