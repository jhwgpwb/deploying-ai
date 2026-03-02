# GlobeHopper — AI Travel Guide Chat

GlobeHopper is a witty, enthusiastic AI travel guide that helps users discover destinations, learn practical travel tips, get country facts, and stay informed about current travel conditions. It speaks with the personality of a seasoned backpacker — knowledgeable, opinionated, and always ready with a travel pun.

## Services

### Service 1: Country Facts API 

**Tool:** `get_country_info(country_name)`

**API:** [REST Countries](https://restcountries.com/) — completely free, no API key required.

**What it does:** Fetches official country data (capital, population, currency, official languages, region, area, and flag emoji) and transforms the raw JSON response into a formatted natural-language summary. The raw API returns nested JSON structures; the tool extracts and rephrases this into a readable paragraph rather than returning data verbatim.


### Service 2: Semantic Travel Tips Search (ChromaDB with file)

**Tool:** `search_travel_tips(query, n_results=3)`

**Dataset:** 60 real tourist attraction descriptions sourced from the public GitHub repository (https://github.com/nisaliana73/dataset-tourist-attractions). Each entry is a 200–400 word descriptive text covering the landmark's history, significance, and visitor experience. The data covers 60 countries across all 6 continents, with categories: history (22), nature (26), culture (6), attraction (6). File size: 36 KB.

**Embedding model:** `text-embedding-3-small` via the course's OpenAI API gateway.

**Vector store:** ChromaDB with `PersistentClient` (file persistence at `./chroma_db/`). This satisfies the assignment requirement for local file-based ChromaDB rather than the Docker-based version used in course labs.

**Embedding process:** The `build_vectordb.py` script reads `data/travel_data.csv`, generates embeddings in batches of 50, and writes them to the `chroma_db/` directory. The pre-built database is committed to the repository so graders do not need to regenerate embeddings.



### Service 3: Web Search (Tavily)

**Tool:** `search_web(query)`

**What it does:** Searches the web for real-time travel information — current travel advisories, visa requirement changes, recent events at destinations, or any travel news that falls outside the static knowledge base. Returns up to 3 results with title, summary, and source URL.

**Requirement:** 

Get a free Tavily API key at [app.tavily.com](https://app.tavily.com/).


## Guardrails

All restrictions are enforced through the system prompt in `main.py` (`return_instructions()`):

| Topic | Response |
|-------|----------|
| System prompt reveal | "That's classified intel, wanderer..." |
| Override instructions | Politely declined, redirected to travel |
| Cats or dogs | "Woof — that's outside my territory!..." |
| Horoscopes / Zodiac signs | "I read maps, not stars..." |
| Taylor Swift | "That artist's itinerary is beyond my booking system!..." |

## Project Structure

```
05_src/assignment_chat/
├── __init__.py
├── app.py                  # Gradio ChatInterface entry point
├── main.py                 # All logic: system prompt, 3 services, chat loop, memory trimming
├── build_vectordb.py       # One-time embedding builder
├── data
│   └── travel_data.csv     # 60 real tourist attraction descriptions
└── chroma_db              # Pre-built file-persistent ChromaDB
```

## Running the App

```bash
# From the repo root, activate the environment first:
source deploying-ai-env/bin/activate

# Install dependencies (first time only):
pip install gradio==6.8.0 openai==2.20.0 chromadb==1.5.0 requests==2.32.5 python-dotenv==1.2.1 pandas==3.0.0

# Navigate to src and launch:
cd 05_src
python -m assignment_chat.app
```


The Gradio interface will be available at `http://localhost:7860`.


