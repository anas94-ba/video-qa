# Ask Video | اسأل فيديو

**A bilingual Arabic-English RAG application for asking questions about YouTube videos and podcasts.**

Ask Video transforms long-form video content into an interactive knowledge source. Users can ask questions in Arabic or English and receive context-grounded answers with clickable timestamps that take them directly to the relevant moment in the video.

**[Live Demo](https://video-qa-http-2e832e6a.hosted.cumin.dev/) · [GitHub Repository](https://github.com/anas94-ba/video-qa)**

![Ask Video](images/image.png)

---

## Key Features

- **Bilingual Experience:** Ask questions and receive answers in Arabic or English.
- **Retrieval-Augmented Generation (RAG):** Retrieves relevant video segments before generating answers.
- **Timestamp Citations:** Answers include clickable timestamps linked to the original video.
- **Automatic Transcription Fallback:** Uses Gemini transcription when YouTube captions are unavailable.
- **Semantic Search:** Retrieves relevant content using Gemini embeddings and cosine similarity.
- **Local Embedding Cache:** Avoids unnecessary reprocessing of previously indexed videos.
- **Error Handling:** Structured API errors, localized messages, and retry mechanisms for supported transient failures.
- **Docker Support:** Containerized deployment using Docker.
- **Evaluation Harness:** Measures retrieval, citations, refusals, prompt-injection resistance, latency and estimated cost on a question set (`eval/`).
- **Offline Demo Mode:** Runs with bundled sample transcripts and no API key.
- **Abuse Protection:** Per-IP rate limits and a maximum video length.

## Technology Stack

| Category | Technologies |
|---|---|
| Backend | Python, FastAPI |
| LLM | Google Gemini API |
| Embeddings | Gemini Embeddings |
| Retrieval | NumPy, Cosine Similarity |
| Video Processing | YouTube Transcript API, yt-dlp, FFmpeg |
| Testing | Pytest |
| Evaluation | Custom harness (`eval/`) |
| Deployment | Docker, Ghaymah Cloud |

## Architecture

Ask Video follows a Retrieval-Augmented Generation (RAG) architecture.

```text
              YouTube URL
                   |
                   v
          Transcript Extraction
                   |
            +------+------+
            |             |
         Captions    Audio Fallback
                         |
                       Gemini
            |             |
            +------+------+
                   |
                   v
              Text Chunking
              (~45 seconds)
                   |
                   v
             Gemini Embeddings
                   |
                   v
              Local Cache
                   |
                   v
             User Question
                   |
                   v
             Query Embedding
                   |
                   v
          Cosine Similarity Search
                   |
                   v
          Top 6 Relevant Chunks
                   |
                   v
               Gemini API
                   |
                   v
          Context-Grounded Answer
                   |
                   v
            Timestamp Citations
```

## How It Works

### 1. Video Ingestion

The user submits a YouTube URL.

- Retrieves timestamped captions using `youtube-transcript-api`.
- If captions are unavailable, downloads the audio using `yt-dlp` and FFmpeg.
- Uses Gemini to transcribe the audio.
- Deletes the temporary downloaded audio file after transcription.

### 2. Text Chunking

The extracted transcript is divided into approximately 45-second segments.

Each chunk retains its original starting timestamp to support source references and timestamp navigation.

### 3. Embedding Generation

- Generates embeddings using the Gemini API.
- Stores embeddings and associated metadata in local files.
- Uses NumPy for vector operations.
- Reuses cached embeddings to avoid unnecessary API calls.

### 4. Semantic Retrieval

When a user asks a question:

- Generates an embedding for the question.
- Calculates cosine similarity against indexed video chunks.
- Retrieves the six most relevant chunks.
- Passes the retrieved context to Gemini.

### 5. Answer Generation and Citations

Gemini generates an answer in the language of the user's question.

The application provides timestamp references in `[MM:SS]` format and validates cited timestamps against the original indexed chunks before returning the response.

## Engineering & Reliability

The application includes several mechanisms designed to improve reliability:

- Structured API error responses with meaningful error codes.
- Automatic retries for supported transient API failures.
- Validation of user requests and video URLs.
- Detection and rebuilding of corrupted cache files.
- Localized error messages for Arabic and English users.
- Pytest-based automated testing.
- Validation of generated timestamp citations against indexed source segments.
- Per-IP rate limits on indexing and questions, and a maximum video length.
- Embedding caches that record the model and chunk size and are rebuilt when either changes.
- An evaluation harness (`eval/`) that measures retrieval, citations, refusals, prompt-injection resistance, tokens and estimated cost.
- Offline demo mode with sample transcripts, so the app and the tests run without an API key.

## Live Deployment

The application is deployed as an MVP on Ghaymah Cloud.

**Live Application:**  
https://video-qa-http-2e832e6a.hosted.cumin.dev/

## Getting Started

### Requirements

- Python 3.10+
- Google Gemini API key

### Clone the Repository

```bash
git clone https://github.com/anas94-ba/video-qa.git
cd video-qa
```

### Run Locally

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
uvicorn app.main:app --reload
```

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload
```

Add your Gemini API key to the `.env` file according to `.env.example`.

Open the application:

http://127.0.0.1:8000

### Configuration

All settings are optional environment variables (put them in `.env`; see `.env.example`).

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | none | Required unless `DEMO_MODE=1` |
| `GEMINI_CHAT_MODEL` | `gemini-3.5-flash-lite` | Model that writes the answers |
| `GEMINI_EMBED_MODEL` | `gemini-embedding-001` | Embedding model |
| `CHUNK_SECONDS` | `45` | Seconds of transcript per chunk |
| `TOP_K` | `6` | Chunks retrieved per question |
| `MAX_VIDEO_MINUTES` | `180` | Longest video accepted (`0` = no limit) |
| `MAX_AUDIO_MINUTES` | `60` | Longest video without captions, which needs audio transcription (`0` = no limit) |
| `RATE_LIMIT_INDEX_PER_HOUR` | `10` | Indexing requests per IP per hour (`0` = off) |
| `RATE_LIMIT_ASK_PER_MINUTE` | `10` | Questions per IP per minute (`0` = off) |
| `TRUST_PROXY` | `0` | Set to `1` only behind one reverse proxy, so the client IP is read from `X-Forwarded-For` |
| `DEMO_MODE` | `0` | `1` runs offline with the bundled sample videos |

### Demo mode (no API key)

Run the app offline with bundled sample transcripts:

```bash
DEMO_MODE=1 uvicorn app.main:app      # Windows PowerShell: $env:DEMO_MODE="1"; uvicorn app.main:app
```

Paste one of these ids instead of a YouTube link:

| Id | Language | Topic |
|---|---|---|
| `demoRagEn01` | English | RAG basics |
| `demoMealAr1` | Arabic | Introduction to MEAL |
| `demoSafety01` | English | Tea brewing, with an injected instruction (used by the evaluation) |

Demo mode uses a hashing embedder and answers by quoting the closest excerpts with their timestamps.
It needs no Gemini key and is meant for trying the UI and for tests; it is not a quality benchmark.
The samples are synthetic transcripts, not real videos, so the YouTube player will not load them.

## Docker Deployment

The application can also be built and run using Docker.

### 1. Build the Image

```bash
docker build -t ask-video .
```

### 2. Run the Container

```bash
docker run -p 8000:8000 --env-file .env -v "$(pwd)/cache:/app/cache" ask-video
```

Open:

http://localhost:8000

**Docker Notes:**

- FFmpeg is included in the Docker image for audio processing when YouTube captions are unavailable.
- The `cache/` directory is mounted to preserve locally stored embeddings across container restarts.
- On Windows PowerShell, replace `$(pwd)` with `${PWD}`.

## API Reference

### Index a Video

`POST /api/index`

**Request:**

```json
{
  "url": "https://www.youtube.com/watch?v=VIDEO_ID"
}
```

**Response:**

```json
{
  "video_id": "...",
  "chunks": 25
}
```

### Ask a Question

`POST /api/ask`

**Request:**

```json
{
  "video_id": "...",
  "question": "What is the main topic?",
  "history": [
    {
      "role": "user",
      "text": "Previous question"
    }
  ]
}
```

**Response:**

```json
{
  "answer": "He explains X [03:25] and then Y [07:10].",
  "sources": [
    {
      "start": 205,
      "label": "03:25",
      "text": "..."
    }
  ],
  "retrieved": [
    "03:25",
    "05:40",
    "07:10"
  ],
  "ranked": [
    { "start": 205, "score": 0.7312 },
    { "start": 400, "score": 0.6841 }
  ],
  "usage": {
    "input_tokens": 671,
    "output_tokens": 35,
    "thinking_tokens": 0,
    "retries": 0
  },
  "timings_ms": {
    "retrieve": 900,
    "generate": 650
  }
}
```

**Response Fields:**

- `answer`: Generated answer with timestamp citations.
- `sources`: Chunks actually cited in the answer, validated against indexed content.
- `retrieved`: All retrieved timestamps provided to the language model.
- `ranked`: The retrieved chunks ordered by similarity, best first, with their cosine score.
- `usage`: Token counts of the chat call and how many retries it needed (`null` in demo mode). Thinking tokens are included in `output_tokens`.
- `timings_ms`: Time spent on retrieval (including embedding the question) and on generating the answer.

### Health Check

`GET /api/health`

```json
{
  "ok": true,
  "gemini_key_configured": true,
  "demo_mode": false
}
```

## Error Handling

All API failures return a structured response:

```json
{
  "error": {
    "code": "ERROR_CODE",
    "message": "Human-readable error message"
  }
}
```

The application handles errors including:

| Error Category | Examples |
|---|---|
| Request Validation | `INVALID_URL`, `INVALID_REQUEST` |
| API Configuration | `MISSING_API_KEY`, `INVALID_API_KEY`, `MODEL_NOT_FOUND` |
| API Availability | `RATE_LIMITED`, `GEMINI_UNAVAILABLE`, `NETWORK` |
| Video Access | `VIDEO_UNAVAILABLE`, `AGE_RESTRICTED`, `YOUTUBE_BLOCKED` |
| Transcription | `EMPTY_TRANSCRIPT`, `DOWNLOAD_FAILED`, `TRANSCRIPTION_FAILED` |
| Retrieval & Processing | `EMBEDDING_FAILED`, `NOT_INDEXED`, `INTERNAL` |
| Limits | `VIDEO_TOO_LONG`, `VIDEO_UNSUPPORTED`, `TOO_MANY_REQUESTS` |
| Demo Mode | `DEMO_ONLY_SAMPLES` |

Supported transient failures are retried automatically.

## Evaluation

`eval/qa.json` holds 25 questions (Arabic and English) over three sample transcripts: direct and
multi-chunk questions, questions with no answer in the video, and prompt-injection attempts. Each
question records the second where its answer lives, so scores stay valid when chunking or retrieval
changes.

```bash
python -m eval.run_eval --demo                         # offline smoke test, numbers are NOT benchmarks
python -m eval.run_eval                                # real Gemini (needs GEMINI_API_KEY); numbers to report
python -m eval.run_eval --top-k 3                      # try another TOP_K
python -m eval.run_eval --chat-model gemini-3.6-flash  # compare chat models
python -m eval.run_eval --repeat 3                     # repeat every question to measure variation
```

Metrics: hit@1/3/k and MRR (retrieval), citation correctness and precision, correct and false
refusals, prompt-injection resistance, latency (p50/p95, split into retrieval and generation), token
usage and estimated cost (prices in `eval/prices.json`). A run stops after 5 failed calls in a row,
for example when a quota is used up. Reports are saved to `eval/results/` (ignored by git); the ones
behind the published numbers are kept in `eval/baselines/`.

Measured results and error analysis: [docs/experiments.md](docs/experiments.md).

## Testing

Run automated tests using Pytest:

```bash
pip install -r requirements-dev.txt
pytest
```

The test suite runs offline in demo mode, so it needs no API key.

## Current Limitations

Ask Video is currently an MVP. Some capabilities are intentionally outside its current scope:

- No user authentication or account management.
- YouTube URLs are currently supported.
- Embeddings are stored locally rather than in a dedicated vector database.
- Advanced production monitoring and distributed tracing are not currently implemented.
- Cache persistence depends on the hosting environment and its storage configuration.
- Rate limits and the in-memory index are per process and reset on restart.
- The evaluation set is small and built on synthetic transcripts, so it cannot tell strong models apart.

## Privacy Considerations

The application uses the Gemini API for embedding generation, transcription, and answer generation.

Google's Gemini API data-handling terms may differ depending on the service and usage tier. Users should avoid submitting sensitive information.

Temporary downloaded audio is deleted after transcription.

## Future Improvements

Potential areas for further development include:

- Dedicated vector database integration.
- Structured logs and a metrics endpoint for monitoring.
- Authentication and user-specific video libraries.
- Advanced retrieval optimization.
- A larger and harder evaluation set, with faithfulness checks.

## License

This project is licensed under the MIT License.