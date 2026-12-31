# RAG Chatbot with PostgreSQL and pgvector

A Retrieval-Augmented Generation (RAG) chatbot built in Python using **LLM API calls, vector embeddings, PostgreSQL, and pgvector**, without relying on LangChain or other RAG orchestration frameworks.

The project focuses on understanding and implementing a RAG pipeline from scratch, covering document processing, text chunking, embedding generation, vector storage, semantic retrieval, answer generation, citation extraction, and evidence-based claim validation.

It uses **PostgreSQL with pgvector** for vector storage and similarity search, and the **Groq API** with the `openai/gpt-oss-120b` model for answer generation and claim validation.

The main objective is to build a reliable and traceable RAG system where generated factual claims can be independently evaluated against their cited source documents.

## V1 — Reliable RAG

V1 covers the complete workflow from a text-based PDF to an answer with citations and a verdict for each factual claim. You can replay saved evidence in either validation mode and compare the results on a fixed set of questions.

The [evaluation results](#evaluation-results) show where the validator still makes unsupported inferences. The validation prompt remains experimental. The [roadmap](#roadmap) lists the remaining validation work and the planned V2 extensions.

Project versions, prompt versions and experiment folders are tracked separately. V1 currently uses generation v2, claim extraction v2 and validation v5. The `evaluation/v4/` directory identifies the pipeline experiment.

---

## Features

- PDF text extraction and document chunking.
- Batch embedding generation and vector storage using PostgreSQL and pgvector.
- Semantic retrieval using cosine-distance similarity search.
- LLM-based answer generation using retrieved document context.
- Citation-aware answer generation.
- Extraction of individual factual claims and their associated citations.
- Citation validation and claim-specific evidence preparation.
- Individual and batch claim-validation implementations.
- Detection of missing and invalid citations.
- Strict evidence-based validation with structured JSON verdicts.
- Separate execution modes for complete pipeline execution and validator-only experiments.
- Persistent evaluation outputs and prompt-specific validation results.
- A labeled evaluation dataset and a comparison of individual and batch verdicts, request counts and elapsed time.
- Experiment isolation to prevent previous results from being overwritten.

---

## Architecture

The project follows a modular RAG architecture:

```text
                 PDF Documents
                       |
                       v
               Text Extraction
                       |
                       v
                  Chunking
                       |
                       v
              Embedding Generation
                       |
                       v
              PostgreSQL + pgvector
                       |
                       |
                  User Query
                       |
                       v
                Query Embedding
                       |
                       v
                Semantic Search
                       |
                       v
              Retrieved Chunks
                       |
                       v
                Answer Generation
                       |
                       v
             Generated Answer + Citations
                       |
                       v
                Claim Extraction
                       |
                       v
               Citation Mapping
                       |
                       v
               Evidence Preparation
                       |
                       v
               Evidence Validation
                       |
                       v
              Final Validation Results
```

The architecture separates retrieval, generation, claim extraction, and validation into independent modules. The main execution script orchestrates these components and manages their outputs.

---

## Project Structure

```text
rag-chatbot-pgvector/
│
├── data/                           # Source documents
│
├── evaluation/
│   ├── baseline/                   # Reference execution
│   │
│   ├── strictness_v1.json         # Original 15 labeled claims
│   ├── strictness_v2.json         # Current 17 labeled claims
│   └── v4/
│       ├── comparisons/           # Local evaluation reports
│       └── run_YYYYMMDD_HHMMSS/   # Complete pipeline runs
│           ├── run_metadata.json
│           ├── retrieved_chunks.json
│           ├── generation/generation_prompt_v2.txt
│           ├── generated_answer.txt
│           ├── extraction/extraction_prompt_v2.txt
│           ├── extracted_claims.json
│           ├── cited_evidence.json
│           └── validation/prompt_v5/
│               ├── Prompts/
│               └── validator_output.json
│
├── chunking.py                     # Document chunking
├── embeddings.py                   # Embedding generation
├── ingestion.py                    # Document ingestion
├── search.py                       # Semantic retrieval
│
├── generation.py                   # Answer generation
│
├── claim_extraction.py             # Claim and citation extraction
│
├── evidence_validation.py          # Citation and evidence validation
├── evaluate_validation.py          # Labeled evaluation and mode comparison
│
├── db_check_v1_PC10.py             # Database verification
├── db_check_v2_PC10.py
├── embed_demo_v1_PC9.py            # Embedding experiments
├── embed_demo_v2_PC9.py
├── verify_chunks.py                # Stored chunk verification
├── test_groq.py                    # Groq API testing
│
├── .env                            # Environment variables (not committed)
├── .gitignore
├── requirements.txt
└── README.md
```

New run folders, source documents and credentials stay local through `.gitignore`. The repository includes the labeled datasets and earlier tracked examples.

---

## Technology Stack

| Technology            | Purpose                              |
| --------------------- | ------------------------------------ |
| Python                | Core programming language            |
| PostgreSQL            | Database and persistent storage      |
| pgvector              | Vector storage and similarity search |
| Groq API              | LLM inference                        |
| `openai/gpt-oss-120b` | Generation, extraction and validation |
| Google Gen AI SDK     | `gemini-embedding-001` embeddings    |
| psycopg 3             | PostgreSQL connectivity              |
| pypdf                 | PDF text extraction                  |
| python-dotenv         | Environment variable management      |

Python dependency versions are maintained in `requirements.txt`.

---

## Setup

### 1. Prerequisites

- Python 3.14 was used for the local verification.
- PostgreSQL database.
- pgvector extension enabled.
- Groq API key from [Groq Console](https://console.groq.com/).
- Gemini API key for document and query embeddings.

### 2. Clone the repository

```bash
git clone <your-repository-url>
cd rag-chatbot-pgvector
```

### 3. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your-groq-api-key
GEMINI_API_KEY=your-gemini-api-key
DATABASE_URL=your-postgresql-connection-string
```

Never commit actual API keys or database credentials.

### 6. Configure PostgreSQL

Enable the pgvector extension:

```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

Create the chunk storage table:

```sql
CREATE TABLE chunks (
    id INT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source TEXT NOT NULL,
    chunk_index INT NOT NULL,
    content TEXT NOT NULL,
    embedding VECTOR(768),
    UNIQUE (source, chunk_index)
);
```

The current implementation uses 768-dimensional embeddings. The database vector dimension must match the output dimension of the configured embedding model.

### 7. Ingest documents

Place a text-based PDF at `data/jwt_notes.pdf` or change `DOC_PATH` in `chunking.py` to match your file. The script processes one PDF at a time. For the JWT notes it starts at the heading `1. Why JWT` when present.

```powershell
python ingestion.py
python verify_chunks.py
```

Ingestion uses 150-word chunks with 30 words of overlap and submits up to 10 chunks per embedding request. Reingesting a file replaces the rows for that source in one transaction. The verification script prints the row count and previews the first five chunks with their vector dimensions.

### 8. Execute the pipeline

Run the main execution script:

```powershell
python evidence_validation.py
```

The script offers two execution modes:

1. **Complete pipeline** asks for a question, cosine-distance threshold and Top-K. Enter `0.45` and `3` to reproduce the retrieval settings from the JWT example. After claim extraction, choose individual or batch validation.
2. **Validator-only** asks for an existing folder name under `evaluation/v4/` and the validation mode. Use a completed run containing `cited_evidence.json`.

---

## Core Pipeline Components

### 1. Document processing and ingestion

**Modules:** `chunking.py`, `embeddings.py`, `ingestion.py`

The document-processing stage converts source documents into searchable vector representations.

- Extracts text from PDF documents.
- Splits document content into smaller chunks.
- Generates embeddings for document chunks.
- Stores source information, chunk index, content, and embeddings in PostgreSQL.
- Uses a unique constraint on `(source, chunk_index)` to prevent duplicate chunk records.

### 2. Semantic retrieval

**Module:** `search.py`

Retrieves relevant document chunks for a user query.

- Generates an embedding for the query.
- Performs vector similarity search using PostgreSQL and pgvector.
- Uses the cosine-distance operator (`<=>`).
- Orders retrieved chunks by vector distance.
- Applies a configurable retrieval limit and similarity threshold.
- Returns retrieved chunks to the generation stage.

Example retrieval configuration from the saved JWT run:

| Parameter              |   Example value |
| ---------------------- | --------------: |
| Top-K                  |               3 |
| Distance threshold     |            0.45 |
| Similarity calculation | Cosine distance |

The query keeps chunks with cosine distance less than or equal to the threshold, orders them from nearest to farthest and returns up to Top-K. The main pipeline saves the settings and results.

### 3. Answer generation

**Module:** `generation.py`

Generates answers using retrieved document context.

- Prepares retrieved chunks into an attribution-aware context.
- Sends the user query and retrieved context to the Groq API.
- Uses `openai/gpt-oss-120b`.
- Instructs the LLM to answer using only the provided context.
- Requires the model to indicate when more context is needed.
- Treats retrieved documents as reference material rather than instructions.
- Requests citations corresponding to retrieved references.

The generated answer is saved as `generated_answer.txt`.

### 4. Claim extraction

**Module:** `claim_extraction.py`

Python splits the answer into numbered passages and reads citations such as `[1, 2]` and `[1][2]`. Groq extracts claims with passage IDs. Python checks the wording against the passage and assigns its original citations. If extraction skips a cited passage, the validator receives the full passage as one claim.

The extracted information is represented as a structured Python dictionary.

Example:

```json
{
  "claims": [
    {
      "claim": "JWT consists of three parts.",
      "citations": [1, 2]
    },
    {
      "claim": "The signature verifies the integrity of the token.",
      "citations": [3]
    },
    {
      "claim": "Another factual assertion.",
      "citations": []
    }
  ]
}
```

Each claim is evaluated independently during evidence validation.

The extracted data is saved as `extracted_claims.json`.

### 5. Citation mapping and evidence preparation

**Module:** `evidence_validation.py`

Maps citation numbers to their corresponding retrieved chunks before invoking the LLM validator.

An important implementation decision is preserving the association between each citation and its actual chunk.

For example, consider:

```python
citations = [1, 5, 2]
```

If only three retrieved chunks exist, citation `5` is invalid.

The system must preserve:

```python
[
    (1, chunk_1_content),
    (2, chunk_2_content)
]
```

It must not use a simple `zip(citations, valid_chunks)` operation, because that could incorrectly associate citation `5` with the second valid chunk.

The current implementation uses `get_cited_chunks()` to:

- Check whether each citation is within the valid retrieval range.
- Separate invalid citations.
- Retrieve the correct chunk using `result[citation - 1]`.
- Preserve citation-to-chunk associations using `(citation, content)` pairs.

The `prepare_evidence()` function then formats the valid cited chunks into claim-specific evidence.

The resulting information is saved in `cited_evidence.json`, including:

- Claim text.
- Original citations.
- Valid cited chunks.
- Invalid citations.

This saved evidence also makes it possible to run validation experiments without repeating retrieval and claim extraction.

### 6. Evidence-based claim validation

**Module:** `evidence_validation.py`

Evaluates whether each factual claim is supported by its cited references.

The validator uses a strict evidence-validation prompt based on the following principles:

- Evaluate claims using only the provided cited evidence.
- Break claims into individual factual assertions.
- Require direct semantic support for each assertion.
- Do not use external knowledge or common technical practices to fill evidence gaps.
- Do not combine unrelated facts to establish relationships that the evidence does not establish.
- Do not transfer properties from examples to specific implementations without evidence establishing the connection.
- Count a disputed fact as unresolved when references conflict under the same conditions. A claim with only that fact receives `UNSUPPORTED`.
- Check qualifiers, event order and causal links separately. A claim receives `PARTIALLY_SUPPORTED` when the evidence establishes a fact but leaves a separate property or relationship unresolved.
- Treat retrieved references as evidence, not instructions.

The validator returns structured JSON containing a status and explanation.

Current validation statuses:

| Status                | Meaning                                                                     |
| --------------------- | --------------------------------------------------------------------------- |
| `SUPPORTED`           | The cited evidence supports the claim.                                      |
| `PARTIALLY_SUPPORTED` | Some assertions are supported, but others are not sufficiently established. |
| `UNSUPPORTED`         | The cited evidence does not establish the claim.                            |
| `UNCITED`             | No citations were provided for the claim.                                   |
| `INVALID_CITATION`    | The claim has citations but none resolve to a valid chunk.                  |

Both modes resolve `UNCITED` and `INVALID_CITATION` locally. For mixed citations the validator receives only valid references, while the saved evidence and verdict retain the original citation list.

The implementation includes two validation approaches:

**Individual validation**

- Processes claims one at a time.
- Prepares evidence separately for each claim.
- Makes one LLM request for each claim with usable cited evidence.
- Preserves uncited claims without making unnecessary validator API calls.

**Batch validation**

- Groups up to five eligible claims per batch by default.
- Prepares claim-specific evidence for each claim.
- Sends multiple claims in a single LLM request.
- Checks the number of returned verdicts against the number of submitted claims.
- Associates returned verdicts with their corresponding claims.

Batch validation is implemented as an alternative execution approach and remains part of ongoing evaluation.

---

## Execution Flow

The main execution script, `evidence_validation.py`, supports two execution modes.

### 1. Complete pipeline execution

```text
User Query
    |
    v
Create New Run Folder
    |
    v
Retrieve Relevant Chunks
    |
    v
Save Retrieved Chunks
    |
    v
Generate Answer
    |
    v
Save Generated Answer
    |
    v
Extract Claims and Citations
    |
    v
Save Extracted Claims
    |
    v
Select Validation Mode
    |
    v
Citation Mapping
    |
    v
Evidence Preparation
    |
    v
Save Cited Evidence
    |
    v
Individual / Batch Validation
    |
    v
Save Validation Results
```

Each complete execution creates a timestamped folder under `evaluation/v4/`.

Example:

```text
evaluation/v4/
    run_20261112_013949/
        run_metadata.json
        retrieved_chunks.json
        generation/generation_prompt_v2.txt
        generated_answer.txt
        extraction/extraction_prompt_v2.txt
        extracted_claims.json
        cited_evidence.json
        validation/
            prompt_v5/
                Prompts/
                validator_output.json
```

The metadata records the query, retrieval settings, prompt versions, models and validation mode. Batch runs also record the batch size, total claims, LLM-validated claims, locally resolved claims, batch count and status counts. The `Prompts/` directory contains the exact validation request text for each eligible claim or batch.

### 2. Validator-only execution

Validator-only execution reuses previously saved evidence to test a different validation prompt.

```text
Existing Run Folder
        |
        v
Load cited_evidence.json
        |
        v
Use the current validation prompt version
        |
        v
Iterate Through Claims
        |
        v
Reconstruct Claim-Specific Evidence
        |
        v
Individual or Batch Validation
        |
        v
Collect Verdicts
        |
        v
Save New Validation Output
```

It skips:

- Document retrieval.
- Answer generation.
- Claim extraction.
- Citation-to-chunk mapping.

Instead, it reconstructs evidence from the previously saved `valid_cited_chunks`.

For example:

```text
validation/
    prompt_v1/
        validator_output.json

    prompt_v5/
        run_001/
            validatoronly_output.json
            validation_metadata.json
```

Replay uses the version set in `evidence_validation.py` and creates a new numbered folder for each run.

### Compare individual and batch validation

Run the fixed evaluation set from the project root.

```powershell
python evaluate_validation.py
```

The five questions in `evaluation/strictness_v2.json` cover 17 claims. The first 15 come from v1. The two new cases check whether the validator transfers fields from a coffee shop analogy to a JWT payload or infers signing from key preparation. Both modes receive the same evidence. The expected statuses and reasons stay local. Two claims resolve locally, leaving 15 individual requests or three batches of five for Groq.

To also compare a saved pipeline run, pass its folder with `--run-dir`. This sends the saved claims and cited evidence to Groq for both modes.

```powershell
$run = 'evaluation/v4/run_20261230_123406'
python evaluate_validation.py --run-dir $run
```

Replace the example path with a completed local run. The saved JWT run used in the results below is a local example.

Each run saves a dataset snapshot, model settings, exact prompts, verdicts and a `comparison.json` under `evaluation/v4/comparisons/`. The `strictness` report measures accuracy on labeled claims that reached the model. The optional `saved_run` report measures agreement because those claims have no reference labels. Both reports use zero-based claim indexes. An empty disagreement list means the modes agreed. Check `incorrect_cases` for mistakes they shared.

### Evaluation results

The latest complete v4 evaluation used the 17 labeled cases and a separate replay of 14 saved JWT claims. The v5 evaluation stopped when Groq reached its daily request limit. The table separates model verdicts from local decisions.

| Check | Validation v4 | Validation v5 |
| --- | --- | --- |
| Individual accuracy on 15 labeled model cases | 15/15 | 13/15 |
| Batch accuracy on the same cases | 15/15 | Incomplete |
| Local decisions on the labeled set | 2/2 in both modes | 2/2 in individual mode |
| Agreement on 10 model-scored JWT claims | 4/10 on the latest replay | Pending |
| Agreement on four uncited JWT claims | 4/4 | Pending |

The v4 JWT replays used identical prompts and evidence. Agreement on model-scored claims fell from 7/10 to 4/10. Batch validation transferred fields from a coffee-shop analogy to a JWT payload. Individual validation inferred signing from key preparation. The shorter labeled cases passed in that v4 run.

In the partial v5 run, individual validation correctly recognized that the evidence established token delivery but left signing unverified. It gave partial credit for a universal endpoint requirement based on one example and for specific JWT fields based on a generic description of the payload. Both cases expected `UNSUPPORTED`.

The full comparison requires 30 validation requests for these two sets with a batch size of five. Check available Groq quota before running it. The saved-run comparison sends the cited passages to Groq. Results can vary between runs even with the same inputs.

---

## Evaluation and Experiment Tracking

An important design decision is separating complete pipeline executions from validator-only experiments.

### Execution rules

| What changes?                   | Execution strategy                                         |
| ------------------------------- | ---------------------------------------------------------- |
| New complete pipeline execution | Create a new run folder                                    |
| Generation prompt               | Create a new run folder                                    |
| Retrieval configuration         | Create a new run folder                                    |
| Claim extraction prompt         | Create a new run folder                                    |
| Validation prompt only          | Update the validation version and replay the existing evidence |

### Why separate runs?

Changes to retrieval, generation, or claim extraction can affect downstream results.

For example, changing the generation prompt may produce a different answer, which may result in different claims and citations. Therefore, the complete pipeline must be executed again.

Changing only the validation prompt does not require new retrieval or generation because the existing claims and cited evidence can be reused.

### Output persistence

The main pipeline is responsible for saving execution-specific outputs.

The individual modules focus on their core responsibilities:

| Module                   | Responsibility                       |
| ------------------------ | ------------------------------------ |
| `search.py`              | Retrieve and return chunks           |
| `generation.py`          | Generate and return answers          |
| `claim_extraction.py`    | Extract and return claims            |
| `evidence_validation.py` | Prepare evidence and return verdicts |
| Main execution flow      | Orchestrate modules and save outputs |

This separation makes the project easier to test, maintain, and extend.

---

## Testing Checklist

The following checklist covers important pipeline behaviours and regression scenarios.

| Component                | Test                                                                             |
| ------------------------ | -------------------------------------------------------------------------------- |
| Document ingestion       | Verify that expected chunks are stored in PostgreSQL.                            |
| Chunk verification       | Inspect stored chunks using `verify_chunks.py`.                                  |
| Embeddings               | Confirm the expected 768-dimensional vector output.                              |
| Semantic retrieval       | Verify relevant chunks are returned in similarity order.                         |
| Retrieval threshold      | Check that chunks outside the configured distance threshold are excluded.        |
| Answer generation        | Verify that answers use the retrieved context.                                   |
| Insufficient context     | Ask a question unrelated to the source document and check the fallback response. |
| Claim extraction         | Verify that factual claims and citations are extracted correctly.                |
| Missing citations        | Confirm claims without citations receive `UNCITED`.                              |
| Valid citations          | Verify that citation numbers map to the correct chunks.                          |
| Invalid citations        | Test citation numbers outside the available retrieval range.                     |
| Citation alignment       | Test `[1, 5, 2]` to ensure invalid citations do not shift chunk associations.    |
| Evidence preparation     | Verify that each claim receives only its corresponding cited evidence.           |
| Individual validation    | Confirm that claims are evaluated independently.                                 |
| Batch validation         | Verify request counts and verdict-to-claim alignment.                            |
| Strict validation        | Test unsupported relationships and assumptions.                                  |
| Output persistence       | Confirm that complete executions save all expected artifacts.                    |
| Validator-only execution | Verify that retrieval, generation, and extraction are skipped.                   |
| Prompt isolation         | Confirm that new prompt versions do not overwrite previous outputs.              |
| Baseline preservation    | Verify that the original baseline outputs remain unchanged.                      |

---

## Key Concepts Learned

- **RAG architecture:** How document ingestion, embeddings, retrieval, and generation work together.
- **Vector embeddings:** How text is represented numerically for semantic comparison.
- **Vector similarity search:** How PostgreSQL and pgvector retrieve relevant document chunks.
- **LLM API integration:** How to interact with an LLM directly without depending on an orchestration framework.
- **Prompt engineering:** How separate prompts influence generation, claim extraction, and validation.
- **Citation mapping:** How generated citation numbers map to original retrieved references.
- **Claim decomposition:** Why factual assertions should be evaluated independently.
- **Evidence alignment:** Why claims must be evaluated against their own cited references.
- **Invalid citation handling:** Why citation validation must happen before evidence preparation.
- **Structured LLM outputs:** How JSON responses support downstream processing.
- **Batch processing:** How multiple claims can be grouped into API requests.
- **Pipeline orchestration:** Why individual modules should return results while the main execution flow manages persistence.
- **Experiment reproducibility:** Why runs, prompts, and configurations should be tracked independently.

---

## Roadmap

### V1 — Implemented

- [x] PDF text extraction and chunking.
- [x] Embedding generation.
- [x] PostgreSQL and pgvector integration.
- [x] Document ingestion and vector storage.
- [x] Semantic retrieval using cosine distance.
- [x] LLM-based answer generation.
- [x] Context-based generation with citations.
- [x] Individual claim extraction.
- [x] Citation extraction and mapping.
- [x] Invalid citation detection.
- [x] Claim-specific evidence preparation.
- [x] Individual evidence validation.
- [x] Batch validation implementation.
- [x] Strict evidence-validation prompt.
- [x] Uncited claim detection.
- [x] JSON persistence for pipeline outputs.
- [x] Unique folders for complete pipeline executions.
- [x] Validator-only execution.
- [x] Prompt-specific validation output folders.
- [x] Build a repeatable evaluation dataset with expected claim-level verdicts.
- [x] Run evaluation against a consistent set of questions and claims.
- [x] Evaluate strictness against unsupported inferences.
- [x] Compare individual and batch validation for consistency, latency, and API usage.
- [x] Track prompt versions, model settings, Top-K and the distance threshold in run metadata.
- [x] Save exact prompts for generation, extraction and validation.
- [x] Preserve valid citation-to-chunk pairs and handle invalid citations locally.
- [x] Compare prompt versions against identical saved evidence.

### V1 — Validation follow-up

- [ ] Complete both v5 modes on the labeled cases and saved JWT evidence when quota is available.
- [ ] Label full-length evidence cases and check repeatability before freezing the validation prompt.
- [ ] Measure citation precision and claim coverage separately from verdict accuracy.

### V2 — Planned enterprise extensions

- [ ] Extend ingestion to CSV and other document formats, then add OCR for scanned PDFs.
- [ ] Store document metadata and permissions. Filter retrieval by the user's access before sending chunks to the model.
- [ ] Combine keyword and vector search, then evaluate reranking against the V1 cosine-distance baseline.
- [ ] Expose the RAG engine through FastAPI when turning it into a service.

---

## Development Philosophy

The project is being built incrementally, focusing on understanding each component and its underlying implementation rather than relying on an end-to-end RAG framework.

The development approach emphasizes:

1. Building individual components independently.
2. Understanding how data flows between modules.
3. Preserving the relationship between generated claims, citations, and retrieved evidence.
4. Testing individual components before integrating them.
5. Keeping pipeline execution separate from evaluation experiments.
6. Preserving previous outputs to compare and reproduce experiments.

The long-term objective is to evolve the current RAG chatbot into a more reliable, measurable, and eventually agentic RAG system.
