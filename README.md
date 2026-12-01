# AutoFill

**AutoFill** is an AI-assisted web application that fills arbitrary blank forms (**PDF**, **DOC/DOCX**, **XLSX/XLSM/XLS**, **PNG/JPG**) using data extracted from user source documents (**scanned PDFs, images, DOCX/DOC, XLSX/XLSM/XLS, CSV, or pasted text**). Form layouts are never hardcoded—every target field is discovered at runtime.

---

## Tech Stack

- **Backend & API**: Python 3.12, FastAPI, Uvicorn, Pydantic v2, `pydantic-settings`, `httpx`
- **OCR & Computer Vision**: PyMuPDF (`fitz`), OpenCV (`cv2`), PaddleOCR (`PaddleOCR` & `PPStructureV3`), Pillow
- **Document Parsing & Writing**: `pypdf`, `reportlab`, `python-docx`, `openpyxl`, LibreOffice (`soffice` headless, optional for `.doc`/`.xls` conversion and rendered DOCX/XLSX PDF previews)
- **Matching & Validation**: `rapidfuzz` (fuzzy label & snippet grounding), Verhoeff checksum (Aadhaar), regex/format validators
- **LLM Integration**: Any OpenAI-compatible `/chat/completions` API (**OpenAI**, **Groq**, etc.) with structured JSON outputs, exponential-backoff retries, validation repair retry, and per-call token/cost logging (`logs/llm_calls.jsonl`)
- **Frontend**: React 18, TypeScript, Vite, Tailwind CSS, Lucide Icons

---

## How It Works (5-Stage Pipeline)

1. **Stage 1 — Source Reading & OCR (`app/readers/`)**
   - **PDF & Images (`pdf_ocr.py`)**: Renders PDF pages at 300 DPI via PyMuPDF. Pages with a real text layer (`> 50` chars) extract words + bounding boxes directly; scanned pages run OpenCV preprocessing (grayscale, Hough/`minAreaRect` deskew, denoising) followed by PaddleOCR / PP-Structure to produce reading-order `layout_text` and markdown tables.
   - **Word (`docx_reader.py`)**: Converts `.doc` to `.docx` via `soffice` and extracts paragraphs and tables in exact document order.
   - **Spreadsheets (`xlsx_reader.py`)**: Unmerges merged cells with value propagation, reads all sheets (including hidden), detects Excel serial dates and numbers stored as text, and emits compact grid text (`A1: "Name" | B1: "Rahul"`).
   - **Text (`readers/__init__.py`)**: Reads `.txt` or pasted manual source notes directly.

2. **Stage 2 — Classification, Fact Extraction & Profile Merge (`app/extract/`)**
   - **Classifier (`classifier.py`)**: Classifies each source (`aadhaar`, `pan`, `passport`, `marksheet`, `bank_statement`, `invoice`, `resume`, `form_filled`, `spreadsheet_records`, `other`) using first-page `layout_text` only.
   - **Extractor (`facts.py`)**: Extracts typed `Fact` objects mapped to the controlled vocabulary (`app/vocab.py`, `app/synonyms.json` supporting English, Hindi, and Bengali) or `other:<snake_case_label>`. Fuzzy-matches snippets back to OCR bounding boxes or Excel cell refs, triggers the vision model when average OCR confidence `< 0.8`, and splits multi-row tabular spreadsheets into one `Profile` per row.
   - **Merge & Derive (`merge.py`)**: Normalizes whitespace, casing, IDs, and dates; flags conflicting values across documents (`conflict=True` with all candidates); and derives `first_name`/`middle_name`/`last_name`, `age`, and `city`/`state`/`pincode` (preserving parent `SourceRef`).

3. **Stage 3 — Runtime Blank-Form Discovery (`app/analyzers/`)**
   - **PDF / Image (`pdf_form.py`)**: Extracts AcroForm widgets (`text`, `checkbox`, `radio`, `dropdown`, `comb`, `signature`) with nearest left/above labels. For flat/scanned PDFs, renders at 200 DPI, detects blank lines, empty boxes, checkboxes, and comb boxes with OpenCV, draws numbered red **Set-of-Marks** boxes, and uses the vision model + geometry sanity checks across pages in parallel (`asyncio`). Marks signature/stamp/photo/office-use/declaration areas `skip=True`.
   - **Word (`docx_form.py`)**: Locates `w:sdt` content controls, legacy form fields, empty table cells adjacent to labels, and inline placeholders (`____`, `....`, `☐`, `{{name}}`, `<<name>>`, trailing `:`).
   - **Excel (`xlsx_form.py`)**: Detects form vs. table (`TableTarget`) layouts, list data validations, formulas (`skip="formula"`), sheet protection, and merged parent+sub-label groups (e.g., `Name > First / Middle / Last`), recording `label_cell`, `value_cell`, `parent_label_cell`, and `value_merged_range`.

4. **Stage 4 — Layered Mapping, Transforms & Validation (`app/mapping/`)**
   - **Layer 1 (Exact)**: Matches `semantic_type`, always resolving `first/middle/last` name via `transform.split_name`.
   - **Feedback Memory (`memory.py`)**: Consults `data/memory.json` (`{normalized_label -> semantic_type}`) before Layer 2.
   - **Layer 2 (Synonyms / Fuzzy)**: Matches English/Hindi/Bengali synonyms and `rapidfuzz` `token_set_ratio >= 88`.
   - **Layer 3 (LLM Leftovers)**: Batches unresolved fields by section (`<= 15`/call), rejects answers without valid `source_fact_ids`, and performs one targeted retry on validation errors.
   - **Transforms & Validation (`transform.py`, `validate.py`)**: Formats dates (`DD/MM/YYYY`, `DDMMYYYY` combs, day/month/year splits), matches gender/yes-no options, normalizes 10-digit mobiles, validates PAN/pincode/IFSC/email/Verhoeff Aadhaar checksum/max_len, and flags duplicate non-empty values within the same section as `review`.

5. **Stage 5 — Form Filling & 4-Step Web UI (`app/writers/`, `frontend/`)**
   - **PDF (`pdf_writer.py`)**: Updates AcroForm widget values + appearance streams, or renders auto-shrunk text, comb characters, and `X` marks with `reportlab` and merges overlays via `pypdf`.
   - **Word (`docx_writer.py`)**: Replaces placeholders/SDTs/table cells in place preserving first-run formatting and toggling `☐` → `☒`.
   - **Excel (`xlsx_writer.py`)**: Snapshots the workbook before writing, writes only to unpopulated `value_cell` anchors (refusing label or occupied cells as `review`), formats IDs as `@` text and amounts/EMI/interest as real numbers, refuses protected sheets, and aborts if a post-write diff finds any unexpected cell change.
   - **Frontend (`frontend/`)**: 4-step React + Tailwind stepper (**Sources → Review data → Form → Fill & review**) with SSE live progress, conflict resolution, source crop inspection, form field editing, and filled download.

---

## Project Layout

```
autofill/
  backend/
    app/
      main.py            # FastAPI app, REST & SSE endpoints, 24h cleanup, PII masking
      config.py          # pydantic-settings .env configuration (OpenAI & Groq support)
      models.py          # SourceRef, Fact, FormField, Mapping, FactConflict, Profile
      llm.py             # Structured & vision LLM wrapper with retries and JSONL logging
      vocab.py           # Controlled semantic vocabulary & EN/HI/BN matching
      synonyms.json      # English, Hindi & Bengali synonym dictionary
      store.py           # Session storage under data/<id>/{uploads,logs,output}
      readers/           # pdf_ocr.py, docx_reader.py, xlsx_reader.py
      extract/           # classifier.py, facts.py, merge.py
      analyzers/         # pdf_form.py, docx_form.py, xlsx_form.py
      mapping/           # mapper.py, transform.py, validate.py, memory.py
      writers/           # pdf_writer.py, docx_writer.py, xlsx_writer.py
    tests/               # pytest unit & end-to-end tests
  frontend/              # React + Vite + Tailwind 4-step UI
  data/                  # Runtime session files & feedback memory (gitignored)
  .env.example
  run.ps1 / run.bat
```

---

## Setup & Configuration

1. **Create `.env` from `.env.example`**
   ```powershell
   cd d:\autofill
   Copy-Item .env.example .env
   ```

   - **Using Groq:**
     ```env
     OPENAI_API_KEY=gsk_your_groq_key
     OPENAI_BASE_URL=https://api.groq.com/openai/v1
     LLM_MODEL=openai/gpt-oss-120b
     VISION_MODEL=meta-llama/llama-4-scout-17b-16e-instruct
     ```
   - **Using OpenAI:**
     ```env
     OPENAI_API_KEY=sk-your_openai_key
     OPENAI_BASE_URL=https://api.openai.com/v1
     LLM_MODEL=gpt-4o-mini
     VISION_MODEL=gpt-4o-mini
     ```
   - Optional: set `SOFFICE_PATH` if LibreOffice is installed outside `PATH`.

2. **Install dependencies (first time only)**
   ```powershell
   cd d:\autofill\backend
   pip install -r requirements.txt

   cd d:\autofill\frontend
   npm install
   ```

---

## How to Run

### Option 1 — Single Command (Windows)
- **PowerShell:**
  ```powershell
  cd d:\autofill
  .\run.ps1
  ```
- **CMD / Explorer:** double-click or run `run.bat`.

### Option 2 — Two Terminals
- **Terminal 1 (Backend API on port `8000`):**
  ```powershell
  cd d:\autofill\backend
  python -m uvicorn app.main:app --port 8000
  ```
- **Terminal 2 (Frontend UI on port `5173`):**
  ```powershell
  cd d:\autofill\frontend
  npm.cmd run dev
  ```

### Use the App
1. Open **http://localhost:5173** in your browser.
2. **Step 1 (Sources)**: Drag & drop source files (PDF, PNG/JPG, DOCX/DOC, XLSX/XLSM/XLS, CSV, TXT) or paste text directly, then click **Extract & review data**.
3. **Step 2 (Review data)**: Inspect extracted facts, resolve any highlighted conflicts, edit values inline, or click a row to view its source crop/cell, then click **Continue to target form**.
4. **Step 3 (Form)**: Upload your blank target form (PDF, DOC/DOCX, XLS/XLSX/XLSM, or image), review/adjust detected fields (or filter by Excel sheet), then click **Auto-fill form**.
5. **Step 4 (Fill & review)**: Filter by **All / Needs review / Empty**, adjust any field or pick from profile, preview the filled form, and click **Download filled form**.

---

## Running Tests

```powershell
cd d:\autofill\backend
pytest -v
```
