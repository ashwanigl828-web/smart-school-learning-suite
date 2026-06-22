"""
╔══════════════════════════════════════════════════════════════════════╗
║          🏫 Smart School Learning Suite — app.py                    ║
║   GGSSS Morak Station - Khairabad | Developed by Ashwani Goyal     ║
╚══════════════════════════════════════════════════════════════════════╝

Architecture:
  • Admin uploads PDF → text extracted → FAISS index → zipped → Google Drive
  • User selects book → FAISS downloaded from Drive → cached in RAM
  • Hybrid AI: Groq (primary, fast) + Gemini Flash (fallback)
  • API key rotation on 429/403 errors
  • PDF export with Noto Sans Devanagari for Hindi support
"""

# =====================================================================
# SECTION 1: CONFIGURATION & IMPORTS
# =====================================================================
import streamlit as st
import os
import gc
import io
import json
import time
import shutil
import random
import zipfile
import tempfile
import textwrap
import markdown as md_lib

from pathlib import Path

# --- LangChain & FAISS ---
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS

# --- AI Providers ---
import groq as groq_sdk
import google.generativeai as genai

# --- Google Drive ---
from googleapiclient.discovery import build as build_drive_service
from googleapiclient.http import MediaFileUpload, MediaIoBaseDownload
from google.oauth2 import service_account as sa

# --- PDF Generation ---
from weasyprint import HTML as WeasyprintHTML
from weasyprint.text.fonts import FontConfiguration

# ── Streamlit Page Config (must be first st call) ──
st.set_page_config(
    page_title="🏫 Smart School Learning Suite",
    page_icon="🏫",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Local working directory for temporary FAISS files ──
FAISS_LOCAL_DIR = Path("faiss_indexes")
FAISS_LOCAL_DIR.mkdir(exist_ok=True)


# =====================================================================
# SECTION 2: API KEY ROTATION ENGINE
# =====================================================================

def get_keys(secret_names: list[str]) -> list[str]:
    """
    Read API keys from st.secrets.  Supports:
      • Comma-separated string: "k1,k2,k3"
      • TOML array:             ["k1","k2","k3"]
    Returns a list of stripped, non-empty key strings.
    """
    raw = ""
    for name in secret_names:
        if name in st.secrets:
            raw = st.secrets[name]
            break
            
    if not raw:
        st.error(f"⚠️ No API keys found for: {secret_names}. "
                 f"Please add them in .streamlit/secrets.toml")
        return []
        
    if isinstance(raw, (list, tuple)):
        keys = [k.strip() for k in raw if k.strip()]
    else:
        keys = [k.strip() for k in str(raw).split(",") if k.strip()]
        
    return keys


class KeyRotator:
    """Round-robin API key rotator stored in session state."""

    def __init__(self, name: str, keys: list[str]):
        self.name = name
        self.keys = keys
        state_key = f"_rotator_idx_{name}"
        if state_key not in st.session_state:
            st.session_state[state_key] = 0
        self._state_key = state_key

    @property
    def _idx(self) -> int:
        return st.session_state[self._state_key]

    @_idx.setter
    def _idx(self, value: int):
        st.session_state[self._state_key] = value

    def get_key(self) -> str:
        """Return the current active key."""
        if not self.keys:
            return ""
        return self.keys[self._idx % len(self.keys)]

    def rotate(self) -> str:
        """Advance to the next key and return it."""
        if not self.keys:
            return ""
        self._idx = (self._idx + 1) % len(self.keys)
        return self.get_key()

    def total_keys(self) -> int:
        return len(self.keys)


# ── Initialise global rotators ──
gemini_rotator = KeyRotator("gemini", get_keys(["GEMINI_KEYS", "GEMINI_KEY"]))
groq_rotator   = KeyRotator("groq",   get_keys(["GROQ_KEYS", "GROQ_KEY"]))


# =====================================================================
# SECTION 3: EMBEDDING ENGINE (Gemini)
# =====================================================================

def _make_embeddings(api_key: str) -> GoogleGenerativeAIEmbeddings:
    """Create a GoogleGenerativeAIEmbeddings instance with the given key."""
    os.environ["GOOGLE_API_KEY"] = api_key
    return GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=api_key,
    )


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """
    Return an embedding model, rotating keys on rate-limit errors.
    Tries each Gemini key at most once before giving up.
    """
    last_err = None
    for attempt in range(gemini_rotator.total_keys()):
        try:
            emb = _make_embeddings(gemini_rotator.get_key())
            # Quick smoke-test to surface auth / rate-limit errors early
            emb.embed_query("test")
            return emb
        except Exception as e:
            last_err = e
            err_str = str(e).lower()
            if "429" in err_str or "403" in err_str or "resource" in err_str:
                gemini_rotator.rotate()
                _backoff(attempt)
            else:
                raise
    raise RuntimeError(
        f"All Gemini keys exhausted for embeddings. Last error: {last_err}"
    )


# =====================================================================
# SECTION 4: LLM GENERATION ENGINE (Groq primary → Gemini fallback)
# =====================================================================

def _backoff(attempt: int, base: float = 1.0, cap: float = 30.0):
    """Exponential backoff with jitter."""
    delay = min(base * (2 ** attempt) + random.uniform(0, 1), cap)
    time.sleep(delay)


def _call_groq(prompt: str) -> str | None:
    """Try generating with Groq. Returns text or None on failure."""
    for attempt in range(groq_rotator.total_keys()):
        try:
            client = groq_sdk.Groq(api_key=groq_rotator.get_key())
            resp = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.5,
                max_tokens=4096,
            )
            return resp.choices[0].message.content
        except Exception as e:
            err_str = str(e).lower()
            if "429" in err_str or "403" in err_str or "rate" in err_str:
                groq_rotator.rotate()
                _backoff(attempt)
            else:
                # Non-rate-limit error — bubble up to fallback
                return None
    return None  # All Groq keys exhausted


def _call_gemini(prompt: str) -> str | None:
    """Fallback generator using Gemini 1.5 Flash."""
    for attempt in range(gemini_rotator.total_keys()):
        try:
            genai.configure(api_key=gemini_rotator.get_key())
            model = genai.GenerativeModel("gemini-1.5-flash")
            resp = model.generate_content(prompt)
            return resp.text
        except Exception as e:
            err_str = str(e).lower()
            if "429" in err_str or "403" in err_str or "resource" in err_str:
                gemini_rotator.rotate()
                _backoff(attempt)
            else:
                raise
    return None


def generate_response(prompt: str) -> str:
    """
    Hybrid generation pipeline:
      1. Try Groq (ultra-fast, free)
      2. On failure → Gemini 1.5 Flash fallback
    Returns the generated text.
    """
    # ── Attempt 1: Groq ──
    result = _call_groq(prompt)
    if result:
        return result

    st.info("⚡ Groq unavailable — switching to Gemini Flash…")

    # ── Attempt 2: Gemini Flash ──
    result = _call_gemini(prompt)
    if result:
        return result

    raise RuntimeError(
        "❌ All AI providers failed. Please check your API keys and try again."
    )


# =====================================================================
# SECTION 5: GOOGLE DRIVE MANAGER
# =====================================================================

def _get_drive_credentials():
    """Build Google service-account credentials from Streamlit secrets."""
    # First try the dict format
    if "gcp_service_account" in st.secrets:
        info = dict(st.secrets["gcp_service_account"])
    # Fallback to string format
    elif "GDRIVE_SERVICE_ACCOUNT" in st.secrets:
        raw = st.secrets["GDRIVE_SERVICE_ACCOUNT"]
        info = json.loads(raw) if isinstance(raw, str) else dict(raw)
    else:
        st.error("⚠️ GCP Service Account not found in secrets (need 'gcp_service_account' or 'GDRIVE_SERVICE_ACCOUNT').")
        st.stop()
        
    creds = sa.Credentials.from_service_account_info(
        info, scopes=["https://www.googleapis.com/auth/drive"]
    )
    return creds


def get_drive_service():
    """Return an authenticated Google Drive v3 service object."""
    creds = _get_drive_credentials()
    return build_drive_service("drive", "v3", credentials=creds,
                               cache_discovery=False)


def upload_to_drive(local_path: str, filename: str) -> str:
    """Upload a file to the configured Drive folder. Returns the Drive file ID."""
    folder_id = st.secrets.get("GDRIVE_FOLDER_ID", "")
    if not folder_id:
        raise ValueError("GDRIVE_FOLDER_ID not set in secrets.")

    service = get_drive_service()
    file_metadata = {"name": filename, "parents": [folder_id]}
    media = MediaFileUpload(local_path, resumable=True)

    last_err = None
    for attempt in range(3):
        try:
            uploaded = service.files().create(
                body=file_metadata, media_body=media, fields="id"
            ).execute()
            return uploaded["id"]
        except Exception as e:
            last_err = e
            _backoff(attempt)

    raise RuntimeError(f"Drive upload failed after retries: {last_err}")


def download_from_drive(file_id: str, local_path: str):
    """Download a file from Google Drive to a local path."""
    service = get_drive_service()
    request = service.files().get_media(fileId=file_id)
    with open(local_path, "wb") as f:
        downloader = MediaIoBaseDownload(f, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()


@st.cache_data(ttl=300, show_spinner=False)
def list_drive_books() -> list[dict]:
    """
    List all .zip files in the Drive folder.
    Returns [{"name": "BookName.zip", "id": "..."}, ...]
    Cached for 5 minutes to avoid repeated API calls.
    """
    folder_id = st.secrets.get("GDRIVE_FOLDER_ID", "")
    if not folder_id:
        return []
    try:
        service = get_drive_service()
        query = f"'{folder_id}' in parents and trashed=false"
        results = service.files().list(
            q=query, fields="files(id, name)", pageSize=100
        ).execute()
        
        # Filter zip files in python to handle different mime types
        all_files = results.get("files", [])
        zip_files = [f for f in all_files if f.get("name", "").endswith(".zip")]
        return zip_files
    except Exception as e:
        st.warning(f"Could not list Drive books: {e}")
        return []


# =====================================================================
# SECTION 6: FAISS INDEX MANAGER
# =====================================================================

def process_and_upload_book(uploaded_file, class_name: str, book_label: str) -> bool:
    """
    Full pipeline: PDF → text → chunks → FAISS → zip (with metadata) → Drive → cleanup.
    Returns True on success.
    """
    # Use class + book label as the stored name, e.g. "Class_6__Science"
    safe_label = book_label.strip().replace(" ", "_")
    book_name = f"Class_{class_name}__{safe_label}"
    progress = st.progress(0, text="Starting…")

    try:
        # Step 1: Save uploaded PDF to temp file
        progress.progress(5, text="💾 Saving uploaded PDF…")
        tmp_pdf = FAISS_LOCAL_DIR / f"{book_name}.pdf"
        tmp_pdf.write_bytes(uploaded_file.getvalue())

        # Step 2: Extract text
        progress.progress(15, text="📖 Extracting text from PDF…")
        loader = PyPDFLoader(str(tmp_pdf))
        pages = loader.load()
        if not pages:
            st.error("❌ No text found in the PDF. Is it scanned/image-based?")
            return False

        # Step 3: Split into chunks
        progress.progress(30, text="✂️ Splitting text into chunks…")
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200,
            separators=["\n\n", "\n", "।", ".", " "]
        )
        chunks = splitter.split_documents(pages)
        st.info(f"📄 Extracted **{len(pages)}** pages → **{len(chunks)}** chunks")

        # Step 4: Create FAISS index
        progress.progress(50, text="🧠 Creating vector embeddings (this may take a minute)…")
        embeddings = get_embeddings()
        vector_store = FAISS.from_documents(chunks, embeddings)

        # Step 5: Save locally
        progress.progress(65, text="💿 Saving FAISS index…")
        index_dir = FAISS_LOCAL_DIR / book_name
        index_dir.mkdir(exist_ok=True)
        vector_store.save_local(str(index_dir))

        # Step 6: Zip it (include metadata.json with class & book info)
        progress.progress(75, text="🗜️ Compressing index…")
        zip_path = FAISS_LOCAL_DIR / f"{book_name}.zip"
        metadata = {
            "class_name": class_name,
            "book_name": book_label.strip(),
            "original_filename": uploaded_file.name,
        }
        # Write metadata to index dir so it gets zipped
        meta_path = index_dir / "metadata.json"
        meta_path.write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")

        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for file in index_dir.iterdir():
                zf.write(file, file.name)

        # Step 7: Upload to Drive
        progress.progress(85, text="☁️ Uploading to Google Drive…")
        drive_id = upload_to_drive(str(zip_path), f"{book_name}.zip")
        st.success(f"✅ Uploaded to Google Drive (ID: `{drive_id}`)")

        # Step 8: Cleanup local files to save RAM/disk
        progress.progress(95, text="🧹 Cleaning up local files…")
        tmp_pdf.unlink(missing_ok=True)
        shutil.rmtree(index_dir, ignore_errors=True)
        zip_path.unlink(missing_ok=True)
        del vector_store, chunks, pages
        gc.collect()

        # Step 9: Clear cached book list so new book appears
        list_drive_books.clear()

        progress.progress(100, text="🎉 Done!")
        return True

    except Exception as e:
        st.error(f"❌ Processing failed: {e}")
        # Cleanup on failure
        for p in FAISS_LOCAL_DIR.glob(f"{book_name}*"):
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            else:
                p.unlink(missing_ok=True)
        return False


@st.cache_resource(show_spinner="📥 Loading book index from Drive…")
def load_book_index(book_name: str, drive_file_id: str):
    """
    Download FAISS zip from Drive → extract → load into memory.
    Cached with @st.cache_resource so subsequent loads are instant.
    Returns (vector_store, metadata_dict).
    """
    zip_path = FAISS_LOCAL_DIR / f"{book_name}.zip"
    extract_dir = FAISS_LOCAL_DIR / book_name

    try:
        # Download
        download_from_drive(drive_file_id, str(zip_path))

        # Extract
        extract_dir.mkdir(exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

        # Read metadata if present
        meta_path = extract_dir / "metadata.json"
        metadata = {}
        if meta_path.exists():
            try:
                metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                pass

        # Load FAISS
        embeddings = _make_embeddings(gemini_rotator.get_key())
        vector_store = FAISS.load_local(
            str(extract_dir), embeddings,
            allow_dangerous_deserialization=True
        )

        # Cleanup temp files (index is in memory now)
        zip_path.unlink(missing_ok=True)
        shutil.rmtree(extract_dir, ignore_errors=True)

        return vector_store, metadata

    except Exception as e:
        zip_path.unlink(missing_ok=True)
        shutil.rmtree(extract_dir, ignore_errors=True)
        raise RuntimeError(f"Failed to load book index: {e}")


def _parse_book_display_name(zip_name: str) -> str:
    """
    Convert a zip filename like 'Class_6__Science.zip' into a
    display label like 'Class 6 — Science'.
    Falls back to the raw name if it doesn't match the pattern.
    """
    name = zip_name.replace(".zip", "")
    if "__" in name and name.startswith("Class_"):
        parts = name.split("__", 1)
        class_part = parts[0].replace("_", " ")  # "Class 6"
        book_part = parts[1].replace("_", " ")    # "Science"
        return f"{class_part} — {book_part}"
    return name


# =====================================================================
# SECTION 7: PROMPT TEMPLATES
# =====================================================================

_LANG_INSTRUCTIONS = {
    "Hindi":   "Respond ENTIRELY in Hindi (Devanagari script). Do not use English at all.",
    "English": "Respond ENTIRELY in English.",
    "Both":    "Respond in BOTH Hindi (Devanagari) and English. First give the Hindi version, then the English version under a '--- English Version ---' separator.",
}


def _retrieve_context(vector_store, query: str, k: int = 6) -> str:
    """Retrieve top-k relevant chunks from the vector store."""
    docs = vector_store.similarity_search(query, k=k)
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def build_test_paper_prompt(language: str, context: str, topic: str) -> str:
    return textwrap.dedent(f"""\
        You are an expert school exam paper creator.

        **Language Instruction:** {_LANG_INSTRUCTIONS[language]}

        Using ONLY the following textbook content as your knowledge source, create a well-structured **Test Paper** on the topic: "{topic}".

        --- TEXTBOOK CONTENT ---
        {context}
        --- END TEXTBOOK CONTENT ---

        **Test Paper Structure:**
        1. **Section A — Multiple Choice Questions (MCQs):** 5 questions, 1 mark each. Provide 4 options (a–d) and mark the correct answer.
        2. **Section B — Short Answer Questions:** 5 questions, 2 marks each. Each answer should be 2-3 sentences.
        3. **Section C — Long Answer Questions:** 3 questions, 5 marks each. Each answer should be a detailed paragraph.

        **Formatting rules:**
        - Start with: **Subject:** and **Topic:** headers
        - Show marks for each question in brackets like [1 Mark]
        - Total marks: 30
        - Include an **Answer Key** section at the end
        - Use clean markdown formatting
    """)


def build_summary_prompt(language: str, context: str, topic: str) -> str:
    return textwrap.dedent(f"""\
        You are an expert educational content summariser.

        **Language Instruction:** {_LANG_INSTRUCTIONS[language]}

        Using ONLY the following textbook content, create a comprehensive **Chapter Summary** on: "{topic}".

        --- TEXTBOOK CONTENT ---
        {context}
        --- END TEXTBOOK CONTENT ---

        **Summary Structure:**
        1. **Overview** — A brief 2-3 sentence introduction.
        2. **Key Concepts** — Bullet-point list of all major concepts with short explanations.
        3. **Important Definitions** — Highlighted key terms and their meanings.
        4. **Key Diagrams / Processes** — Describe any important diagrams or processes mentioned.
        5. **Quick Revision Points** — 8-10 bullet points for last-minute revision.

        Use clean markdown formatting with headers and bullet points.
    """)


def build_qa_prompt(language: str, context: str, question: str) -> str:
    return textwrap.dedent(f"""\
        You are a helpful and patient school teacher answering a student's question.

        **Language Instruction:** {_LANG_INSTRUCTIONS[language]}

        A student has asked the following question. Answer it using ONLY the textbook content provided below. If the answer is not in the content, say so clearly.

        **Student's Question:** {question}

        --- TEXTBOOK CONTENT ---
        {context}
        --- END TEXTBOOK CONTENT ---

        **Instructions:**
        - Give a clear, well-structured answer suitable for a school student.
        - Use examples from the textbook where possible.
        - If applicable, also mention the relevant page or section.
        - Use markdown formatting for readability.
    """)


# =====================================================================
# SECTION 8: PDF EXPORT ENGINE
# =====================================================================

_PDF_HTML_TEMPLATE = """\
<!DOCTYPE html>
<html lang="hi">
<head>
<meta charset="UTF-8">
<style>
  @import url('https://fonts.googleapis.com/css2?family=Noto+Sans+Devanagari:wght@400;700&family=Inter:wght@400;600;700&display=swap');

  * {{
    margin: 0; padding: 0; box-sizing: border-box;
  }}

  body {{
    font-family: 'Noto Sans Devanagari', 'Inter', sans-serif;
    font-size: 13px;
    line-height: 1.7;
    color: #1a1a1a;
    padding: 30px 40px;
  }}

  .school-header {{
    text-align: center;
    border-bottom: 3px double #1a237e;
    padding-bottom: 14px;
    margin-bottom: 20px;
  }}
  .school-header h1 {{
    font-size: 20px;
    color: #1a237e;
    letter-spacing: 1px;
    margin-bottom: 2px;
  }}
  .school-header p {{
    font-size: 11px;
    color: #555;
  }}
  .school-header .exam-title {{
    font-size: 15px;
    font-weight: 700;
    margin-top: 8px;
    color: #b71c1c;
  }}

  .student-info {{
    display: flex;
    justify-content: space-between;
    margin-bottom: 18px;
    font-size: 12px;
    border-bottom: 1px solid #ccc;
    padding-bottom: 8px;
  }}
  .student-info span {{
    display: inline-block;
    min-width: 200px;
    border-bottom: 1px dotted #999;
    padding-bottom: 2px;
  }}

  h2 {{
    font-size: 15px;
    color: #1a237e;
    margin: 18px 0 8px 0;
    border-left: 4px solid #1a237e;
    padding-left: 10px;
  }}

  h3 {{
    font-size: 13px;
    color: #333;
    margin: 10px 0 4px 0;
  }}

  p, li {{
    margin-bottom: 6px;
    text-align: justify;
  }}

  ol, ul {{
    padding-left: 22px;
  }}

  strong {{
    color: #1a237e;
  }}

  .footer {{
    margin-top: 30px;
    text-align: center;
    font-size: 10px;
    color: #888;
    border-top: 1px solid #ccc;
    padding-top: 8px;
  }}

  @page {{
    size: A4;
    margin: 15mm;
  }}
</style>
</head>
<body>

<div class="school-header">
  <h1>🏫 GGSSS Morak Station — Khairabad</h1>
  <p>Affiliated to CBSE | Session 2025-26</p>
  <div class="exam-title">📝 TEST PAPER</div>
</div>

<div class="student-info">
  <div>Student Name: <span>&nbsp;</span></div>
  <div>Class / Section: <span>&nbsp;</span></div>
  <div>Date: <span>&nbsp;</span></div>
</div>

{body}

<div class="footer">
  Generated by Smart School Learning Suite &bull; © 2026 GGSSS Morak Station - Khairabad | Developed by Ashwani Goyal
</div>

</body>
</html>
"""


def markdown_to_html(md_text: str) -> str:
    """Convert Markdown text to HTML with extensions for tables and fenced code."""
    return md_lib.markdown(
        md_text,
        extensions=["tables", "fenced_code", "nl2br", "sane_lists"],
    )


def generate_test_paper_pdf(md_content: str) -> bytes:
    """
    Render a test paper's Markdown content into a professional PDF.
    Uses WeasyPrint + Noto Sans Devanagari for full Hindi support.
    Returns PDF as bytes.
    """
    body_html = markdown_to_html(md_content)
    full_html = _PDF_HTML_TEMPLATE.format(body=body_html)

    font_config = FontConfiguration()
    pdf_bytes = WeasyprintHTML(string=full_html).write_pdf(
        font_config=font_config
    )
    return pdf_bytes


# =====================================================================
# SECTION 9: SESSION STATE MANAGEMENT
# =====================================================================

def init_session_state():
    """Initialise all session-state keys with safe defaults."""
    defaults = {
        "current_book": None,
        "current_book_id": None,
        "current_book_meta": {},
        "vector_store": None,
        "generated_content": "",
        "active_mode": None,
        "pdf_bytes": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def clear_book_session():
    """Free RAM and reset state when switching books."""
    st.session_state["vector_store"] = None
    st.session_state["current_book_meta"] = {}
    st.session_state["generated_content"] = ""
    st.session_state["active_mode"] = None
    st.session_state["pdf_bytes"] = None
    gc.collect()


# =====================================================================
# SECTION 10: UI — CUSTOM CSS & SIDEBAR
# =====================================================================

def inject_custom_css():
    """Inject modern, premium CSS styling into the Streamlit app."""
    st.markdown("""
    <style>
    /* ── Import Google Fonts ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Noto+Sans+Devanagari:wght@400;500;700&display=swap');

    /* ── Root Variables ── */
    :root {
        --primary: #6366f1;
        --primary-dark: #4f46e5;
        --primary-light: #a5b4fc;
        --accent: #f59e0b;
        --surface: #0f172a;
        --surface-2: #1e293b;
        --surface-3: #334155;
        --text-primary: #f1f5f9;
        --text-secondary: #94a3b8;
        --success: #22c55e;
        --danger: #ef4444;
        --radius: 12px;
    }

    /* ── Global ── */
    .stApp {
        font-family: 'Inter', 'Noto Sans Devanagari', sans-serif;
    }

    /* ── Sidebar Styling ── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #1e1b4b 100%) !important;
    }
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] .stMarkdown li,
    section[data-testid="stSidebar"] .stMarkdown label {
        color: #cbd5e1 !important;
    }
    section[data-testid="stSidebar"] .stRadio label span {
        color: #e2e8f0 !important;
    }

    /* ── Cards ── */
    .glass-card {
        background: rgba(30, 41, 59, 0.6);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(99, 102, 241, 0.2);
        border-radius: var(--radius);
        padding: 24px;
        margin-bottom: 16px;
        transition: all 0.3s ease;
    }
    .glass-card:hover {
        border-color: rgba(99, 102, 241, 0.5);
        transform: translateY(-2px);
        box-shadow: 0 8px 32px rgba(99, 102, 241, 0.15);
    }

    /* ── Mode Cards ── */
    .mode-card {
        background: linear-gradient(135deg, rgba(30,41,59,0.8), rgba(15,23,42,0.9));
        border: 1px solid rgba(99,102,241,0.15);
        border-radius: 16px;
        padding: 28px 20px;
        text-align: center;
        cursor: pointer;
        transition: all 0.35s cubic-bezier(0.4, 0, 0.2, 1);
        min-height: 160px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
    }
    .mode-card:hover {
        border-color: var(--primary);
        transform: translateY(-4px) scale(1.02);
        box-shadow: 0 12px 40px rgba(99, 102, 241, 0.25);
    }
    .mode-card .icon {
        font-size: 40px;
        margin-bottom: 12px;
    }
    .mode-card .title {
        font-size: 16px;
        font-weight: 700;
        color: #f1f5f9;
        margin-bottom: 6px;
    }
    .mode-card .desc {
        font-size: 12px;
        color: #94a3b8;
    }

    /* ── Hero Header ── */
    .hero-header {
        text-align: center;
        padding: 20px 0 10px 0;
    }
    .hero-header h1 {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #6366f1, #a78bfa, #f59e0b);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 4px;
    }
    .hero-header p {
        color: #94a3b8;
        font-size: 1rem;
    }

    /* ── Output Area ── */
    .output-container {
        background: rgba(15, 23, 42, 0.7);
        border: 1px solid rgba(99,102,241,0.15);
        border-radius: 14px;
        padding: 28px;
        margin-top: 16px;
        line-height: 1.8;
    }

    /* ── Footer ── */
    .sidebar-footer {
        position: fixed;
        bottom: 0;
        padding: 14px 20px;
        font-size: 11px;
        color: #64748b;
        text-align: center;
        border-top: 1px solid rgba(99,102,241,0.1);
        width: inherit;
        background: rgba(15,23,42,0.9);
    }

    /* ── Animated Gradient Border for Active ── */
    .active-mode {
        border: 2px solid transparent;
        background-image: linear-gradient(rgba(30,41,59,0.9), rgba(30,41,59,0.9)),
                          linear-gradient(135deg, #6366f1, #a78bfa, #f59e0b);
        background-origin: border-box;
        background-clip: padding-box, border-box;
    }

    /* ── Buttons ── */
    .stButton > button {
        background: linear-gradient(135deg, #6366f1, #4f46e5) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 10px 28px !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
    }
    .stButton > button:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 20px rgba(99,102,241,0.4) !important;
    }

    .stDownloadButton > button {
        background: linear-gradient(135deg, #22c55e, #16a34a) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
    }

    /* ── Spinner ── */
    .stSpinner > div > div {
        border-top-color: #6366f1 !important;
    }

    /* ── Hide default Streamlit branding ── */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    </style>
    """, unsafe_allow_html=True)


def render_sidebar():
    """Render the sidebar: navigation, book selector, and footer."""
    with st.sidebar:
        st.markdown("""
        <div style="text-align:center; padding: 10px 0 20px 0;">
            <div style="font-size: 48px;">🏫</div>
            <h2 style="
                background: linear-gradient(135deg, #a5b4fc, #f59e0b);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                background-clip: text;
                font-weight: 800; margin: 0;
            ">Smart School</h2>
            <p style="color: #64748b; font-size: 12px; margin-top: 2px;">Learning Suite v2.0</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")

        # Navigation
        page = st.radio(
            "📌 Navigation",
            ["📚 Learning Dashboard", "⚙️ Admin: Upload Book"],
            label_visibility="collapsed",
        )

        st.markdown("---")

        # Book Selector (only on Dashboard page)
        selected_book = None
        if page == "📚 Learning Dashboard":
            st.markdown("##### 📖 Select a Book")
            books = list_drive_books()
            if books:
                # Build display labels: "Class 6 — Science" or raw name
                display_names = [_parse_book_display_name(b["name"]) for b in books]
                raw_names = [b["name"].replace(".zip", "") for b in books]

                chosen_display = st.selectbox(
                    "Choose book", display_names,
                    label_visibility="collapsed",
                    key="book_selector",
                )
                chosen_idx = display_names.index(chosen_display)
                chosen_raw = raw_names[chosen_idx]
                chosen_book = books[chosen_idx]

                # Detect book change → clear session
                if st.session_state.get("current_book") != chosen_raw:
                    clear_book_session()
                    st.session_state["current_book"] = chosen_raw
                    st.session_state["current_book_id"] = chosen_book["id"]

                selected_book = chosen_raw
            else:
                st.info("No books uploaded yet. Go to **Admin** tab to upload a PDF.")

        # Footer
        st.markdown("---")
        st.markdown(
            """<div style="text-align:center; padding: 10px 0; font-size: 11px; color: #64748b;">
            © 2026 GGSSS Morak Station - Khairabad<br>
            Developed by <b style="color:#a5b4fc;">Ashwani Goyal</b>
            </div>""",
            unsafe_allow_html=True,
        )

    return page, selected_book


# =====================================================================
# SECTION 11: UI — ADMIN PAGE
# =====================================================================

def render_admin_page():
    """Render the Admin: Upload Book page."""
    st.markdown("""
    <div class="hero-header">
        <h1>⚙️ Admin Panel</h1>
        <p>Upload a PDF textbook to vectorise and store on Google Drive</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)

        # ── Class & Book Name ──
        info_col1, info_col2 = st.columns(2)
        with info_col1:
            class_name = st.selectbox(
                "🎓 Class",
                options=[str(i) for i in range(1, 13)],
                index=5,  # default to Class 6
                help="Select the class (1–12) for this textbook.",
            )
        with info_col2:
            book_label = st.text_input(
                "📖 Book / Subject Name",
                placeholder="e.g. Science, गणित, English, SST…",
                help="Enter the book or subject name. This will appear in the dashboard dropdown.",
            )

        uploaded = st.file_uploader(
            "📄 Upload PDF Textbook",
            type=["pdf"],
            help="Select a PDF file. Text will be extracted, vectorised, and stored on Google Drive.",
        )

        if uploaded:
            file_size_mb = len(uploaded.getvalue()) / (1024 * 1024)
            st.markdown(f"""
            <div style="background: rgba(99,102,241,0.1); border-radius: 10px; padding: 14px; margin: 10px 0;">
                <strong>📁 {uploaded.name}</strong><br>
                <span style="color: #94a3b8;">Size: {file_size_mb:.1f} MB &bull; Type: PDF &bull; Class {class_name} &bull; {book_label or '—'}</span>
            </div>
            """, unsafe_allow_html=True)

            if not book_label.strip():
                st.warning("⚠️ Please enter a **Book / Subject Name** before uploading.")

            upload_disabled = not book_label.strip()
            if st.button("🚀 Process & Upload to Drive", use_container_width=True, disabled=upload_disabled):
                with st.spinner("Processing… This may take a few minutes for large books."):
                    success = process_and_upload_book(uploaded, class_name, book_label)
                if success:
                    st.balloons()
                    st.success(f"✅ **Class {class_name} — {book_label}** processed and uploaded successfully!")
                    st.info("📚 Go to the **Learning Dashboard** to start studying!")

        st.markdown('</div>', unsafe_allow_html=True)


# =====================================================================
# SECTION 12: UI — LEARNING DASHBOARD
# =====================================================================

def render_dashboard(selected_book: str | None):
    """Render the Learning Dashboard with 3 modes."""

    # ── Hero ──
    st.markdown("""
    <div class="hero-header">
        <h1>🏫 Smart School Learning Suite</h1>
        <p>AI-powered study companion for exam preparation</p>
    </div>
    """, unsafe_allow_html=True)

    if not selected_book:
        st.markdown("""
        <div style="text-align:center; padding: 60px 0; color: #64748b;">
            <div style="font-size: 64px; margin-bottom: 16px;">📖</div>
            <h3 style="color: #94a3b8;">No Book Selected</h3>
            <p>Use the sidebar to select a book, or upload one from the Admin panel.</p>
        </div>
        """, unsafe_allow_html=True)
        return

    # ── Load book index ──
    book_id = st.session_state.get("current_book_id")
    if not book_id:
        st.error("Book ID not found. Please re-select the book.")
        return

    try:
        vector_store, metadata = load_book_index(selected_book, book_id)
        st.session_state["current_book_meta"] = metadata
    except Exception as e:
        st.error(f"❌ Failed to load book: {e}")
        return

    # Build display label from metadata or fallback to raw name
    meta = st.session_state.get("current_book_meta", {})
    if meta.get("class_name") and meta.get("book_name"):
        display_label = f"Class {meta['class_name']} — {meta['book_name']}"
    else:
        display_label = _parse_book_display_name(selected_book)

    st.markdown(f"""
    <div style="text-align:center; margin-bottom: 8px;">
        <span style="background: linear-gradient(135deg, #6366f1, #a78bfa);
              padding: 6px 18px; border-radius: 20px; font-size: 13px;
              color: white; font-weight: 600;">
            📖 {display_label}
        </span>
    </div>
    """, unsafe_allow_html=True)

    # ── Mode Selection (3 cards) ──
    st.markdown("#### Choose Your Study Mode")
    col1, col2, col3 = st.columns(3)

    modes = [
        ("🧪", "Generate Test Paper", "Auto-generate exam papers with answer keys", "test_paper"),
        ("📝", "Chapter Summary", "Get concise chapter summaries for quick revision", "summary"),
        ("❓", "Ask a Question", "Ask anything about the textbook", "qa"),
    ]

    for col, (icon, title, desc, mode_key) in zip([col1, col2, col3], modes):
        with col:
            is_active = st.session_state.get("active_mode") == mode_key
            card_class = "mode-card active-mode" if is_active else "mode-card"
            st.markdown(f"""
            <div class="{card_class}">
                <div class="icon">{icon}</div>
                <div class="title">{title}</div>
                <div class="desc">{desc}</div>
            </div>
            """, unsafe_allow_html=True)
            if st.button(f"Select", key=f"btn_{mode_key}", use_container_width=True):
                st.session_state["active_mode"] = mode_key
                st.session_state["generated_content"] = ""
                st.session_state["pdf_bytes"] = None
                st.rerun()

    active_mode = st.session_state.get("active_mode")
    if not active_mode:
        return

    st.markdown("---")

    # ── Language & Input ──
    lcol, rcol = st.columns([1, 2])

    with lcol:
        st.markdown("##### 🌐 Response Language")
        language = st.radio(
            "Language", ["English", "Hindi", "Both"],
            horizontal=True, label_visibility="collapsed",
        )

    with rcol:
        if active_mode == "qa":
            st.markdown("##### ❓ Your Question")
            user_input = st.text_area(
                "Question", placeholder="Type your question about the textbook here…",
                height=100, label_visibility="collapsed",
            )
        else:
            label = "📝 Topic / Chapter Name" if active_mode == "summary" else "🧪 Topic for Test Paper"
            st.markdown(f"##### {label}")
            user_input = st.text_input(
                "Topic", placeholder="e.g., Photosynthesis, अम्ल और क्षार, Newton's Laws…",
                label_visibility="collapsed",
            )

    # ── Generate ──
    gen_col1, gen_col2, gen_col3 = st.columns([1, 1, 1])
    with gen_col2:
        generate_clicked = st.button(
            "✨ Generate", use_container_width=True,
            disabled=not user_input,
        )

    if generate_clicked and user_input:
        with st.spinner("🧠 AI is thinking… please wait"):
            try:
                # Retrieve relevant context
                context = _retrieve_context(vector_store, user_input)

                # Build the right prompt
                if active_mode == "test_paper":
                    prompt = build_test_paper_prompt(language, context, user_input)
                elif active_mode == "summary":
                    prompt = build_summary_prompt(language, context, user_input)
                else:
                    prompt = build_qa_prompt(language, context, user_input)

                # Generate
                result = generate_response(prompt)
                st.session_state["generated_content"] = result

                # Auto-generate PDF for test papers
                if active_mode == "test_paper":
                    try:
                        pdf = generate_test_paper_pdf(result)
                        st.session_state["pdf_bytes"] = pdf
                    except Exception as pdf_err:
                        st.warning(f"⚠️ PDF generation issue: {pdf_err}. "
                                   f"You can still copy the text below.")

            except Exception as e:
                st.error(f"❌ Generation failed: {e}")

    # ── Display Output ──
    content = st.session_state.get("generated_content", "")
    if content:
        st.markdown("---")
        st.markdown("#### 📄 Generated Output")

        st.markdown(f'<div class="output-container">', unsafe_allow_html=True)
        st.markdown(content)
        st.markdown('</div>', unsafe_allow_html=True)

        # PDF download button for test papers
        if active_mode == "test_paper" and st.session_state.get("pdf_bytes"):
            st.markdown("")
            dl_col1, dl_col2, dl_col3 = st.columns([1, 1, 1])
            with dl_col2:
                st.download_button(
                    "📥 Download Test Paper as PDF",
                    data=st.session_state["pdf_bytes"],
                    file_name=f"Test_Paper_{selected_book}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )


# =====================================================================
# MAIN APPLICATION ENTRY POINT
# =====================================================================

def main():
    """Application entry point — orchestrates all UI sections."""
    inject_custom_css()
    init_session_state()

    page, selected_book = render_sidebar()

    if page == "⚙️ Admin: Upload Book":
        render_admin_page()
    else:
        render_dashboard(selected_book)


if __name__ == "__main__":
    main()
