# Import json to save and load split chunks as a JSON file on disk
import json
# Import os to read environment variables (like GEMINI_API_KEY) and check file paths
import os
# Import time so we can add pauses between LLM calls and wait on rate limits
import time
# Import StringIO so pandas can read CSV text downloaded from the web from memory
from io import StringIO
# Import requests to download the Fall 2025 class schedule CSV from the web
import requests
# Import pandas to search, filter, and inspect rows in the schedule CSV
import pandas as pd
# Import load_dotenv so Python loads key=value pairs from a local .env file into os.environ
from dotenv import load_dotenv

# Import Document so we can recreate LangChain Document objects from saved JSON chunks
from langchain_core.documents import Document
# Import PyPDFLoader to extract text page-by-page from the Bulletin PDF
from langchain_community.document_loaders import PyPDFLoader
# Import RecursiveCharacterTextSplitter to break long pages into overlapping chunks
from langchain_text_splitters import RecursiveCharacterTextSplitter
# Import Chroma to store chunk vectors and search by meaning
from langchain_community.vectorstores import Chroma
# Import free local embeddings from HuggingFace so we never hit Gemini embedding rate limits
from langchain_huggingface import HuggingFaceEmbeddings
# Import Google's chat LLM class for answering RAG questions and calling tools
from langchain_google_genai import ChatGoogleGenerativeAI
# Import ChatPromptTemplate to format instructions and context for Gemini
from langchain_core.prompts import ChatPromptTemplate
# Import StrOutputParser to convert Gemini's response into a plain Python string
from langchain_core.output_parsers import StrOutputParser
# Import @tool so Gemini can call our Python function to inspect the class schedule
from langchain_core.tools import tool

# Load environment variables from .env into os.environ
load_dotenv()

# Top-level path to the PDF so you (or a grader) can swap it easily
PDF_PATH = "2020-2021-graduate-bulletin.pdf"

# File path where split chunks are saved/loaded so we don't re-chunk every run
CHUNKS_CACHE_PATH = "./bulletin_chunks.json"

# Directory path where Chroma saves the embedded vector database on disk
CHROMA_PERSIST_DIR = "./chroma_sdsu_bulletin"

# URL for Part 4 containing the Fall 2025 science/CS class schedule CSV
SCHEDULE_URL = "https://eli.sdsu.edu/courses/spring26/cs668/assignments/sciences.csv"


def extract_text(content) -> str:
    """Convert LangChain message content (string or list of block dicts) into clean text."""
    # Return plain strings right away
    if isinstance(content, str):
        return content
    # Extract text from list-of-block responses (common in newer LangChain Google responses)
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(p for p in parts if p).strip()
    # Fallback conversion for any other type
    return str(content)


def invoke_with_retry(callable_fn, payload, max_retries: int = 4, base_wait: float = 12.0):
    """Call a LangChain runnable (.invoke) and wait + retry automatically on 429 rate limits."""
    # Attempt up to max_retries + 1 times
    for attempt in range(max_retries + 1):
        try:
            # Execute the runnable and return on success
            return callable_fn.invoke(payload)
        except Exception as exc:
            # Lowercase error message to check for quota/rate-limit errors
            err_text = str(exc).lower()
            is_rate_limit = (
                "429" in err_text
                or "resource_exhausted" in err_text
                or "rate limit" in err_text
                or "quota" in err_text
            )
            # Re-raise non-rate-limit errors or if retries are exhausted
            if not is_rate_limit or attempt == max_retries:
                raise
            # Linear backoff gives the per-minute rate bucket time to reset
            wait_seconds = base_wait * (attempt + 1)
            print(
                f"[Rate Limit Retry {attempt + 1}/{max_retries}] "
                f"Waiting {wait_seconds:.0f}s before retrying..."
            )
            time.sleep(wait_seconds)


def save_chunks_to_json(chunks: list[Document], source_pdf: str, cache_path: str) -> None:
    """Save split chunks and the source PDF path to JSON so future runs can reuse them."""
    # Store source_pdf alongside chunks so we detect if PDF_PATH changes later
    payload = {
        "source_pdf": os.path.abspath(source_pdf),
        "chunks": [
            {"page_content": doc.page_content, "metadata": doc.metadata}
            for doc in chunks
        ],
    }
    # Write JSON payload to disk using UTF-8 encoding
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[Part 2] Saved {len(chunks)} chunks to {cache_path}")


def load_chunks_from_json(cache_path: str) -> tuple[str, list[Document]]:
    """Load saved chunks and their recorded source PDF path from JSON."""
    # Read saved JSON chunks from disk
    with open(cache_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    # Extract recorded source PDF path
    recorded_pdf = payload.get("source_pdf", "")
    # Rebuild LangChain Document objects
    docs = [
        Document(page_content=item["page_content"], metadata=item.get("metadata", {}))
        for item in payload.get("chunks", [])
    ]
    return recorded_pdf, docs


def build_vector_store(
    pdf_path: str,
    chunks_cache_path: str = CHUNKS_CACHE_PATH,
    persist_dir: str = CHROMA_PERSIST_DIR,
) -> Chroma:
    """Reuse saved chunks & Chroma DB if found for this PDF; otherwise build and save them."""
    # Load free local embedding model once
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    # Resolve absolute path of current PDF_PATH
    current_abs_pdf = os.path.abspath(pdf_path)

    # Reuse saved chunks and persisted Chroma DB when available for the same PDF
    if os.path.exists(chunks_cache_path) and os.path.isdir(persist_dir):
        recorded_pdf, chunks = load_chunks_from_json(chunks_cache_path)
        if recorded_pdf == current_abs_pdf:
            print(
                f"[Part 2] Found saved chunks ({len(chunks)}) and Chroma DB at {persist_dir}. "
                "Skipping PDF parsing and chunking!"
            )
            return Chroma(
                persist_directory=persist_dir,
                embedding_function=embeddings,
                collection_name="sdsu_bulletin",
            )
        else:
            print(
                f"[Part 2] PDF_PATH changed ({recorded_pdf} -> {current_abs_pdf}). "
                "Rebuilding chunks and vector database..."
            )

    # Verify the PDF exists before parsing
    assert os.path.exists(pdf_path), f"PDF not found at: {pdf_path}. Update PDF_PATH at top."

    # Load all pages from the PDF
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()
    print(f"[Part 2] Saved chunks not found. Loaded {len(pages)} pages from {pdf_path}")

    # Split pages into ~1000-char chunks with 200-char overlap
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True,
    )
    chunks = splitter.split_documents(pages)
    print(f"[Part 2] Split PDF into {len(chunks)} chunks")

    # Save chunks to JSON for future runs
    save_chunks_to_json(chunks, pdf_path, chunks_cache_path)

    # Build and persist Chroma vector DB on disk
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir,
        collection_name="sdsu_bulletin",
    )
    print(f"[Part 2] Saved Chroma vector database to {persist_dir}")
    return vectorstore


def evaluate_chunk_relevance(vectorstore: Chroma) -> None:
    """Run sample queries against the vector DB and print top matches + distance scores."""
    # Sample questions students ask about the SDSU Graduate Bulletin
    sample_queries = [
        "What are the admission requirements for graduate students?",
        "How many units are required for a master's degree?",
        "What is the policy on academic probation or disqualification?",
    ]

    # Run each query and print top 3 matches
    for query in sample_queries:
        matches = vectorstore.similarity_search_with_score(query, k=3)
        print("\n" + "=" * 75)
        print(f"[Part 2 Relevance Check] Query: {query}")
        for rank, (doc, score) in enumerate(matches, start=1):
            page = doc.metadata.get("page", "?")
            preview = doc.page_content.replace("\n", " ")[:200]
            print(f"  #{rank} | Page {page} | Distance {score:.4f} | {preview}...")


def create_rag_chain(llm: ChatGoogleGenerativeAI):
    """Build a prompt -> Gemini LLM -> string parser chain for grounded Q&A."""
    # Instruct Gemini to answer ONLY from retrieved PDF excerpts
    prompt = ChatPromptTemplate.from_template(
        """You are an SDSU academic catalog assistant.
Answer the student's question using ONLY the provided excerpts from the 2020-21 Graduate Bulletin.
If the excerpts do not contain enough information, say "I cannot find that in the provided bulletin excerpts."

Bulletin Excerpts:
{context}

Question:
{question}

Answer:"""
    )
    return prompt | llm | StrOutputParser()


def run_part3_rag(vectorstore: Chroma, llm: ChatGoogleGenerativeAI) -> None:
    """Retrieve top chunks for Part 1-style questions and compare RAG answers to ground truth."""
    # Create the RAG chain once
    rag_chain = create_rag_chain(llm)

    # Replace these sample items with your 6 questions & ground-truth answers from Part 1
    qa_pairs = [
        {
            "question": "What is the minimum GPA required for graduate admission in good standing?",
            "ground_truth": "Applicants need an acceptable bachelor's degree and meet minimum GPA standards (generally 2.85 overall or 3.0 in the last 60 semester units, plus program rules).",
        },
        {
            "question": "What are the culminating experience options for a master's degree?",
            "ground_truth": "Programs typically require a thesis, project, or comprehensive examination (Plan A or Plan B) depending on department rules.",
        },
    ]

    # Evaluate each question against retrieved chunks
    for idx, item in enumerate(qa_pairs, start=1):
        docs = vectorstore.similarity_search(item["question"], k=4)
        context = "\n\n---\n\n".join(
            f"[Page {d.metadata.get('page', '?')}] {d.page_content}" for d in docs
        )
        raw_answer = invoke_with_retry(
            rag_chain,
            {"context": context, "question": item["question"]},
        )
        answer = extract_text(raw_answer)
        pages = [d.metadata.get("page", "?") for d in docs]

        print("\n" + "=" * 75)
        print(f"[Part 3 Q{idx}] {item['question']}")
        print(f"RAG Answer   : {answer}")
        print(f"Ground Truth : {item['ground_truth']}")
        print(f"Pages Used   : {pages}")
        time.sleep(0.5)


def load_schedule_csv(url: str) -> pd.DataFrame:
    """Download the class schedule CSV from the web and load it into a pandas DataFrame."""
    # Download CSV from the SDSU web URL
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    # Parse CSV into a pandas DataFrame and strip whitespace from column names
    df = pd.read_csv(StringIO(resp.text))
    df.columns = [c.strip() for c in df.columns]
    # Replace NaNs with "" before .astype(str) so " ".join never hits a float value
    df["_search_text"] = df.fillna("").astype(str).agg(" ".join, axis=1).str.lower()
    return df


def run_part4_schedule_tool(llm: ChatGoogleGenerativeAI) -> None:
    """Give Gemini a web-backed tool for sciences.csv and answer all 6 Part 4 questions."""
    # Download the schedule CSV once
    schedule_df = load_schedule_csv(SCHEDULE_URL)
    print(f"\n[Part 4] Loaded {len(schedule_df)} rows from {SCHEDULE_URL}")
    print(f"[Part 4] Columns: {[c for c in schedule_df.columns if c != '_search_text']}")

    @tool
    def query_class_schedule(keywords: str = "") -> str:
        """Search the Fall 2025 class schedule CSV by subject, course number, level, or instructor.

        Examples: 'CS 500, CS 600', 'BIOL 100L', 'Q Chen',
        or 'CS 250, MATH 245, MATH 254, PHYS 196, PHYS 196L, STAT 250'.
        """
        # Copy DataFrame so filtering never mutates schedule_df
        df = schedule_df.copy()

        # Keep only relevant display columns and exclude internal _search_text from output
        keep_cols = [
            c for c in [
                "Class Nbr", "Subject", "Catalog Nbr", "Title", "Class Section",
                "Component", "Standard Meeting Pattern", "Meeting Start", "Meeting End",
                "Last Name", "Enrollment Capacity", "Enrollment Total", "Instruction Mode"
            ] if c in df.columns
        ]

        if keywords.strip():
            # Split comma-separated terms so each course/level/instructor is evaluated cleanly
            groups = [g.strip() for g in keywords.split(",") if g.strip()]
            combined_mask = pd.Series(False, index=df.index)

            for grp in groups:
                parts = grp.split()
                # Match "<SUBJECT> <CATALOG_OR_LEVEL>" directly against Subject and Catalog Nbr
                if len(parts) == 2 and "Subject" in df.columns and "Catalog Nbr" in df.columns:
                    subj, num_or_level = parts[0], parts[1]
                    subj_match = df["Subject"].fillna("").astype(str).str.strip().str.casefold() == subj.casefold()
                    cat_series = df["Catalog Nbr"].fillna("").astype(str).str.strip()
                    # Match course level prefix (e.g., "500" -> starts with "5", "600" -> starts with "6")
                    if num_or_level in {"100", "200", "300", "400", "500", "600", "700"}:
                        cat_match = cat_series.str.startswith(num_or_level[0])
                    else:
                        cat_match = cat_series.str.casefold() == num_or_level.casefold()
                    combined_mask = combined_mask | (subj_match & cat_match)
                else:
                    # Fast vectorized search across prebuilt lowercase text column
                    token_mask = df["_search_text"].str.contains(grp.lower(), na=False, regex=False)
                    combined_mask = combined_mask | token_mask

            matched = df[combined_mask]
            if not matched.empty:
                df = matched

        # Return up to 120 matching rows as CSV so multi-course queries fit cleanly
        trimmed = df[keep_cols].fillna("").head(120)
        return f"Total matching rows: {len(df)} (showing up to 120)\n{trimmed.to_csv(index=False)}"

    # Bind the tool to Gemini
    llm_with_tools = llm.bind_tools([query_class_schedule])

    # All 6 required questions from Part 4
    questions = [
        "How many BIOL 100L labs are there?",
        "How many BIOL 100L labs have available space?",
        "What is the total enrollment in all 500 and 600-level CS classes?",
        "What CS classes does Q Chen teach? When are they offered?",
        "Create a schedule of three 600-level classes. Classes can not overlap.",
        "Create a schedule to take CS 250, MATH 245, MATH 254, PHYS 196, PHYS 196L, STAT 250.",
    ]

    # Run each Part 4 question with a tool-calling loop
    for idx, q in enumerate(questions, start=1):
        # Start fresh messages for each question with concise single-call guidance
        messages = [
            {
                "role": "system",
                "content": (
                    "Call query_class_schedule once with the course/subject terms, "
                    "compute totals/counts directly from the returned rows, pick "
                    "non-overlapping sections with exact days and times, and write "
                    "the final answer right away."
                ),
            },
            {"role": "user", "content": q},
        ]

        final_text = "Could not finish within tool step limit."

        # Allow up to 8 tool turns per question
        for _ in range(8):
            # Call Gemini through retry helper
            ai_msg = invoke_with_retry(llm_with_tools, messages)
            # Append Gemini's response to history
            messages.append(ai_msg)

            # Stop once Gemini returns a final answer with no tool calls
            if not ai_msg.tool_calls:
                final_text = extract_text(ai_msg.content)
                break

            # Execute requested tool calls and return results
            for call in ai_msg.tool_calls:
                result = query_class_schedule.invoke(call.get("args", {}))
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": result,
                    }
                )

            # Brief pause between tool round-trips
            time.sleep(0.5)

        print("\n" + "=" * 75)
        print(f"[Part 4 Q{idx}] {q}")
        print(final_text)
        # Brief pause between questions
        time.sleep(2)


def main() -> None:
    """Entry point that runs Parts 2, 3, and 4 sequentially using free local embeddings + Gemini."""
    # Check for GEMINI_API_KEY or GOOGLE_API_KEY
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    assert api_key, "Missing GEMINI_API_KEY (or GOOGLE_API_KEY) environment variable."
    os.environ.setdefault("GOOGLE_API_KEY", api_key)

    # Omit temperature=0 so gemini-3.5-flash-lite does not emit a fixed-sampling UserWarning
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

    # Part 2: Build or load Chroma store with free local embeddings and check chunk relevance
    vectorstore = build_vector_store(PDF_PATH)
    evaluate_chunk_relevance(vectorstore)

    # Part 3: Answer questions with RAG and compare against ground truth
    run_part3_rag(vectorstore, llm)

    # Part 4: Query the live web CSV via a tool and answer all 6 questions
    run_part4_schedule_tool(llm)


# Only run main() when executed directly
if __name__ == "__main__":
    main()