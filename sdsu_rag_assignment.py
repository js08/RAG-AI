# Import os to read environment variables (like GEMINI_API_KEY) and check file paths
import os
# Import time so we can add short pauses between LLM calls on free tier
import time
# Import StringIO so pandas can read CSV text downloaded from the web from memory
from io import StringIO
# Import requests to download the Fall 2025 class schedule CSV from the web
import requests
# Import pandas to search, filter, and inspect rows in the schedule CSV
import pandas as pd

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

# Top-level path to the PDF so you (or a grader) can swap it easily
PDF_PATH = "../2020-21_Graduate_Bulletin.pdf"

# URL for Part 4 containing the Fall 2025 science/CS class schedule CSV
SCHEDULE_URL = "https://eli.sdsu.edu/courses/spring26/cs668/assignments/sciences.csv"


def build_vector_store(pdf_path: str) -> Chroma:
    """Load a PDF, split it into overlapping chunks, and store free local embeddings in Chroma."""
    # Check that the PDF exists at pdf_path before attempting to parse it
    assert os.path.exists(pdf_path), f"PDF not found at: {pdf_path}. Update PDF_PATH at top."

    # Create a PDF loader for the bulletin file
    loader = PyPDFLoader(pdf_path)
    # Load all pages into a list of Document objects
    pages = loader.load()
    # Print total page count so we can confirm the PDF loaded
    print(f"[Part 2] Loaded {len(pages)} pages from {pdf_path}")

    # Create a text splitter that produces ~1000-char chunks with 200-char overlap
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,       # Maximum characters per chunk
        chunk_overlap=200,     # Overlap between adjacent chunks to preserve sentence context
        add_start_index=True,  # Store character position metadata
    )
    # Split all pages into smaller chunks
    chunks = splitter.split_documents(pages)
    # Print how many chunks were created
    print(f"[Part 2] Split PDF into {len(chunks)} chunks")

    # Load a free, lightweight open-source embedding model locally (downloads once, then runs offline)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # Build the Chroma vector database directly from all chunks with zero API quota limits
    vectorstore = Chroma.from_documents(
        documents=chunks,                 # List of text chunks
        embedding=embeddings,             # Free local embedding model
        collection_name="sdsu_bulletin",  # Collection label inside Chroma
    )

    # Print confirmation message once all chunks are indexed
    print("[Part 2] Finished building Chroma vector database with local embeddings.")
    # Return the vector database
    return vectorstore


def evaluate_chunk_relevance(vectorstore: Chroma) -> None:
    """Run sample queries against the vector DB and print top matches + distance scores."""
    # Sample questions students ask about the SDSU Graduate Bulletin
    sample_queries = [
        "What are the admission requirements for graduate students?",
        "How many units are required for a master's degree?",
        "What is the policy on academic probation or disqualification?",
    ]

    # Test each query and inspect the top 3 returned chunks
    for query in sample_queries:
        # Return top 3 matching chunks with distance scores (lower score = closer meaning)
        matches = vectorstore.similarity_search_with_score(query, k=3)
        # Print a divider line
        print("\n" + "=" * 75)
        print(f"[Part 2 Relevance Check] Query: {query}")
        # Print rank, page number, distance score, and a short snippet for each result
        for rank, (doc, score) in enumerate(matches, start=1):
            page = doc.metadata.get("page", "?")
            preview = doc.page_content.replace("\n", " ")[:200]
            print(f"  #{rank} | Page {page} | Distance {score:.4f} | {preview}...")


def create_rag_chain(llm: ChatGoogleGenerativeAI):
    """Build a prompt -> Gemini LLM -> string parser chain for grounded Q&A."""
    # Instruct Gemini to answer ONLY from the retrieved PDF excerpts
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
    # Connect prompt -> Gemini model -> string output parser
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

    # Run each question through retrieval + Gemini generation
    for idx, item in enumerate(qa_pairs, start=1):
        # Retrieve top 4 relevant chunks from Chroma
        docs = vectorstore.similarity_search(item["question"], k=4)
        # Combine retrieved chunks with page numbers into one context string
        context = "\n\n---\n\n".join(
            f"[Page {d.metadata.get('page', '?')}] {d.page_content}" for d in docs
        )
        # Ask Gemini to generate an answer strictly from those chunks
        answer = rag_chain.invoke({"context": context, "question": item["question"]})
        # Extract the page numbers of retrieved chunks
        pages = [d.metadata.get("page", "?") for d in docs]

        # Print comparison output
        print("\n" + "=" * 75)
        print(f"[Part 3 Q{idx}] {item['question']}")
        print(f"RAG Answer   : {answer}")
        print(f"Ground Truth : {item['ground_truth']}")
        print(f"Pages Used   : {pages}")
        # Small pause between LLM calls on free tier
        time.sleep(1)


def load_schedule_csv(url: str) -> pd.DataFrame:
    """Download the class schedule CSV from the web and load it into a pandas DataFrame."""
    # Download the CSV file over HTTP
    resp = requests.get(url, timeout=30)
    # Raise an error if the web server returned a failure status
    resp.raise_for_status()
    # Load CSV text into a pandas DataFrame
    df = pd.read_csv(StringIO(resp.text))
    # Strip extra spaces from column names
    df.columns = [c.strip() for c in df.columns]
    # Return the DataFrame
    return df


def run_part4_schedule_tool(llm: ChatGoogleGenerativeAI) -> None:
    """Give Gemini a web-backed tool for sciences.csv and answer all 6 Part 4 questions."""
    # Download the schedule CSV once
    schedule_df = load_schedule_csv(SCHEDULE_URL)
    print(f"\n[Part 4] Loaded {len(schedule_df)} rows from {SCHEDULE_URL}")

    @tool
    def query_class_schedule(keywords: str = "") -> str:
        """Search the Fall 2025 class schedule CSV by course, level, or instructor.

        Examples: 'BIOL 100L', 'CS', 'Q Chen', 'CS 250 MATH 245 MATH 254 PHYS 196 STAT 250'.
        """
        # Copy the DataFrame so filtering does not mutate the original table
        df = schedule_df.copy()

        # Filter rows when keywords are supplied
        if keywords.strip():
            # Split keywords by spaces or commas into individual search terms
            terms = [t.strip() for t in keywords.replace(",", " ").split() if t.strip()]
            # Start with all rows False
            mask = pd.Series(False, index=df.index)
            # Mark rows True if any column contains any search term (case-insensitive)
            for term in terms:
                term_mask = df.apply(
                    lambda row: row.astype(str).str.contains(term, case=False, na=False).any(),
                    axis=1,
                )
                mask = mask | term_mask
            # Apply filter if at least one row matched
            matched = df[mask]
            if not matched.empty:
                df = matched

        # Return up to 250 matching rows as CSV text for Gemini to inspect
        return df.head(250).to_csv(index=False)

    # Bind the tool to Gemini so it can call query_class_schedule automatically
    llm_with_tools = llm.bind_tools([query_class_schedule])

    # All 6 required questions from Part 4 of the assignment
    questions = [
        "How many BIOL 100L labs are there?",
        "How many BIOL 100L labs have available space?",
        "What is the total enrollment in all 500 and 600-level CS classes?",
        "What CS classes does Q Chen teach? When are they offered?",
        "Create a schedule of three 600-level classes. Classes can not overlap.",
        "Create a schedule to take CS 250, MATH 245, MATH 254, PHYS 196, PHYS 196L, STAT 250.",
    ]

    # Answer each question using a tool-calling loop
    for idx, q in enumerate(questions, start=1):
        # Start a fresh message list for each question
        messages = [
            {
                "role": "system",
                "content": (
                    "You are an SDSU scheduling assistant. Always call query_class_schedule "
                    "to check exact schedule rows before answering. Verify there are no day/time "
                    "conflicts when building schedules."
                ),
            },
            {"role": "user", "content": q},
        ]

        final_text = "Could not finish within tool step limit."
        # Allow up to 4 tool-call turns per question
        for _ in range(4):
            # Ask Gemini for a response or tool call(s)
            ai_msg = llm_with_tools.invoke(messages)
            # Save Gemini's message in the conversation history
            messages.append(ai_msg)

            # If Gemini did not request any tool calls, store the final text and break
            if not ai_msg.tool_calls:
                final_text = ai_msg.content
                break

            # Execute each tool call Gemini requested and append the tool result
            for call in ai_msg.tool_calls:
                result = query_class_schedule.invoke(call.get("args", {}))
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": result,
                    }
                )

        # Print the question and final Gemini answer
        print("\n" + "=" * 75)
        print(f"[Part 4 Q{idx}] {q}")
        print(final_text)
        # Brief pause between questions on free tier
        time.sleep(2)


def main() -> None:
    """Entry point that runs Parts 2, 3, and 4 sequentially using free local embeddings + Gemini."""
    # Check that GEMINI_API_KEY (or GOOGLE_API_KEY) is set in the environment
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    assert api_key, "Missing GEMINI_API_KEY (or GOOGLE_API_KEY) environment variable."

    # Normalize so both GEMINI_API_KEY and GOOGLE_API_KEY work seamlessly
    os.environ.setdefault("GOOGLE_API_KEY", api_key)

    # Initialize Gemini chat model with temperature=0 for consistent answers
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

    # Part 2: Build Chroma store with free local embeddings and check chunk relevance
    vectorstore = build_vector_store(PDF_PATH)
    evaluate_chunk_relevance(vectorstore)

    # Part 3: Answer questions with RAG and compare against ground truth
    run_part3_rag(vectorstore, llm)

    # Part 4: Query the live web CSV via a tool and answer all 6 questions
    run_part4_schedule_tool(llm)


# Only run main() when this file is executed directly as a script
if __name__ == "__main__":
    main()