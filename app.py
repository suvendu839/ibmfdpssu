"""
============================================================
LexAssist AI – Multi-Agent Legal Aid System
============================================================
A complete Agentic AI application powered by:
  • IBM watsonx.ai Studio
  • IBM Granite Models
  • Multi-Agent Orchestration
  • Lightweight RAG (Retrieval-Augmented Generation)

Agents:
  1. Legal Knowledge & Q&A Agent
  2. Contract Reviewer Agent
  3. Compliance Checker Agent
  4. Case Research Agent
  + Master Orchestrator Agent

Suitable for:
  IBM SkillsBuild | Hackathons | Academic Projects | AI Demos
============================================================
"""

# ──────────────────────────────────────────────────────────
# Standard & Third-Party Imports
# ──────────────────────────────────────────────────────────
import os
import re
import json
import math
import textwrap
import traceback
from datetime import datetime
from io import BytesIO

from flask import Flask, request, jsonify, render_template_string

# dotenv – load credentials from .env file
from dotenv import load_dotenv
load_dotenv()

# IBM Watson Machine Learning SDK (watsonx.ai)
# pip install ibm-watsonx-ai
from ibm_watsonx_ai import APIClient, Credentials
from ibm_watsonx_ai.foundation_models import ModelInference
from ibm_watsonx_ai.foundation_models.utils.enums import ModelTypes

# PDF text extraction (optional – gracefully skipped if not installed)
try:
    import PyPDF2
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False

# ──────────────────────────────────────────────────────────
# Flask Application Initialisation
# ──────────────────────────────────────────────────────────
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload limit

# ──────────────────────────────────────────────────────────
# IBM watsonx.ai Credentials  (read from .env)
# ──────────────────────────────────────────────────────────
WATSONX_API_KEY    = os.getenv("WATSONX_API_KEY", "")
WATSONX_PROJECT_ID = os.getenv("WATSONX_PROJECT_ID", "")
WATSONX_URL        = os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com")

# ── IBM Granite Model ID ───────────────────────────────────
GRANITE_MODEL_ID = "ibm/granite-13b-instruct-v2"   # Primary Granite model
# Fallback: "ibm/granite-3b-code-instruct" or "meta-llama/llama-3-1-8b-instruct"

# ──────────────────────────────────────────────────────────
# Legal Disclaimer (appended to every agent response)
# ──────────────────────────────────────────────────────────
LEGAL_DISCLAIMER = (
    "⚖️ **Disclaimer:** LexAssist AI provides educational legal information only "
    "and is not a substitute for advice from a qualified lawyer."
)

# ──────────────────────────────────────────────────────────
# In-Memory RAG Store
# Stores chunked text passages and simple TF-IDF-style vectors
# No external vector database required.
# ──────────────────────────────────────────────────────────
rag_store = {
    "documents": [],   # list of {"title": str, "text": str, "chunks": [str]}
    "chunks":    [],   # flat list of all text chunks across all documents
    "vocab":     {},   # word -> index mapping for TF-IDF
    "vectors":   [],   # list of sparse TF-IDF vectors (dicts)
}

# ══════════════════════════════════════════════════════════
#  SECTION 1 – IBM watsonx.ai Helper Functions
# ══════════════════════════════════════════════════════════

def get_watsonx_model():
    """
    Initialise and return an IBM Granite ModelInference object.
    This is the core IBM watsonx.ai integration point.
    All four agents call this function to obtain the model.
    """
    # ── watsonx.ai authentication ─────────────────────────
    credentials = Credentials(
        url=WATSONX_URL,
        api_key=WATSONX_API_KEY,
    )
    # ── model parameters ──────────────────────────────────
    params = {
        "decoding_method": "greedy",
        "max_new_tokens": 1024,
        "min_new_tokens": 10,
        "temperature": 0.3,
        "top_k": 50,
        "top_p": 0.9,
        "repetition_penalty": 1.1,
    }
    # ── create ModelInference instance ────────────────────
    model = ModelInference(
        model_id=GRANITE_MODEL_ID,
        credentials=credentials,
        project_id=WATSONX_PROJECT_ID,
        params=params,
    )
    return model


def generate_response(prompt: str) -> str:
    """
    Send a prompt to IBM Granite Model and return the generated text.
    This is the universal generate helper used by all agents.

    Args:
        prompt (str): The full instruction + context prompt.

    Returns:
        str: Generated text from IBM Granite.
    """
    try:
        # ── IBM watsonx.ai call ───────────────────────────
        model = get_watsonx_model()
        response = model.generate_text(prompt=prompt)
        return response.strip() if response else "No response generated."
    except Exception as exc:
        # Surface the error clearly for debugging
        error_msg = f"[watsonx.ai Error] {str(exc)}"
        print(error_msg)
        return error_msg


# ══════════════════════════════════════════════════════════
#  SECTION 2 – Lightweight RAG Engine
# ══════════════════════════════════════════════════════════

def chunk_text(text: str, chunk_size: int = 400, overlap: int = 80) -> list:
    """
    Split text into overlapping chunks for RAG indexing.

    Args:
        text (str):       Full document text.
        chunk_size (int): Target words per chunk.
        overlap (int):    Overlapping words between adjacent chunks.

    Returns:
        list[str]: List of text chunks.
    """
    words  = text.split()
    chunks = []
    start  = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap   # slide with overlap
    return chunks


def build_tfidf_vector(text: str, vocab: dict) -> dict:
    """
    Build a simple TF-IDF-style sparse vector for a text chunk.
    No external ML libraries required – pure Python implementation.

    Args:
        text (str):  Text to vectorise.
        vocab (dict): Global vocabulary mapping word -> index.

    Returns:
        dict: Sparse vector {word_index: tf_score}.
    """
    words      = re.findall(r"[a-z]+", text.lower())
    total      = len(words) or 1
    tf         = {}
    for w in words:
        if w in vocab:
            tf[vocab[w]] = tf.get(vocab[w], 0) + 1
    # Normalise by document length
    return {k: v / total for k, v in tf.items()}


def cosine_similarity(vec_a: dict, vec_b: dict) -> float:
    """
    Compute cosine similarity between two sparse vectors.

    Args:
        vec_a, vec_b (dict): Sparse TF vectors.

    Returns:
        float: Cosine similarity score in [0, 1].
    """
    dot   = sum(vec_a.get(k, 0) * v for k, v in vec_b.items())
    mag_a = math.sqrt(sum(v * v for v in vec_a.values())) or 1e-9
    mag_b = math.sqrt(sum(v * v for v in vec_b.values())) or 1e-9
    return dot / (mag_a * mag_b)


def add_document_to_rag(title: str, text: str):
    """
    Index a new document into the in-memory RAG store.
    Steps: chunk → update vocab → build vectors → store.

    Args:
        title (str): Document title / filename.
        text (str):  Full extracted text.
    """
    chunks = chunk_text(text)
    # ── update global vocabulary ──────────────────────────
    for chunk in chunks:
        for word in re.findall(r"[a-z]+", chunk.lower()):
            if word not in rag_store["vocab"]:
                rag_store["vocab"][word] = len(rag_store["vocab"])
    # ── rebuild all vectors (vocab may have grown) ────────
    rag_store["vectors"] = [
        build_tfidf_vector(c, rag_store["vocab"])
        for c in rag_store["chunks"]
    ]
    # ── add new chunks and their vectors ─────────────────
    for chunk in chunks:
        vec = build_tfidf_vector(chunk, rag_store["vocab"])
        rag_store["chunks"].append(chunk)
        rag_store["vectors"].append(vec)
    # ── store document metadata ───────────────────────────
    rag_store["documents"].append({
        "title":  title,
        "text":   text[:500],   # preview only
        "chunks": len(chunks),
    })


def retrieve_context(query: str, top_k: int = 4) -> str:
    """
    Retrieve the most relevant text passages for a given query.
    Uses cosine similarity over TF-IDF vectors (pure Python RAG).

    Args:
        query (str):  User's question or analysis request.
        top_k (int):  Number of top passages to return.

    Returns:
        str: Concatenated relevant passages, or empty string if no docs.
    """
    if not rag_store["chunks"]:
        return ""   # No documents uploaded yet
    # ── vectorise the query ───────────────────────────────
    query_vec = build_tfidf_vector(query, rag_store["vocab"])
    # ── score all chunks ──────────────────────────────────
    scores = [
        cosine_similarity(query_vec, vec)
        for vec in rag_store["vectors"]
    ]
    # ── pick top-k ────────────────────────────────────────
    ranked   = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
    top_idxs = [i for i, _ in ranked[:top_k]]
    passages = [rag_store["chunks"][i] for i in top_idxs]
    return "\n\n---\n\n".join(passages)


def extract_text_from_file(file_bytes: bytes, filename: str) -> str:
    """
    Extract plain text from an uploaded PDF or TXT file.

    Args:
        file_bytes (bytes): Raw uploaded file bytes.
        filename (str):     Original filename (used to detect format).

    Returns:
        str: Extracted plain text.
    """
    fname_lower = filename.lower()
    if fname_lower.endswith(".txt"):
        return file_bytes.decode("utf-8", errors="replace")
    elif fname_lower.endswith(".pdf"):
        if not PDF_SUPPORT:
            return "[PDF support requires PyPDF2. pip install PyPDF2]"
        try:
            reader = PyPDF2.PdfReader(BytesIO(file_bytes))
            pages  = [page.extract_text() or "" for page in reader.pages]
            return "\n".join(pages)
        except Exception as exc:
            return f"[PDF extraction error: {exc}]"
    else:
        # Attempt to decode as UTF-8 text fallback
        return file_bytes.decode("utf-8", errors="replace")


# ══════════════════════════════════════════════════════════
#  SECTION 3 – Four Specialised Legal Agents
# ══════════════════════════════════════════════════════════

# ──────────────────────────────────────────────────────────
# AGENT 1: Legal Knowledge & Q&A Agent
# ──────────────────────────────────────────────────────────
def legal_qa_agent(question: str) -> dict:
    """
    Agent 1 – Legal Knowledge & Q&A Agent.
    Powered by IBM Granite Model.

    Explains legal concepts, terminology, and answers general
    legal questions in plain language for non-lawyers.

    Args:
        question (str): The user's legal question.

    Returns:
        dict: {agent, response, rag_used, disclaimer}
    """
    # ── retrieve relevant RAG context (if documents uploaded) ──
    context = retrieve_context(question)
    context_block = (
        f"\n\nRelevant Legal Reference:\n{context}\n"
        if context else ""
    )
    # ── construct IBM Granite prompt ──────────────────────
    prompt = textwrap.dedent(f"""
    You are LexAssist Legal Q&A Agent, an expert legal assistant powered by IBM Granite.
    Your role is to explain legal concepts clearly and simply for everyday people.
    Always be accurate, helpful, and easy to understand.
    {context_block}
    User Question: {question}

    Provide a clear, structured answer with:
    1. Simple Explanation
    2. Key Points to Know
    3. Practical Implications
    4. When to Seek Legal Help

    Answer:
    """).strip()

    # ── IBM watsonx.ai call ───────────────────────────────
    answer = generate_response(prompt)

    return {
        "agent":      "Legal Knowledge & Q&A Agent",
        "agent_icon": "⚖️",
        "reasoning":  "User asked a general legal question. Routing to Legal Q&A Agent for plain-language explanation.",
        "response":   answer,
        "rag_used":   bool(context),
        "disclaimer": LEGAL_DISCLAIMER,
    }


# ──────────────────────────────────────────────────────────
# AGENT 2: Contract Reviewer Agent
# ──────────────────────────────────────────────────────────
def contract_reviewer_agent(contract_text: str) -> dict:
    """
    Agent 2 – Contract Reviewer Agent.
    Powered by IBM Granite Model.

    Analyses contracts, agreements, policies, and legal documents.
    Identifies key clauses, obligations, risks, and ambiguities.

    Args:
        contract_text (str): Full text of the contract/document.

    Returns:
        dict: {agent, summary, obligations, risks, clauses, disclaimer}
    """
    # ── truncate very long contracts ──────────────────────
    truncated = contract_text[:4000]

    # ── construct IBM Granite analysis prompt ─────────────
    prompt = textwrap.dedent(f"""
    You are LexAssist Contract Reviewer Agent, a legal document analyst powered by IBM Granite.
    Analyse the following legal document carefully and provide a comprehensive review.

    Legal Document:
    \"\"\"
    {truncated}
    \"\"\"

    Provide a structured analysis with these sections:

    ## CONTRACT SUMMARY
    (Brief overview of what this document is about)

    ## KEY OBLIGATIONS
    (List the main duties and responsibilities of each party)

    ## POTENTIAL RISKS
    (Identify concerning clauses, one-sided terms, or problematic language)

    ## IMPORTANT CLAUSES
    (Highlight the most critical clauses that need attention)

    ## AMBIGUOUS LANGUAGE
    (Flag any unclear terms that could cause disputes)

    ## RECOMMENDATION
    (Overall assessment and next steps)

    Analysis:
    """).strip()

    # ── IBM watsonx.ai call ───────────────────────────────
    analysis = generate_response(prompt)

    return {
        "agent":      "Contract Reviewer Agent",
        "agent_icon": "📄",
        "reasoning":  "Document uploaded for review. Routing to Contract Reviewer Agent for clause analysis and risk detection.",
        "response":   analysis,
        "rag_used":   False,
        "disclaimer": LEGAL_DISCLAIMER,
    }


# ──────────────────────────────────────────────────────────
# AGENT 3: Compliance Checker Agent
# ──────────────────────────────────────────────────────────
def compliance_checker_agent(policy_text: str, compliance_type: str = "General") -> dict:
    """
    Agent 3 – Compliance Checker Agent.
    Powered by IBM Granite Model.

    Reviews policies or business practices against compliance
    standards (GDPR, ISO, general business law, etc.).

    Args:
        policy_text (str):     Text of the policy or practice description.
        compliance_type (str): Compliance framework (GDPR, ISO, General, etc.)

    Returns:
        dict: {agent, score, issues, improvements, response, disclaimer}
    """
    # ── retrieve RAG context for compliance knowledge ─────
    context = retrieve_context(f"{compliance_type} compliance requirements")
    context_block = (
        f"\n\nRelevant Compliance Reference:\n{context}\n"
        if context else ""
    )
    truncated = policy_text[:3500]
    # ── construct IBM Granite compliance prompt ───────────
    prompt = textwrap.dedent(f"""
    You are LexAssist Compliance Checker Agent, a regulatory compliance expert powered by IBM Granite.
    Review the following policy/practice for compliance with {compliance_type} standards.
    {context_block}
    Policy/Practice to Review:
    \"\"\"
    {truncated}
    \"\"\"

    Provide a structured compliance assessment:

    ## COMPLIANCE SCORE
    (Rate compliance: Excellent / Good / Fair / Poor and give a percentage estimate)

    ## COMPLIANCE STATUS
    (Overall pass/fail assessment with brief explanation)

    ## IDENTIFIED ISSUES
    (List specific compliance gaps or violations found)

    ## MISSING REQUIREMENTS
    (List required elements that are absent)

    ## RISK ASSESSMENT
    (Describe potential legal and regulatory risks)

    ## IMPROVEMENT SUGGESTIONS
    (Provide specific, actionable recommendations)

    ## PRIORITY ACTIONS
    (Top 3 urgent steps to improve compliance)

    Compliance Review:
    """).strip()

    # ── IBM watsonx.ai call ───────────────────────────────
    result = generate_response(prompt)

    return {
        "agent":      "Compliance Checker Agent",
        "agent_icon": "✅",
        "reasoning":  f"Compliance check requested for '{compliance_type}'. Routing to Compliance Checker Agent.",
        "response":   result,
        "rag_used":   bool(context),
        "disclaimer": LEGAL_DISCLAIMER,
    }


# ──────────────────────────────────────────────────────────
# AGENT 4: Case Research Agent
# ──────────────────────────────────────────────────────────
def case_research_agent(query: str) -> dict:
    """
    Agent 4 – Case Research Agent.
    Powered by IBM Granite Model with RAG enhancement.

    Retrieves and explains legal precedents, judgments, and
    legal principles from uploaded legal resources.

    Args:
        query (str): The case research question or topic.

    Returns:
        dict: {agent, response, rag_used, disclaimer}
    """
    # ── RAG retrieval – core feature of case research ─────
    context = retrieve_context(query, top_k=5)
    context_block = (
        f"\n\nRelevant Legal Documents / Precedents:\n{context}\n"
        if context else "\n(No legal documents uploaded yet. Providing general knowledge.)\n"
    )
    # ── construct IBM Granite research prompt ─────────────
    prompt = textwrap.dedent(f"""
    You are LexAssist Case Research Agent, a legal research specialist powered by IBM Granite.
    Help the user understand relevant legal cases, precedents, and principles.
    {context_block}
    Research Query: {query}

    Provide a structured research summary:

    ## CASE OVERVIEW
    (Brief overview of the legal area and relevant cases)

    ## KEY LEGAL PRECEDENTS
    (Describe important cases and their outcomes)

    ## LEGAL PRINCIPLES ESTABLISHED
    (Explain the legal rules and principles from these cases)

    ## KEY FINDINGS
    (Summarise the most important judicial findings)

    ## LEGAL IMPLICATIONS
    (Explain what these cases mean for similar situations)

    ## PRACTICAL TAKEAWAYS
    (How can this legal knowledge be applied?)

    Research Summary:
    """).strip()

    # ── IBM watsonx.ai call ───────────────────────────────
    research = generate_response(prompt)

    return {
        "agent":      "Case Research Agent",
        "agent_icon": "🔍",
        "reasoning":  "Case/precedent research requested. Routing to Case Research Agent with RAG-enhanced retrieval.",
        "response":   research,
        "rag_used":   bool(context),
        "disclaimer": LEGAL_DISCLAIMER,
    }


# ══════════════════════════════════════════════════════════
#  SECTION 4 – Master Orchestrator Agent
# ══════════════════════════════════════════════════════════

def orchestrate_agents(user_input: str, context: dict = None) -> dict:
    """
    Master Orchestrator Agent – the brain of LexAssist AI.

    Analyses user intent and routes to the most appropriate
    specialised legal agent. Can combine outputs from multiple
    agents for complex queries.

    Intent Detection Keywords:
      • contract/agreement/document → Contract Reviewer Agent
      • compliance/gdpr/policy/regulation → Compliance Checker Agent
      • case/precedent/judgment/ruling → Case Research Agent
      • default → Legal Q&A Agent

    Args:
        user_input (str): Raw user message.
        context (dict):   Optional additional context (e.g., uploaded text).

    Returns:
        dict: Combined orchestrated response with agent metadata.
    """
    if context is None:
        context = {}

    # ── lowercase input for keyword matching ──────────────
    lower_input = user_input.lower()

    # ── intent detection – keyword-based routing ──────────
    contract_keywords    = ["contract", "agreement", "clause", "terms", "deed",
                            "memorandum", "mou", "nda", "lease", "licence", "license",
                            "review this", "analyse this", "check this document"]
    compliance_keywords  = ["compliance", "comply", "gdpr", "regulation", "policy",
                            "iso", "hipaa", "ccpa", "data protection", "regulatory",
                            "compliant", "audit", "standard"]
    case_keywords        = ["case", "precedent", "judgment", "ruling", "court",
                            "lawsuit", "litigation", "plaintiff", "defendant",
                            "verdict", "appeal", "legal history"]

    # ── determine primary agent ───────────────────────────
    if any(kw in lower_input for kw in contract_keywords) or context.get("document_text"):
        selected_agent = "contract"
        reasoning = (
            "Detected contract/document-related keywords or uploaded document. "
            "Orchestrator selected Contract Reviewer Agent for detailed clause and risk analysis."
        )
    elif any(kw in lower_input for kw in compliance_keywords):
        selected_agent = "compliance"
        reasoning = (
            "Detected compliance/regulatory keywords. "
            "Orchestrator selected Compliance Checker Agent to assess regulatory adherence."
        )
    elif any(kw in lower_input for kw in case_keywords):
        selected_agent = "case_research"
        reasoning = (
            "Detected case/precedent research keywords. "
            "Orchestrator selected Case Research Agent with RAG-enhanced retrieval."
        )
    else:
        selected_agent = "legal_qa"
        reasoning = (
            "General legal question detected. "
            "Orchestrator selected Legal Q&A Agent to provide a plain-language explanation."
        )

    # ── dispatch to selected agent ────────────────────────
    if selected_agent == "contract":
        doc_text = context.get("document_text", user_input)
        result   = contract_reviewer_agent(doc_text)
    elif selected_agent == "compliance":
        compliance_type = context.get("compliance_type", "General")
        doc_text        = context.get("document_text", user_input)
        result          = compliance_checker_agent(doc_text, compliance_type)
    elif selected_agent == "case_research":
        result = case_research_agent(user_input)
    else:
        result = legal_qa_agent(user_input)

    # ── attach orchestrator metadata ──────────────────────
    result["orchestrator_reasoning"] = reasoning
    result["selected_agent"]         = selected_agent
    result["timestamp"]              = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return result


# ══════════════════════════════════════════════════════════
#  SECTION 5 – Flask API Routes
# ══════════════════════════════════════════════════════════

@app.route("/")
def index():
    """Serve the main single-page application."""
    return render_template_string(HTML_TEMPLATE)


@app.route("/api/chat", methods=["POST"])
def api_chat():
    """
    API endpoint for the legal chat interface.
    Accepts a user message and returns the orchestrated agent response.
    POST body: {"message": "What is a non-disclosure agreement?"}
    """
    data    = request.get_json(silent=True) or {}
    message = data.get("message", "").strip()
    if not message:
        return jsonify({"error": "No message provided."}), 400
    result = orchestrate_agents(message)
    return jsonify(result)


@app.route("/api/analyze-contract", methods=["POST"])
def api_analyze_contract():
    """
    API endpoint for contract document analysis.
    Accepts multipart form with a file OR raw text.
    Form fields: file (PDF/TXT), or text (plain string)
    """
    document_text = ""
    # ── handle file upload ────────────────────────────────
    if "file" in request.files:
        f     = request.files["file"]
        fbytes = f.read()
        document_text = extract_text_from_file(fbytes, f.filename)
    # ── handle direct text paste ─────────────────────────
    elif "text" in request.form:
        document_text = request.form["text"]
    else:
        return jsonify({"error": "No file or text provided."}), 400

    if not document_text.strip():
        return jsonify({"error": "Could not extract text from the document."}), 400

    result = contract_reviewer_agent(document_text)
    return jsonify(result)


@app.route("/api/check-compliance", methods=["POST"])
def api_check_compliance():
    """
    API endpoint for compliance checking.
    Form fields: text (policy text), compliance_type (GDPR/ISO/General/etc.)
    """
    data            = request.get_json(silent=True) or {}
    policy_text     = data.get("text", "").strip()
    compliance_type = data.get("compliance_type", "General").strip()

    if not policy_text:
        return jsonify({"error": "No policy text provided."}), 400

    result = compliance_checker_agent(policy_text, compliance_type)
    return jsonify(result)


@app.route("/api/case-research", methods=["POST"])
def api_case_research():
    """
    API endpoint for case research.
    POST body: {"query": "landmark cases on intellectual property"}
    """
    data  = request.get_json(silent=True) or {}
    query = data.get("query", "").strip()
    if not query:
        return jsonify({"error": "No research query provided."}), 400
    result = case_research_agent(query)
    return jsonify(result)


@app.route("/api/upload-document", methods=["POST"])
def api_upload_document():
    """
    API endpoint to upload a legal document into the RAG store.
    The document will be indexed and used to enhance all agent responses.
    Form fields: file (PDF/TXT), title (optional document title)
    """
    if "file" not in request.files:
        return jsonify({"error": "No file provided."}), 400

    f      = request.files["file"]
    title  = request.form.get("title", f.filename)
    fbytes = f.read()
    text   = extract_text_from_file(fbytes, f.filename)

    if not text.strip():
        return jsonify({"error": "Could not extract text from the document."}), 400

    add_document_to_rag(title, text)

    return jsonify({
        "success":        True,
        "message":        f"Document '{title}' indexed successfully into RAG store.",
        "total_documents": len(rag_store["documents"]),
        "total_chunks":   len(rag_store["chunks"]),
        "documents":      [d["title"] for d in rag_store["documents"]],
    })


@app.route("/api/rag-status", methods=["GET"])
def api_rag_status():
    """Return current RAG store statistics."""
    return jsonify({
        "total_documents": len(rag_store["documents"]),
        "total_chunks":    len(rag_store["chunks"]),
        "vocab_size":      len(rag_store["vocab"]),
        "documents":       [{"title": d["title"], "chunks": d["chunks"]}
                            for d in rag_store["documents"]],
    })


# ══════════════════════════════════════════════════════════
#  SECTION 6 – Single-Page Application HTML Template
#  Professional Legal Theme | Bootstrap 5 | Fully Inline
# ══════════════════════════════════════════════════════════

HTML_TEMPLATE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>LexAssist AI – Multi-Agent Legal Aid System</title>
  <!-- Bootstrap 5 CDN -->
  <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css" rel="stylesheet"/>
  <link href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.3/font/bootstrap-icons.css" rel="stylesheet"/>
  <style>
    :root {
      --primary:   #1a3a5c;
      --secondary: #2e6da4;
      --accent:    #d4a017;
      --light-bg:  #f4f6f9;
      --card-bg:   #ffffff;
      --border:    #dce3ed;
      --text:      #212529;
      --muted:     #6c757d;
      --success:   #198754;
      --danger:    #dc3545;
    }
    body { background: var(--light-bg); font-family: 'Segoe UI', system-ui, sans-serif; color: var(--text); }

    /* ── Top Navigation ── */
    .navbar-brand { font-weight: 700; font-size: 1.3rem; letter-spacing: .5px; }
    .navbar { background: var(--primary) !important; }
    .navbar .nav-link { color: rgba(255,255,255,.82) !important; }
    .navbar .nav-link.active, .navbar .nav-link:hover { color: var(--accent) !important; }

    /* ── Hero Banner ── */
    .hero {
      background: linear-gradient(135deg, var(--primary) 0%, var(--secondary) 100%);
      color: #fff; padding: 2.2rem 0; text-align: center;
    }
    .hero h1 { font-size: 2rem; font-weight: 700; }
    .hero .badge-ibm { background: var(--accent); color: #000; font-weight: 600; padding: .35rem .75rem; border-radius: 20px; font-size: .78rem; }

    /* ── Tabs ── */
    .nav-tabs .nav-link { color: var(--secondary); font-weight: 500; }
    .nav-tabs .nav-link.active { color: var(--primary); font-weight: 700; border-bottom: 3px solid var(--accent); }

    /* ── Chat ── */
    #chatBox { height: 420px; overflow-y: auto; background: #f8f9fb; border-radius: 10px; padding: 1rem; border: 1px solid var(--border); }
    .msg-user { background: var(--secondary); color: #fff; border-radius: 16px 16px 4px 16px; padding: .6rem 1rem; max-width: 80%; margin-left: auto; margin-bottom: .6rem; font-size: .92rem; }
    .msg-agent { background: #fff; border: 1px solid var(--border); border-radius: 16px 16px 16px 4px; padding: .6rem 1rem; max-width: 92%; margin-bottom: .6rem; font-size: .92rem; }
    .agent-tag { font-size: .72rem; font-weight: 700; color: var(--secondary); margin-bottom: .2rem; }

    /* ── Agent Cards ── */
    .agent-card { border: 2px solid var(--border); border-radius: 12px; padding: 1.1rem; background: var(--card-bg); transition: border-color .2s, transform .2s; cursor: default; }
    .agent-card.active-agent { border-color: var(--accent); transform: translateY(-3px); box-shadow: 0 4px 18px rgba(212,160,23,.18); }
    .agent-icon { font-size: 2rem; }
    .agent-title { font-weight: 700; color: var(--primary); font-size: .95rem; }
    .agent-desc { font-size: .8rem; color: var(--muted); }

    /* ── Result Panels ── */
    .result-box { background: #fff; border: 1px solid var(--border); border-radius: 10px; padding: 1.2rem; min-height: 120px; font-size: .9rem; white-space: pre-wrap; word-break: break-word; }
    .result-box h2, .result-box h3, .result-box h4 { color: var(--primary); }

    /* ── Compliance Score ── */
    .score-ring { width: 90px; height: 90px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-size: 1.4rem; font-weight: 700; border: 6px solid var(--success); color: var(--success); }

    /* ── Spinner ── */
    .spinner-border-sm { width: 1rem; height: 1rem; }

    /* ── Upload zone ── */
    .upload-zone { border: 2px dashed var(--secondary); border-radius: 10px; padding: 2rem; text-align: center; cursor: pointer; color: var(--secondary); transition: background .2s; }
    .upload-zone:hover { background: #e8f0fb; }

    /* ── RAG badge ── */
    .rag-badge { background: #e8f5e9; color: #2e7d32; border-radius: 6px; padding: .15rem .5rem; font-size: .72rem; font-weight: 600; }
    .no-rag-badge { background: #fff3e0; color: #e65100; border-radius: 6px; padding: .15rem .5rem; font-size: .72rem; font-weight: 600; }

    /* ── Disclaimer ── */
    .disclaimer { background: #fff8e1; border-left: 4px solid var(--accent); border-radius: 6px; padding: .6rem 1rem; font-size: .8rem; color: #5d4037; margin-top: .8rem; }

    /* ── Orchestrator panel ── */
    .orch-panel { background: #e3f2fd; border: 1px solid #90caf9; border-radius: 10px; padding: 1rem; font-size: .85rem; }
    .orch-label { font-weight: 700; color: #1565c0; }

    /* ── IBM badge ── */
    .ibm-badge { background: #0062ff; color: #fff; border-radius: 4px; font-size: .7rem; padding: .1rem .45rem; font-weight: 700; letter-spacing: .5px; }

    /* ── scrollbar ── */
    #chatBox::-webkit-scrollbar { width: 6px; }
    #chatBox::-webkit-scrollbar-track { background: #f1f1f1; }
    #chatBox::-webkit-scrollbar-thumb { background: #c5cfe0; border-radius: 3px; }

    footer { border-top: 1px solid var(--border); padding: 1.2rem 0; text-align: center; color: var(--muted); font-size: .78rem; margin-top: 2rem; }
  </style>
</head>
<body>

<!-- ═══════════════════════════════════════════ NAVBAR ═════ -->
<nav class="navbar navbar-expand-lg navbar-dark">
  <div class="container">
    <span class="navbar-brand">
      <i class="bi bi-scale me-2"></i>LexAssist AI
      <span class="ibm-badge ms-2">IBM watsonx.ai</span>
    </span>
    <div class="collapse navbar-collapse">
      <ul class="navbar-nav ms-auto">
        <li class="nav-item"><a class="nav-link active" href="#" onclick="showTab('chat')">Chat</a></li>
        <li class="nav-item"><a class="nav-link" href="#" onclick="showTab('contract')">Contract Review</a></li>
        <li class="nav-item"><a class="nav-link" href="#" onclick="showTab('compliance')">Compliance</a></li>
        <li class="nav-item"><a class="nav-link" href="#" onclick="showTab('research')">Case Research</a></li>
        <li class="nav-item"><a class="nav-link" href="#" onclick="showTab('rag')">RAG Documents</a></li>
      </ul>
    </div>
  </div>
</nav>

<!-- ═══════════════════════════════════════════ HERO ═════ -->
<div class="hero">
  <div class="container">
    <h1><i class="bi bi-robot me-2"></i>LexAssist AI</h1>
    <p class="mb-2 opacity-75">Multi-Agent Legal Aid System • Powered by IBM Granite Models</p>
    <span class="badge-ibm me-2"><i class="bi bi-cpu me-1"></i>IBM watsonx.ai Studio</span>
    <span class="badge-ibm me-2"><i class="bi bi-diamond me-1"></i>IBM Granite Models</span>
    <span class="badge-ibm"><i class="bi bi-diagram-3 me-1"></i>Agentic AI Architecture</span>
  </div>
</div>

<div class="container my-4">

  <!-- ═══════════════════════════════ AGENT CARDS ═══════ -->
  <div class="row g-3 mb-4" id="agentCards">
    <div class="col-6 col-md-3">
      <div class="agent-card" id="card-legal_qa">
        <div class="agent-icon">⚖️</div>
        <div class="agent-title mt-1">Legal Q&amp;A Agent</div>
        <div class="agent-desc">Explains legal concepts in plain language</div>
      </div>
    </div>
    <div class="col-6 col-md-3">
      <div class="agent-card" id="card-contract">
        <div class="agent-icon">📄</div>
        <div class="agent-title mt-1">Contract Reviewer</div>
        <div class="agent-desc">Analyses clauses, risks &amp; obligations</div>
      </div>
    </div>
    <div class="col-6 col-md-3">
      <div class="agent-card" id="card-compliance">
        <div class="agent-icon">✅</div>
        <div class="agent-title mt-1">Compliance Checker</div>
        <div class="agent-desc">Checks regulatory compliance gaps</div>
      </div>
    </div>
    <div class="col-6 col-md-3">
      <div class="agent-card" id="card-case_research">
        <div class="agent-icon">🔍</div>
        <div class="agent-title mt-1">Case Research Agent</div>
        <div class="agent-desc">Retrieves precedents &amp; legal principles</div>
      </div>
    </div>
  </div>

  <!-- ═══════════════════════════════ MAIN TABS ═════════ -->
  <div id="tab-chat" class="tab-pane">
    <div class="row g-4">
      <div class="col-lg-8">
        <div class="card border-0 shadow-sm">
          <div class="card-header bg-white border-bottom fw-bold text-primary">
            <i class="bi bi-chat-dots me-2"></i>Legal Assistant Chat
          </div>
          <div class="card-body">
            <div id="chatBox"></div>
            <div class="input-group mt-3">
              <input type="text" id="chatInput" class="form-control" placeholder="Ask a legal question…" />
              <button class="btn btn-primary" onclick="sendChat()">
                <i class="bi bi-send me-1"></i>Send
              </button>
            </div>
            <div class="mt-2 d-flex flex-wrap gap-2">
              <span class="badge bg-light text-secondary border" style="cursor:pointer" onclick="fillChat('What is a non-disclosure agreement?')">What is an NDA?</span>
              <span class="badge bg-light text-secondary border" style="cursor:pointer" onclick="fillChat('What are consumer rights under warranty law?')">Consumer Rights</span>
              <span class="badge bg-light text-secondary border" style="cursor:pointer" onclick="fillChat('What is breach of contract?')">Breach of Contract</span>
              <span class="badge bg-light text-secondary border" style="cursor:pointer" onclick="fillChat('What is intellectual property?')">Intellectual Property</span>
            </div>
          </div>
        </div>
      </div>
      <div class="col-lg-4">
        <!-- Orchestrator Reasoning Panel -->
        <div class="card border-0 shadow-sm mb-3">
          <div class="card-header bg-white border-bottom fw-bold text-primary">
            <i class="bi bi-diagram-3 me-2"></i>Agent Orchestrator
          </div>
          <div class="card-body" id="orchPanel">
            <p class="text-muted small">Ask a question to see the Orchestrator in action.</p>
          </div>
        </div>
        <div class="card border-0 shadow-sm">
          <div class="card-header bg-white border-bottom fw-bold text-primary">
            <i class="bi bi-info-circle me-2"></i>About LexAssist AI
          </div>
          <div class="card-body small text-muted">
            <p>LexAssist AI uses <strong>4 specialised agents</strong> orchestrated by a Master Orchestrator to handle any legal query.</p>
            <p>Powered by <strong>IBM Granite Models</strong> via <strong>IBM watsonx.ai Studio</strong> with a built-in <strong>RAG engine</strong> for document-enhanced answers.</p>
          </div>
        </div>
      </div>
    </div>
  </div>

  <!-- ═══════════════════════ CONTRACT REVIEW TAB ═══════ -->
  <div id="tab-contract" class="tab-pane d-none">
    <div class="row g-4">
      <div class="col-lg-5">
        <div class="card border-0 shadow-sm">
          <div class="card-header bg-white border-bottom fw-bold text-primary">
            <i class="bi bi-file-earmark-text me-2"></i>Upload Contract / Document
          </div>
          <div class="card-body">
            <div class="upload-zone mb-3" onclick="document.getElementById('contractFile').click()">
              <i class="bi bi-cloud-upload fs-3"></i>
              <p class="mb-0 mt-1">Click to upload PDF or TXT</p>
              <small class="text-muted">Max 16MB</small>
              <input type="file" id="contractFile" accept=".pdf,.txt" class="d-none" onchange="previewFile()"/>
            </div>
            <div id="filePreview" class="d-none mb-3">
              <span class="badge bg-success"><i class="bi bi-check-circle me-1"></i><span id="fileName"></span></span>
            </div>
            <p class="text-muted small mb-1">Or paste contract text:</p>
            <textarea id="contractText" class="form-control mb-3" rows="6" placeholder="Paste contract text here…"></textarea>
            <button class="btn btn-primary w-100" onclick="analyzeContract()">
              <i class="bi bi-search me-1"></i>Analyse Contract
            </button>
          </div>
        </div>
      </div>
      <div class="col-lg-7">
        <div class="card border-0 shadow-sm">
          <div class="card-header bg-white border-bottom fw-bold text-primary">
            <i class="bi bi-clipboard-check me-2"></i>Contract Analysis Results
            <span id="contractRagBadge" class="ms-2"></span>
          </div>
          <div class="card-body">
            <div id="contractResult" class="result-box">
              <span class="text-muted">Upload a contract or paste text to see the analysis here.</span>
            </div>
            <div id="contractDisclaimer" class="disclaimer d-none"></div>
          </div>
        </div>
      </div>
    </div>
  </div>

  <!-- ═════════════════════════ COMPLIANCE TAB ══════════ -->
  <div id="tab-compliance" class="tab-pane d-none">
    <div class="row g-4">
      <div class="col-lg-5">
        <div class="card border-0 shadow-sm">
          <div class="card-header bg-white border-bottom fw-bold text-primary">
            <i class="bi bi-shield-check me-2"></i>Compliance Review Input
          </div>
          <div class="card-body">
            <div class="mb-3">
              <label class="form-label fw-semibold">Compliance Framework</label>
              <select id="complianceType" class="form-select">
                <option value="General">General Business Law</option>
                <option value="GDPR">GDPR – Data Protection</option>
                <option value="ISO 27001">ISO 27001 – Information Security</option>
                <option value="HIPAA">HIPAA – Healthcare Privacy</option>
                <option value="CCPA">CCPA – California Privacy</option>
                <option value="Consumer Law">Consumer Protection Law</option>
                <option value="Employment Law">Employment Law</option>
              </select>
            </div>
            <textarea id="complianceText" class="form-control mb-3" rows="8" placeholder="Paste your policy, business practice, or procedure here…"></textarea>
            <button class="btn btn-success w-100" onclick="checkCompliance()">
              <i class="bi bi-shield-check me-1"></i>Check Compliance
            </button>
          </div>
        </div>
      </div>
      <div class="col-lg-7">
        <div class="card border-0 shadow-sm">
          <div class="card-header bg-white border-bottom fw-bold text-primary">
            <i class="bi bi-bar-chart me-2"></i>Compliance Assessment Results
          </div>
          <div class="card-body">
            <div id="complianceResult" class="result-box">
              <span class="text-muted">Enter a policy and select a compliance framework to see the assessment.</span>
            </div>
            <div id="complianceDisclaimer" class="disclaimer d-none"></div>
          </div>
        </div>
      </div>
    </div>
  </div>

  <!-- ═══════════════════════ CASE RESEARCH TAB ════════ -->
  <div id="tab-research" class="tab-pane d-none">
    <div class="row g-4">
      <div class="col-lg-5">
        <div class="card border-0 shadow-sm">
          <div class="card-header bg-white border-bottom fw-bold text-primary">
            <i class="bi bi-search me-2"></i>Case Research Query
          </div>
          <div class="card-body">
            <textarea id="researchQuery" class="form-control mb-3" rows="5" placeholder="E.g. Landmark cases on intellectual property infringement…"></textarea>
            <div class="mb-3 d-flex flex-wrap gap-2">
              <span class="badge bg-light text-secondary border" style="cursor:pointer" onclick="fillResearch('Landmark cases on intellectual property rights')">IP Rights</span>
              <span class="badge bg-light text-secondary border" style="cursor:pointer" onclick="fillResearch('Data privacy and GDPR enforcement cases')">GDPR Cases</span>
              <span class="badge bg-light text-secondary border" style="cursor:pointer" onclick="fillResearch('Contract breach remedies and court judgments')">Breach Remedies</span>
              <span class="badge bg-light text-secondary border" style="cursor:pointer" onclick="fillResearch('Employment discrimination legal precedents')">Employment Law</span>
            </div>
            <button class="btn btn-warning w-100 text-dark fw-bold" onclick="doResearch()">
              <i class="bi bi-search me-1"></i>Research Cases
            </button>
          </div>
        </div>
      </div>
      <div class="col-lg-7">
        <div class="card border-0 shadow-sm">
          <div class="card-header bg-white border-bottom fw-bold text-primary">
            <i class="bi bi-journal-text me-2"></i>Case Research Results
            <span id="researchRagBadge" class="ms-2"></span>
          </div>
          <div class="card-body">
            <div id="researchResult" class="result-box">
              <span class="text-muted">Enter a research query to find relevant cases and legal precedents.</span>
            </div>
            <div id="researchDisclaimer" class="disclaimer d-none"></div>
          </div>
        </div>
      </div>
    </div>
  </div>

  <!-- ═══════════════════════ RAG DOCUMENTS TAB ════════ -->
  <div id="tab-rag" class="tab-pane d-none">
    <div class="row g-4">
      <div class="col-lg-5">
        <div class="card border-0 shadow-sm">
          <div class="card-header bg-white border-bottom fw-bold text-primary">
            <i class="bi bi-database-add me-2"></i>Add Document to RAG Store
          </div>
          <div class="card-body">
            <p class="small text-muted mb-3">
              Upload legal acts, court judgments, policies, or compliance guides.
              These will be indexed and used to enhance all agent responses.
            </p>
            <div class="mb-3">
              <label class="form-label fw-semibold">Document Title (optional)</label>
              <input type="text" id="ragTitle" class="form-control" placeholder="E.g. GDPR Regulation 2016/679"/>
            </div>
            <div class="upload-zone mb-3" onclick="document.getElementById('ragFile').click()">
              <i class="bi bi-file-earmark-plus fs-3"></i>
              <p class="mb-0 mt-1">Click to upload PDF or TXT</p>
              <input type="file" id="ragFile" accept=".pdf,.txt" class="d-none" onchange="showRagFileName()"/>
            </div>
            <div id="ragFilePreview" class="mb-3"></div>
            <button class="btn btn-primary w-100" onclick="uploadRagDocument()">
              <i class="bi bi-database-add me-1"></i>Index Document
            </button>
          </div>
        </div>
      </div>
      <div class="col-lg-7">
        <div class="card border-0 shadow-sm">
          <div class="card-header bg-white border-bottom fw-bold text-primary">
            <i class="bi bi-database me-2"></i>RAG Knowledge Base Status
          </div>
          <div class="card-body">
            <div id="ragStatus">
              <p class="text-muted">Loading RAG status…</p>
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>

</div><!-- /container -->

<!-- ═══════════════════════════════════════════ FOOTER ═════ -->
<footer>
  <div class="container">
    <p class="mb-1">⚖️ LexAssist AI provides educational legal information only and is not a substitute for advice from a qualified lawyer.</p>
    <p class="text-muted" style="font-size:.72rem">
      Built with <strong>IBM watsonx.ai Studio</strong> • <strong>IBM Granite Models</strong> •
      Agentic AI Architecture • Multi-Agent Orchestration
    </p>
    <p class="text-muted" style="font-size:.72rem; border-top: 1px solid #e5e7eb; padding-top:.5rem; margin-top:.5rem">
      Made with IBM Bob
    </p>
  </div>
</footer>

<!-- Bootstrap JS -->
<script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/js/bootstrap.bundle.min.js"></script>
<script>
// ═══════════════════════════════════════════════════════════
//  LexAssist AI – Front-end JavaScript
// ═══════════════════════════════════════════════════════════

// ── Tab Navigation ───────────────────────────────────────
function showTab(name) {
  document.querySelectorAll('.tab-pane').forEach(p => p.classList.add('d-none'));
  document.getElementById('tab-' + name).classList.remove('d-none');
  if (name === 'rag') loadRagStatus();
}

// ── Highlight the active agent card ─────────────────────
function setActiveAgent(agentKey) {
  document.querySelectorAll('.agent-card').forEach(c => c.classList.remove('active-agent'));
  const card = document.getElementById('card-' + agentKey);
  if (card) card.classList.add('active-agent');
}

// ── Render Markdown-style headings in result boxes ──────
function renderMarkdown(text) {
  if (!text) return '';
  return text
    .replace(/^## (.+)$/gm, '<h5 class="mt-3 mb-1 fw-bold text-primary">$1</h5>')
    .replace(/^### (.+)$/gm, '<h6 class="mt-2 mb-1 fw-semibold">$1</h6>')
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/\*(.+?)\*/g, '<em>$1</em>')
    .replace(/\n/g, '<br/>');
}

// ── Spinner HTML ─────────────────────────────────────────
function spinnerHtml(label) {
  return `<div class="d-flex align-items-center gap-2 text-primary">
    <div class="spinner-border spinner-border-sm" role="status"></div>
    <span>${label}</span>
  </div>`;
}

// ─────────────────────────────────────────────────────────
// CHAT
// ─────────────────────────────────────────────────────────
function fillChat(q) {
  document.getElementById('chatInput').value = q;
}

function appendMessage(html, type) {
  const box = document.getElementById('chatBox');
  const div = document.createElement('div');
  div.className = type === 'user' ? 'msg-user' : 'msg-agent';
  div.innerHTML = html;
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
  return div;
}

function sendChat() {
  const input = document.getElementById('chatInput');
  const msg   = input.value.trim();
  if (!msg) return;
  input.value = '';

  // show user message
  appendMessage(msg, 'user');

  // show thinking indicator
  const thinking = appendMessage(spinnerHtml('Orchestrator is routing your query…'), 'agent');

  fetch('/api/chat', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({message: msg})
  })
  .then(r => r.json())
  .then(data => {
    thinking.remove();
    // highlight active agent
    setActiveAgent(data.selected_agent || 'legal_qa');
    // render response
    const ragBadge = data.rag_used
      ? '<span class="rag-badge">RAG Enhanced</span>'
      : '<span class="no-rag-badge">No RAG Docs</span>';
    const html = `
      <div class="agent-tag">${data.agent_icon || '⚖️'} ${data.agent || 'Agent'} ${ragBadge}</div>
      ${renderMarkdown(data.response || data.error || 'No response.')}
      <div class="disclaimer mt-2" style="font-size:.75rem">${data.disclaimer || ''}</div>
    `;
    appendMessage(html, 'agent');
    // update orchestrator panel
    updateOrchPanel(data);
  })
  .catch(err => {
    thinking.remove();
    appendMessage('<span class="text-danger">Error: ' + err + '</span>', 'agent');
  });
}

// ── Enter key support ────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  document.getElementById('chatInput').addEventListener('keypress', e => {
    if (e.key === 'Enter') sendChat();
  });
  loadRagStatus();
});

function updateOrchPanel(data) {
  const panel = document.getElementById('orchPanel');
  panel.innerHTML = `
    <div class="orch-panel">
      <div class="orch-label mb-1"><i class="bi bi-diagram-3 me-1"></i>Orchestrator Decision</div>
      <div class="mb-2 small">${data.orchestrator_reasoning || data.reasoning || 'N/A'}</div>
      <div><span class="fw-semibold">Selected Agent:</span>
        <span class="badge bg-primary ms-1">${data.agent || 'N/A'}</span>
      </div>
      <div class="mt-1 text-muted" style="font-size:.72rem">⏱ ${data.timestamp || ''}</div>
    </div>
  `;
}

// ─────────────────────────────────────────────────────────
// CONTRACT REVIEW
// ─────────────────────────────────────────────────────────
function previewFile() {
  const file = document.getElementById('contractFile').files[0];
  if (file) {
    document.getElementById('fileName').textContent = file.name;
    document.getElementById('filePreview').classList.remove('d-none');
  }
}

function analyzeContract() {
  const resultBox = document.getElementById('contractResult');
  const fileInput = document.getElementById('contractFile');
  const textInput = document.getElementById('contractText').value.trim();
  resultBox.innerHTML = spinnerHtml('IBM Granite is analysing your contract…');
  document.getElementById('contractDisclaimer').classList.add('d-none');
  setActiveAgent('contract');

  const formData = new FormData();
  if (fileInput.files[0]) {
    formData.append('file', fileInput.files[0]);
  } else if (textInput) {
    formData.append('text', textInput);
  } else {
    resultBox.innerHTML = '<span class="text-danger">Please upload a file or paste contract text.</span>';
    return;
  }

  fetch('/api/analyze-contract', { method: 'POST', body: formData })
  .then(r => r.json())
  .then(data => {
    resultBox.innerHTML = renderMarkdown(data.response || data.error || 'No result.');
    document.getElementById('contractRagBadge').innerHTML =
      data.rag_used ? '<span class="rag-badge">RAG Enhanced</span>' : '';
    const disc = document.getElementById('contractDisclaimer');
    disc.textContent = data.disclaimer || '';
    disc.classList.remove('d-none');
  })
  .catch(err => { resultBox.innerHTML = '<span class="text-danger">Error: ' + err + '</span>'; });
}

// ─────────────────────────────────────────────────────────
// COMPLIANCE
// ─────────────────────────────────────────────────────────
function checkCompliance() {
  const text   = document.getElementById('complianceText').value.trim();
  const type   = document.getElementById('complianceType').value;
  const result = document.getElementById('complianceResult');
  if (!text) { result.innerHTML = '<span class="text-danger">Please enter policy text.</span>'; return; }
  result.innerHTML = spinnerHtml('IBM Granite is checking compliance…');
  document.getElementById('complianceDisclaimer').classList.add('d-none');
  setActiveAgent('compliance');

  fetch('/api/check-compliance', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({text: text, compliance_type: type})
  })
  .then(r => r.json())
  .then(data => {
    result.innerHTML = renderMarkdown(data.response || data.error || 'No result.');
    const disc = document.getElementById('complianceDisclaimer');
    disc.textContent = data.disclaimer || '';
    disc.classList.remove('d-none');
  })
  .catch(err => { result.innerHTML = '<span class="text-danger">Error: ' + err + '</span>'; });
}

// ─────────────────────────────────────────────────────────
// CASE RESEARCH
// ─────────────────────────────────────────────────────────
function fillResearch(q) {
  document.getElementById('researchQuery').value = q;
}

function doResearch() {
  const query  = document.getElementById('researchQuery').value.trim();
  const result = document.getElementById('researchResult');
  if (!query) { result.innerHTML = '<span class="text-danger">Please enter a research query.</span>'; return; }
  result.innerHTML = spinnerHtml('IBM Granite is researching legal precedents…');
  document.getElementById('researchDisclaimer').classList.add('d-none');
  setActiveAgent('case_research');

  fetch('/api/case-research', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({query: query})
  })
  .then(r => r.json())
  .then(data => {
    result.innerHTML = renderMarkdown(data.response || data.error || 'No result.');
    document.getElementById('researchRagBadge').innerHTML =
      data.rag_used ? '<span class="rag-badge">RAG Enhanced</span>' : '<span class="no-rag-badge">No RAG Docs</span>';
    const disc = document.getElementById('researchDisclaimer');
    disc.textContent = data.disclaimer || '';
    disc.classList.remove('d-none');
  })
  .catch(err => { result.innerHTML = '<span class="text-danger">Error: ' + err + '</span>'; });
}

// ─────────────────────────────────────────────────────────
// RAG DOCUMENTS
// ─────────────────────────────────────────────────────────
function showRagFileName() {
  const file = document.getElementById('ragFile').files[0];
  if (file) {
    document.getElementById('ragFilePreview').innerHTML =
      `<span class="badge bg-success"><i class="bi bi-check-circle me-1"></i>${file.name}</span>`;
  }
}

function uploadRagDocument() {
  const file   = document.getElementById('ragFile').files[0];
  const title  = document.getElementById('ragTitle').value.trim();
  const status = document.getElementById('ragStatus');
  if (!file) { status.innerHTML = '<span class="text-danger">Please select a file.</span>'; return; }
  status.innerHTML = spinnerHtml('Indexing document into RAG store…');

  const formData = new FormData();
  formData.append('file', file);
  if (title) formData.append('title', title);

  fetch('/api/upload-document', { method: 'POST', body: formData })
  .then(r => r.json())
  .then(data => {
    if (data.success) {
      loadRagStatus();
    } else {
      status.innerHTML = '<span class="text-danger">' + (data.error || 'Upload failed.') + '</span>';
    }
  })
  .catch(err => { status.innerHTML = '<span class="text-danger">Error: ' + err + '</span>'; });
}

function loadRagStatus() {
  fetch('/api/rag-status')
  .then(r => r.json())
  .then(data => {
    const docs = data.documents || [];
    let html = `
      <div class="row g-3 mb-3">
        <div class="col-4 text-center">
          <div class="fs-3 fw-bold text-primary">${data.total_documents}</div>
          <div class="text-muted small">Documents</div>
        </div>
        <div class="col-4 text-center">
          <div class="fs-3 fw-bold text-success">${data.total_chunks}</div>
          <div class="text-muted small">Chunks</div>
        </div>
        <div class="col-4 text-center">
          <div class="fs-3 fw-bold text-warning">${data.vocab_size}</div>
          <div class="text-muted small">Vocab Size</div>
        </div>
      </div>
    `;
    if (docs.length === 0) {
      html += '<p class="text-muted small">No documents indexed yet. Upload a legal document to enhance agent responses with RAG.</p>';
    } else {
      html += '<h6 class="fw-bold mb-2">Indexed Documents</h6><ul class="list-group list-group-flush">';
      docs.forEach(d => {
        html += `<li class="list-group-item d-flex justify-content-between align-items-center px-0">
          <span><i class="bi bi-file-earmark-text me-2 text-primary"></i>${d.title}</span>
          <span class="badge bg-light text-secondary border">${d.chunks} chunks</span>
        </li>`;
      });
      html += '</ul>';
    }
    document.getElementById('ragStatus').innerHTML = html;
  });
}
</script>
</body>
</html>
"""

# ══════════════════════════════════════════════════════════
#  SECTION 7 – Application Entry Point
# ══════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("  LexAssist AI – Multi-Agent Legal Aid System")
    print("  Powered by IBM watsonx.ai & IBM Granite Models")
    print("=" * 60)
    print(f"  Granite Model  : {GRANITE_MODEL_ID}")
    print(f"  watsonx.ai URL : {WATSONX_URL}")
    print(f"  Project ID     : {WATSONX_PROJECT_ID[:8]}..." if WATSONX_PROJECT_ID else "  Project ID     : NOT SET")
    print(f"  PDF Support    : {'Yes (PyPDF2)' if PDF_SUPPORT else 'No (pip install PyPDF2)'}")
    print("=" * 60)
    print("  Open http://127.0.0.1:5000 in your browser")
    print("=" * 60)
    # Run Flask development server
    app.run(debug=True, host="0.0.0.0", port=5000)
