
import os
import re
import ast
import operator
import sqlite3
import hashlib
import requests
import streamlit as st
import pandas as pd

from datetime import datetime
from dotenv import load_dotenv
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# 1. CONFIGURATION
# ============================================================

load_dotenv()

GROQ_API_KEY = (
    os.getenv("GROQ_API_KEY")
    or st.secrets.get("GROQ_API_KEY")
)

TAVILY_API_KEY = (
    os.getenv("TAVILY_API_KEY")
    or st.secrets.get("TAVILY_API_KEY")
)
MODEL = "openai/gpt-oss-20b"
DB_NAME = "step30_agentic_ai.db"

st.set_page_config(
    page_title="Complete Agentic AI System",
    page_icon="🤖",
    layout="wide"
)


# ============================================================
# 2. DATABASE AND LONG-TERM MEMORY
# ============================================================

def get_connection():
    return sqlite3.connect(DB_NAME)


def initialize_database():

    conn = get_connection()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_message TEXT,
            agent_response TEXT,
            agents_used TEXT,
            execution_time REAL,
            status TEXT,
            review TEXT,
            timestamp TEXT
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS long_term_memory (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_message TEXT,
            assistant_response TEXT,
            timestamp TEXT
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS approval_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            requested_action TEXT,
            decision TEXT,
            execution_status TEXT,
            timestamp TEXT
        )
    """)

    conn.commit()
    conn.close()


def save_conversation(
    question,
    answer,
    agents,
    elapsed,
    status,
    review
):

    conn = get_connection()

    conn.execute("""
        INSERT INTO conversations (
            user_message,
            agent_response,
            agents_used,
            execution_time,
            status,
            review,
            timestamp
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        question,
        answer,
        ", ".join(agents),
        elapsed,
        status,
        review,
        datetime.now().isoformat(timespec="seconds")
    ))

    conn.execute("""
        INSERT INTO long_term_memory (
            user_message,
            assistant_response,
            timestamp
        )
        VALUES (?, ?, ?)
    """, (
        question,
        answer,
        datetime.now().isoformat(timespec="seconds")
    ))

    conn.commit()
    conn.close()


def retrieve_memory(query, limit=3):

    conn = get_connection()

    rows = conn.execute("""
        SELECT user_message, assistant_response
        FROM long_term_memory
        ORDER BY id DESC
        LIMIT 500
    """).fetchall()

    conn.close()

    query_words = set(re.findall(r"\w+", query.lower()))

    scored = []

    for question, answer in rows:

        memory_words = set(
            re.findall(
                r"\w+",
                (question + " " + answer).lower()
            )
        )

        score = len(query_words.intersection(memory_words))

        if score > 0:
            scored.append((score, question, answer))

    scored.sort(key=lambda item: item[0], reverse=True)

    return scored[:limit]


# ============================================================
# 3. GROQ LLM
# ============================================================

def ask_llm(prompt, max_tokens=1500):

    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is missing from .env")

    from groq import Groq

    client = Groq(api_key=GROQ_API_KEY)

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        max_tokens=max_tokens
    )

    answer = response.choices[0].message.content

    if not answer:
        raise ValueError("Groq returned an empty response.")

    return answer.strip()


# ============================================================
# 4. SAFE CALCULATOR
# ============================================================

ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos
}


def safe_calculate(expression):

    if len(expression) > 100:
        raise ValueError("Expression too long.")

    tree = ast.parse(expression, mode="eval")

    def evaluate(node):

        if isinstance(node, ast.Constant):

            if (
                isinstance(node.value, bool)
                or not isinstance(node.value, (int, float))
            ):
                raise ValueError("Invalid numeric value.")

            return node.value

        if isinstance(node, ast.BinOp):

            operation = ALLOWED_OPERATORS.get(type(node.op))

            if operation is None:
                raise ValueError("Unsupported operator.")

            left = evaluate(node.left)
            right = evaluate(node.right)

            if isinstance(node.op, ast.Pow):

                if abs(right) > 10 or abs(left) > 1e10:
                    raise ValueError("Exponent too large.")

            result = operation(left, right)

            if isinstance(result, complex) or abs(result) > 1e100:
                raise ValueError("Invalid or excessive result.")

            return result

        if isinstance(node, ast.UnaryOp):

            operation = ALLOWED_OPERATORS.get(type(node.op))

            if operation is None:
                raise ValueError("Unsupported operator.")

            return operation(evaluate(node.operand))

        raise ValueError("Invalid mathematical expression.")

    return evaluate(tree.body)


def calculation_agent(query):

    percentage = re.search(
        r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)",
        query,
        re.IGNORECASE
    )

    if percentage:

        p = float(percentage.group(1))
        n = float(percentage.group(2))

        return f"{p}% of {n} = {(p / 100) * n}"

    expression = re.search(
        r"(?<![\w.])"
        r"(\d+(?:\.\d+)?\s*[\+\-\*/\^]\s*\d+(?:\.\d+)?)"
        r"(?![\w.])",
        query
    )

    if expression:

        math_expression = expression.group(1).replace("^", "**")

        return (
            f"{math_expression} = "
            f"{safe_calculate(math_expression)}"
        )

    return "No supported mathematical expression was detected."


# ============================================================
# 5. PDF EXTRACTION AND RAG
# ============================================================

def extract_pdf_chunks(uploaded_file):

    reader = PdfReader(uploaded_file)

    chunks = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""

        text = re.sub(r"\s+", " ", text).strip()

        if not text:
            continue

        chunk_size = 1200
        overlap = 200

        start = 0

        while start < len(text):

            end = start + chunk_size

            chunk = text[start:end]

            if chunk.strip():

                chunks.append({
                    "page": page_number,
                    "text": chunk
                })

            start += chunk_size - overlap

    return chunks


def pdf_research_agent(query, chunks):

    if not chunks:
        return "No PDF document has been uploaded.", []

    documents = [item["text"] for item in chunks]

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=10000
    )

    matrix = vectorizer.fit_transform(documents)

    query_vector = vectorizer.transform([query])

    scores = cosine_similarity(
        query_vector,
        matrix
    ).flatten()

    top_indices = scores.argsort()[::-1][:4]

    selected = []

    for index in top_indices:

        if scores[index] <= 0:
            continue

        selected.append({
            "page": chunks[index]["page"],
            "text": chunks[index]["text"],
            "score": float(scores[index])
        })

    if not selected:
        return "No relevant passages were retrieved from the PDF.", []

    context = "\n\n".join([
        f"PDF PAGE {item['page']}:\n{item['text']}"
        for item in selected
    ])

    prompt = f"""
You are a PDF research assistant.

USER QUESTION:
{query}

RETRIEVED PDF PASSAGES:
{context}

INSTRUCTIONS:
1. Answer using only the retrieved passages.
2. Do not invent research findings.
3. If the passages do not answer the question, say so.
4. Cite the PDF page numbers supplied above.
5. Distinguish reported findings from your interpretation.

Give a clear scientific answer.
"""

    answer = ask_llm(prompt)

    return answer, selected


# ============================================================
# 6. TAVILY LIVE WEB SEARCH
# ============================================================

def web_search_agent(query):

    if not TAVILY_API_KEY:
        raise ValueError("TAVILY_API_KEY is missing from .env")

    response = requests.post(
        "https://api.tavily.com/search",

        headers={
            "Authorization": f"Bearer {TAVILY_API_KEY}",
            "Content-Type": "application/json"
        },

        json={
            "query": query,
            "search_depth": "advanced",
            "max_results": 5,
            "include_answer": False
        },

        timeout=40
    )

    response.raise_for_status()

    results = response.json().get("results", [])

    if not results:
        raise ValueError("No live web search results found.")

    sources = []
    context = []

    for index, item in enumerate(results, start=1):

        url = item.get("url", "")

        if not url.startswith(("https://", "http://")):
            continue

        title = item.get("title", "Unknown")
        content = item.get("content", "")

        context.append(
            f"""
SOURCE [{index}]
TITLE: {title}
URL: {url}
CONTENT: {content}
"""
        )

        sources.append({
            "title": title,
            "url": url
        })

    if not sources:
        raise ValueError("No valid source URLs were returned.")

    prompt = f"""
You are a factual web research assistant.

USER QUESTION:
{query}

LIVE SEARCH RESULTS:
{"".join(context)}

RULES:
1. Use the retrieved information as evidence.
2. Prioritize authoritative and recent sources.
3. Do not invent facts or dates.
4. Mention conflicting information when relevant.
5. Cite sources as [1], [2], etc.
6. If the evidence is insufficient, say so.
7. Do not claim that a fact is current unless supported
   by the retrieved results.

Provide a direct answer.
"""

    answer = ask_llm(prompt)

    return answer, sources


# ============================================================
# 7. WIKIPEDIA RESEARCH AGENT
# ============================================================

def wikipedia_agent(query):

    headers = {
        "User-Agent": "CompleteAgenticAI/1.0"
    }

    search = requests.get(
        "https://en.wikipedia.org/w/api.php",

        params={
            "action": "query",
            "list": "search",
            "srsearch": query,
            "format": "json"
        },

        headers=headers,
        timeout=25
    )

    search.raise_for_status()

    results = search.json()["query"]["search"]

    if not results:
        raise ValueError("No Wikipedia results found.")

    title = results[0]["title"]

    detail = requests.get(
        "https://en.wikipedia.org/w/api.php",

        params={
            "action": "query",
            "prop": "extracts",
            "explaintext": 1,
            "exsentences": 7,
            "titles": title,
            "format": "json"
        },

        headers=headers,
        timeout=25
    )

    detail.raise_for_status()

    pages = detail.json()["query"]["pages"]

    page = next(iter(pages.values()))

    extract = page.get("extract", "")

    if not extract:
        raise ValueError("Wikipedia extract is empty.")

    url = (
        "https://en.wikipedia.org/wiki/"
        + requests.utils.quote(title.replace(" ", "_"))
    )

    prompt = f"""
Answer the user's background research question.

QUESTION:
{query}

WIKIPEDIA INFORMATION:
{extract}

Use only the supplied information.
Do not invent facts.
Include the source URL.
"""

    answer = ask_llm(prompt)

    return answer, [{
        "title": title,
        "url": url
    }]


# ============================================================
# 8. DYNAMIC TOOL REGISTRY
# ============================================================

class ToolRegistry:

    def __init__(self):
        self.tools = {}

    def register(self, name, function, description, risk="LOW"):

        self.tools[name] = {
            "function": function,
            "description": description,
            "risk": risk
        }

    def execute(self, name, *args):

        if name not in self.tools:
            raise ValueError(f"Unknown tool: {name}")

        return self.tools[name]["function"](*args)

    def list_tools(self):
        return self.tools


tool_registry = ToolRegistry()

tool_registry.register(
    "calculator",
    calculation_agent,
    "Performs supported mathematical calculations."
)

tool_registry.register(
    "web_search",
    web_search_agent,
    "Searches current information through Tavily."
)

tool_registry.register(
    "wikipedia",
    wikipedia_agent,
    "Searches background information using Wikipedia."
)

tool_registry.register(
    "pdf_research",
    pdf_research_agent,
    "Retrieves relevant information from uploaded PDFs."
)


# ============================================================
# 9. MANAGER AGENT AND TASK PLANNER
# ============================================================

LIVE_KEYWORDS = [
    "current",
    "currently",
    "latest",
    "today",
    "right now",
    "as of now",
    "current cm",
    "chief minister",
    "prime minister",
    "president of",
    "governor of",
    "latest news",
    "recent news",
    "today's news",
    "current affairs",
    "stock price",
    "exchange rate",
    "weather today",
    "this week",
    "this month"
]

RESEARCH_KEYWORDS = [
    "research ",
    "research about",
    "biography of",
    "history of",
    "background of",
    "find information about"
]


def build_plan(query, pdf_available):

    text = query.lower()

    tasks = []

    if any(keyword in text for keyword in LIVE_KEYWORDS):

        tasks.append("web_search")

    percentage = re.search(
        r"\d+(?:\.\d+)?\s*%\s*of\s*\d+(?:\.\d+)?",
        text
    )

    arithmetic = re.search(
        r"(?<![\w.])"
        r"\d+(?:\.\d+)?\s*[\+\-\*/\^]\s*\d+(?:\.\d+)?"
        r"(?![\w.])",
        text
    )

    if percentage or arithmetic:
        tasks.append("calculator")

    pdf_keywords = [
        "uploaded pdf",
        "my pdf",
        "this document",
        "uploaded document",
        "according to the pdf",
        "according to my paper",
        "my research paper",
        "in the document",
        "in my paper"
    ]

    if pdf_available and any(word in text for word in pdf_keywords):
        tasks.append("pdf_research")

    if not tasks and any(
        keyword in text for keyword in RESEARCH_KEYWORDS
    ):
        tasks.append("wikipedia")

    if not tasks:
        tasks.append("general")

    return tasks


# ============================================================
# 10. HUMAN APPROVAL AND SAFETY
# ============================================================

HIGH_RISK_PATTERNS = [
    r"\bdelete\b",
    r"\bremove all files\b",
    r"\btransfer money\b",
    r"\bmake payment\b",
    r"\bsend email\b",
    r"\bpublish\b",
    r"\bexecute transaction\b",
    r"\bchange password\b"
]


def requires_approval(query):

    text = query.lower()

    return any(
        re.search(pattern, text)
        for pattern in HIGH_RISK_PATTERNS
    )


def save_approval(action, decision, execution_status):

    conn = get_connection()

    conn.execute("""
        INSERT INTO approval_logs (
            requested_action,
            decision,
            execution_status,
            timestamp
        )
        VALUES (?, ?, ?, ?)
    """, (
        action,
        decision,
        execution_status,
        datetime.now().isoformat(timespec="seconds")
    ))

    conn.commit()
    conn.close()


# ============================================================
# 11. REVIEWER AGENT
# ============================================================

def reviewer_agent(question, answer):

    prompt = f"""
You are an answer quality reviewer.

USER QUESTION:
{question}

AGENT ANSWER:
{answer}

Evaluate:
1. Does the answer address the question?
2. Is it supported by the supplied tool results?
3. Are there unsupported claims?
4. Is any important uncertainty missing?

Return:
- Review status: GOOD or NEEDS_REVIEW
- Score: 0 to 10
- Main issue, if any

Do not claim that you independently verified facts
that were not checked against source material.
"""

    return ask_llm(prompt, max_tokens=350)


# ============================================================
# 12. GENERAL AGENT
# ============================================================

def general_agent(query, history, memories):

    previous = "\n".join([
        f"{item['role']}: {item['content']}"
        for item in history[-6:]
    ])

    memory_context = "\n".join([
        f"Previous question: {item[1]}\n"
        f"Previous answer: {item[2]}"
        for item in memories
    ])

    prompt = f"""
You are the General Agent in a multi-agent AI system.

RECENT CONVERSATION:
{previous}

RETRIEVED LONG-TERM MEMORY:
{memory_context}

CURRENT QUESTION:
{query}

Answer accurately and clearly.

Do not invent current facts.
If current information is required, say that live
search is needed.
"""

    return ask_llm(prompt)


# ============================================================
# 13. FINAL AGENT ORCHESTRATOR
# ============================================================

def run_complete_agent(query, pdf_chunks):

    start = datetime.now()

    agents_used = []
    sources = []
    results = []

    try:

        memories = retrieve_memory(query)

        plan = build_plan(
            query,
            bool(pdf_chunks)
        )

        for task in plan:

            agents_used.append(task)

            if task == "calculator":

                result = tool_registry.execute(
                    "calculator",
                    query
                )

                results.append(
                    f"CALCULATION RESULT:\n{result}"
                )

            elif task == "web_search":

                result, task_sources = tool_registry.execute(
                    "web_search",
                    query
                )

                results.append(
                    f"LIVE WEB SEARCH RESULT:\n{result}"
                )

                sources.extend(task_sources)

            elif task == "wikipedia":

                result, task_sources = tool_registry.execute(
                    "wikipedia",
                    query
                )

                results.append(
                    f"WIKIPEDIA RESEARCH RESULT:\n{result}"
                )

                sources.extend(task_sources)

            elif task == "pdf_research":

                result, retrieved = tool_registry.execute(
                    "pdf_research",
                    query,
                    pdf_chunks
                )

                results.append(
                    f"PDF RESEARCH RESULT:\n{result}"
                )

            elif task == "general":

                result = general_agent(
                    query,
                    st.session_state.messages,
                    memories
                )

                results.append(
                    f"GENERAL AGENT RESULT:\n{result}"
                )

        if len(results) == 1:

            answer = results[0]

        else:

            synthesis_prompt = f"""
You are the Manager Agent.

USER QUESTION:
{query}

SPECIALIST AGENT RESULTS:
{"".join(results)}

Combine the specialist results into one clear answer.

Rules:
1. Preserve mathematical results.
2. Do not add unsupported factual claims.
3. Mention disagreements or missing evidence.
4. Distinguish retrieved facts from explanations.
"""

            answer = ask_llm(synthesis_prompt)

        if sources:

            answer += "\n\n### Sources\n"

            for index, source in enumerate(sources, start=1):

                answer += (
                    f"\n[{index}] {source['title']}\n"
                    f"{source['url']}\n"
                )

        review = reviewer_agent(query, answer)

        status = "SUCCESS"

    except Exception as error:

        answer = f"Agent execution failed: {str(error)}"

        review = "Review unavailable because execution failed."

        status = "FAILED"

        if not agents_used:
            agents_used = ["orchestrator"]

    elapsed = (
        datetime.now() - start
    ).total_seconds()

    save_conversation(
        query,
        answer,
        agents_used,
        elapsed,
        status,
        review
    )

    return answer, agents_used, elapsed, status, review


# ============================================================
# 14. INITIALIZE APPLICATION
# ============================================================

initialize_database()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pdf_chunks" not in st.session_state:
    st.session_state.pdf_chunks = []

if "pdf_hash" not in st.session_state:
    st.session_state.pdf_hash = None

if "pending_action" not in st.session_state:
    st.session_state.pending_action = None


# ============================================================
# 15. APPLICATION HEADER
# ============================================================

st.title("🤖 Complete Agentic AI System")

st.caption(
    "Multi-Agent Orchestration | RAG | Web Search | "
    "Memory | Tool Registry | Human Approval"
)


# ============================================================
# 16. SIDEBAR
# ============================================================

st.sidebar.title("System Control Panel")

page = st.sidebar.radio(
    "Select Module",
    [
        "AI Chat",
        "PDF Knowledge Base",
        "Tool Registry",
        "Approval Logs",
        "Conversation History",
        "Performance Dashboard"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("Registered Agents")

st.sidebar.write("🌐 Live Web Search")
st.sidebar.write("📚 Wikipedia Research")
st.sidebar.write("📄 PDF Research / RAG")
st.sidebar.write("🧮 Calculation")
st.sidebar.write("🧠 Long-Term Memory")
st.sidebar.write("🛡️ Human Approval")
st.sidebar.write("🔍 Reviewer")


# ============================================================
# 17. AI CHAT
# ============================================================

if page == "AI Chat":

    st.subheader("Multi-Agent Chat Interface")

    if st.button("Clear Current Chat"):

        st.session_state.messages = []

        st.rerun()

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message.get("agents"):
                st.caption(
                    "Agents: " + ", ".join(message["agents"])
                )

    user_query = st.chat_input(
        "Enter your request..."
    )

    if user_query:

        st.session_state.messages.append({
            "role": "user",
            "content": user_query
        })

        with st.chat_message("user"):
            st.markdown(user_query)

        if requires_approval(user_query):

            st.session_state.pending_action = user_query

            with st.chat_message("assistant"):

                st.warning(
                    "Human approval is required for this request."
                )

                st.info(
                    "This application does not implement real "
                    "email sending, payments, deletion or other "
                    "external write actions. Approval below only "
                    "records a demo decision."
                )

        else:

            with st.chat_message("assistant"):

                with st.spinner(
                    "Manager Agent is planning and executing tasks..."
                ):

                    answer, agents, elapsed, status, review = (
                        run_complete_agent(
                            user_query,
                            st.session_state.pdf_chunks
                        )
                    )

                st.markdown(answer)

                st.caption(
                    f"Agents: {', '.join(agents)} | "
                    f"Time: {elapsed:.2f}s | "
                    f"Status: {status}"
                )

                with st.expander("Reviewer Agent Report"):
                    st.write(review)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "agents": agents
            })

    if st.session_state.pending_action:

        st.divider()

        st.subheader("Human Approval Required")

        st.write(
            "Requested action:",
            st.session_state.pending_action
        )

        col1, col2 = st.columns(2)

        with col1:

            if st.button(
                "Approve Demo Request",
                type="primary"
            ):

                save_approval(
                    st.session_state.pending_action,
                    "APPROVED",
                    "NOT_EXECUTED_DEMO_ONLY"
                )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": (
                        "Request approved for demonstration. "
                        "No external action was executed."
                    )
                })

                st.session_state.pending_action = None

                st.success(
                    "Approval recorded. No external action executed."
                )

                st.rerun()

        with col2:

            if st.button("Reject Request"):

                save_approval(
                    st.session_state.pending_action,
                    "REJECTED",
                    "BLOCKED"
                )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": "Request rejected and blocked."
                })

                st.session_state.pending_action = None

                st.warning("Request rejected.")

                st.rerun()


# ============================================================
# 18. PDF KNOWLEDGE BASE
# ============================================================

elif page == "PDF Knowledge Base":

    st.subheader("📄 PDF Research and RAG")

    uploaded_file = st.file_uploader(
        "Upload a research PDF",
        type=["pdf"]
    )

    if uploaded_file:

        file_hash = hashlib.sha256(
            uploaded_file.getvalue()
        ).hexdigest()

        if file_hash != st.session_state.pdf_hash:

            with st.spinner("Extracting and chunking PDF..."):

                st.session_state.pdf_chunks = extract_pdf_chunks(
                    uploaded_file
                )

                st.session_state.pdf_hash = file_hash

            st.success("PDF processed successfully.")

        st.write(
            "Retrieved document chunks:",
            len(st.session_state.pdf_chunks)
        )

        st.write(
            "Pages represented:",
            len(set(
                item["page"]
                for item in st.session_state.pdf_chunks
            ))
        )

    else:

        st.info("Upload a PDF to activate document research.")

    if st.session_state.pdf_chunks:

        st.write("### Document Preview")

        for item in st.session_state.pdf_chunks[:3]:

            with st.expander(
                f"Page {item['page']} — Chunk preview"
            ):

                st.write(item["text"])


# ============================================================
# 19. TOOL REGISTRY
# ============================================================

elif page == "Tool Registry":

    st.subheader("🧰 Dynamic Tool Registry")

    registry_data = []

    for name, details in tool_registry.list_tools().items():

        registry_data.append({
            "Tool Name": name,
            "Description": details["description"],
            "Risk Level": details["risk"],
            "Status": "REGISTERED"
        })

    st.dataframe(
        pd.DataFrame(registry_data),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "The registry selects and executes predefined tools. "
        "It does not create new executable tools dynamically."
    )


# ============================================================
# 20. APPROVAL LOGS
# ============================================================

elif page == "Approval Logs":

    st.subheader("🛡️ Human Approval History")

    conn = get_connection()

    rows = conn.execute("""
        SELECT
            id,
            requested_action,
            decision,
            execution_status,
            timestamp
        FROM approval_logs
        ORDER BY id DESC
    """).fetchall()

    conn.close()

    if rows:

        df = pd.DataFrame(
            rows,
            columns=[
                "ID",
                "Requested Action",
                "Decision",
                "Execution Status",
                "Timestamp"
            ]
        )

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("No approval records available.")


# ============================================================
# 21. CONVERSATION HISTORY
# ============================================================

elif page == "Conversation History":

    st.subheader("📜 Conversation History")

    conn = get_connection()

    rows = conn.execute("""
        SELECT
            id,
            user_message,
            agent_response,
            agents_used,
            execution_time,
            status,
            review,
            timestamp
        FROM conversations
        ORDER BY id DESC
        LIMIT 100
    """).fetchall()

    conn.close()

    if not rows:

        st.info("No conversations recorded.")

    else:

        for row in rows:

            with st.expander(
                f"Record {row[0]} | {row[3]} | {row[5]}"
            ):

                st.write("**Question:**", row[1])

                st.write("**Answer:**")
                st.markdown(row[2])

                st.write("**Agents:**", row[3])

                st.write(
                    "**Execution Time:**",
                    f"{row[4]:.2f} seconds"
                )

                st.write("**Status:**", row[5])

                st.write("**Reviewer Report:**", row[6])

                st.caption(row[7])


# ============================================================
# 22. PERFORMANCE DASHBOARD
# ============================================================

elif page == "Performance Dashboard":

    st.subheader("📊 System Performance Dashboard")

    conn = get_connection()

    stats = conn.execute("""
        SELECT
            COUNT(*),
            AVG(execution_time),
            SUM(CASE WHEN status = 'SUCCESS' THEN 1 ELSE 0 END),
            SUM(CASE WHEN status = 'FAILED' THEN 1 ELSE 0 END)
        FROM conversations
    """).fetchone()

    usage = conn.execute("""
        SELECT agents_used, COUNT(*)
        FROM conversations
        GROUP BY agents_used
    """).fetchall()

    conn.close()

    total = stats[0] or 0
    average_time = stats[1] or 0
    success = stats[2] or 0
    failed = stats[3] or 0

    if total == 0:

        st.info("No execution records available.")

    else:

        success_rate = (success / total) * 100

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Tasks", total)

        c2.metric(
            "Average Execution Time",
            f"{average_time:.2f}s"
        )

        c3.metric(
            "Success Rate",
            f"{success_rate:.1f}%"
        )

        c4.metric("Failed Tasks", failed)

        st.divider()

        st.write("### Agent Execution Groups")

        usage_df = pd.DataFrame(
            usage,
            columns=["Agent Group", "Task Count"]
        ).set_index("Agent Group")

        st.bar_chart(usage_df)

        st.write("### Execution Status")

        status_df = pd.DataFrame({
            "Count": {
                "Successful": success,
                "Failed": failed
            }
        })

        st.bar_chart(status_df)


# ============================================================
# 23. FOOTER
# ============================================================

st.sidebar.divider()

st.sidebar.caption(
    "Complete Agentic AI System | Step 30"
)
