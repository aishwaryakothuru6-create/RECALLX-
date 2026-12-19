
import os
import re
import uuid
import hashlib
import sqlite3
import logging
from datetime import datetime, timezone
from contextlib import contextmanager
from typing import Optional, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from groq import Groq
from hindsight_client import Hindsight

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

load_dotenv()

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("recallx")

APP_NAME = "RECALLX"
DB_PATH = os.getenv("RECALLX_DB_PATH", "recallx.db")
DEFAULT_CUSTOMER_ID = "customer-001"
DEFAULT_BANK_ID = "recallx-support-v2"
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
HINDSIGHT_API_URL = os.getenv("HINDSIGHT_API_URL")
HINDSIGHT_API_KEY = os.getenv("HINDSIGHT_API_KEY")

if not GROQ_API_KEY:
    raise RuntimeError("GROQ_API_KEY is missing from your .env file")

if not HINDSIGHT_API_URL or not HINDSIGHT_API_KEY:
    raise RuntimeError(
        "HINDSIGHT_API_URL or HINDSIGHT_API_KEY is missing from your .env file"
    )

groq_client = Groq(api_key=GROQ_API_KEY)

memory = Hindsight(
    base_url=HINDSIGHT_API_URL,
    api_key=HINDSIGHT_API_KEY
)

app = FastAPI(
    title="RECALLX Support Platform",
    description="AI customer support with persistent memory and issue tracking.",
    version="3.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("RECALLX_ALLOWED_ORIGINS", "*").split(","),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# --------------------------------------------------
# GENERAL HELPERS
# --------------------------------------------------

def now():
    return datetime.now(timezone.utc).isoformat()


def new_id():
    return str(uuid.uuid4())


def clean_customer_id(customer_id):
    customer_id = (customer_id or "").strip()

    if not re.fullmatch(r"[A-Za-z0-9_-]{3,80}", customer_id):
        raise HTTPException(
            status_code=400,
            detail="Customer ID must contain 3-80 letters, numbers, _ or -."
        )

    return customer_id


def bank_for(customer_id):
    if customer_id == DEFAULT_CUSTOMER_ID:
        return DEFAULT_BANK_ID

    digest = hashlib.sha256(
        customer_id.encode("utf-8")
    ).hexdigest()[:24]

    return f"recallx-customer-{digest}"


@contextmanager
def db():
    conn = sqlite3.connect(DB_PATH, timeout=20)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")

    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def ensure_customer(customer_id, display_name=None):
    customer_id = clean_customer_id(customer_id)

    with db() as conn:
        conn.execute(
            """
            INSERT INTO customers(customer_id, display_name, created_at)
            VALUES (?, ?, ?)
            ON CONFLICT(customer_id)
            DO UPDATE SET display_name =
                COALESCE(excluded.display_name, customers.display_name)
            """,
            (customer_id, display_name, now())
        )

    return customer_id


# --------------------------------------------------
# DATABASE INITIALIZATION
# --------------------------------------------------

def init_db():
    with db() as conn:

        conn.executescript("""
        CREATE TABLE IF NOT EXISTS customers (
            customer_id TEXT PRIMARY KEY,
            display_name TEXT,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS cases (
            case_id TEXT PRIMARY KEY,
            customer_id TEXT NOT NULL,
            title TEXT NOT NULL,
            category TEXT NOT NULL DEFAULT 'general',
            description TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'open',
            priority TEXT NOT NULL DEFAULT 'normal',
            resolution_summary TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY(customer_id)
                REFERENCES customers(customer_id)
        );

        CREATE TABLE IF NOT EXISTS messages (
            message_id TEXT PRIMARY KEY,
            case_id TEXT NOT NULL,
            customer_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY(case_id)
                REFERENCES cases(case_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS actions (
            action_id TEXT PRIMARY KEY,
            case_id TEXT NOT NULL,
            customer_id TEXT NOT NULL,
            description TEXT NOT NULL,
            outcome TEXT NOT NULL DEFAULT 'suggested',
            source TEXT NOT NULL DEFAULT 'ai_suggestion',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY(case_id)
                REFERENCES cases(case_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS feedback (
            feedback_id TEXT PRIMARY KEY,
            case_id TEXT NOT NULL,
            customer_id TEXT NOT NULL,
            rating TEXT NOT NULL,
            comment TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY(case_id)
                REFERENCES cases(case_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS service_directory (
            service_id TEXT PRIMARY KEY,
            category TEXT NOT NULL,
            brand TEXT,
            name TEXT NOT NULL,
            phone TEXT,
            address TEXT,
            city TEXT,
            website TEXT,
            source_url TEXT NOT NULL,
            verified_at TEXT,
            notes TEXT
        );

        CREATE TABLE IF NOT EXISTS knowledge_resources (
            resource_id TEXT PRIMARY KEY,
            category TEXT NOT NULL,
            brand TEXT,
            title TEXT NOT NULL,
            summary TEXT,
            url TEXT NOT NULL,
            source_name TEXT NOT NULL,
            verified_at TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_cases_customer
        ON cases(customer_id, updated_at);

        CREATE INDEX IF NOT EXISTS idx_messages_case
        ON messages(case_id, created_at);

        CREATE INDEX IF NOT EXISTS idx_actions_case
        ON actions(case_id, created_at);
        """)

    ensure_customer(DEFAULT_CUSTOMER_ID, "Demo Customer")


@app.on_event("startup")
def startup():
    init_db()


@app.on_event("shutdown")
async def shutdown():
    try:
        await memory.aclose()
        log.info("Hindsight client closed.")
    except Exception as exc:
        log.warning("Hindsight shutdown warning: %s", exc)


# --------------------------------------------------
# REQUEST MODELS
# --------------------------------------------------

class CustomerRequest(BaseModel):
    customer_id: str = DEFAULT_CUSTOMER_ID
    display_name: Optional[str] = None


class CaseCreate(BaseModel):
    customer_id: str = DEFAULT_CUSTOMER_ID
    title: str = Field(min_length=3, max_length=160)
    category: str = "general"
    description: str = Field(min_length=3, max_length=4000)
    priority: Literal["low", "normal", "high", "urgent"] = "normal"


class CaseUpdate(BaseModel):
    title: Optional[str] = None
    category: Optional[str] = None
    status: Optional[Literal[
        "open", "in_progress", "waiting_for_customer",
        "escalated", "resolved", "closed"
    ]] = None
    priority: Optional[Literal[
        "low", "normal", "high", "urgent"
    ]] = None
    resolution_summary: Optional[str] = None


class ChatRequest(BaseModel):
    customer_id: str = DEFAULT_CUSTOMER_ID
    message: str = Field(min_length=1, max_length=5000)
    case_id: Optional[str] = None
    create_new_case: bool = False


class ActionCreate(BaseModel):
    customer_id: str = DEFAULT_CUSTOMER_ID
    case_id: str
    description: str = Field(min_length=2, max_length=1000)
    outcome: Literal[
        "suggested", "attempted", "worked", "failed", "not_tried"
    ] = "suggested"


class ActionUpdate(BaseModel):
    customer_id: str = DEFAULT_CUSTOMER_ID
    outcome: Literal[
        "attempted", "worked", "failed", "not_tried"
    ]
    note: Optional[str] = None


class FeedbackCreate(BaseModel):
    customer_id: str = DEFAULT_CUSTOMER_ID
    case_id: str
    rating: Literal["helpful", "not_helpful"]
    comment: Optional[str] = None


class ServiceEntry(BaseModel):
    category: str
    name: str
    source_url: str
    brand: Optional[str] = None
    phone: Optional[str] = None
    address: Optional[str] = None
    city: Optional[str] = None
    website: Optional[str] = None
    verified_at: Optional[str] = None
    notes: Optional[str] = None


class KnowledgeEntry(BaseModel):
    category: str
    title: str
    url: str
    source_name: str
    summary: Optional[str] = None
    brand: Optional[str] = None
    verified_at: Optional[str] = None


# --------------------------------------------------
# CASE AND MESSAGE HELPERS
# --------------------------------------------------

def get_case(case_id, customer_id):
    with db() as conn:
        row = conn.execute(
            """
            SELECT * FROM cases
            WHERE case_id=? AND customer_id=?
            """,
            (case_id, customer_id)
        ).fetchone()

    if not row:
        raise HTTPException(
            status_code=404,
            detail="Problem not found for this customer."
        )

    return dict(row)


def create_case(customer_id, title, category, description, priority="normal"):
    case_id = "RX-" + uuid.uuid4().hex[:10].upper()
    stamp = now()

    with db() as conn:
        conn.execute(
            """
            INSERT INTO cases(
                case_id, customer_id, title, category,
                description, status, priority,
                created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, 'open', ?, ?, ?)
            """,
            (
                case_id, customer_id, title, category,
                description, priority, stamp, stamp
            )
        )

    return case_id


def add_message(case_id, customer_id, role, content):
    with db() as conn:
        conn.execute(
            """
            INSERT INTO messages
            (message_id, case_id, customer_id, role, content, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (new_id(), case_id, customer_id, role, content, now())
        )

        conn.execute(
            "UPDATE cases SET updated_at=? WHERE case_id=?",
            (now(), case_id)
        )


def add_action(case_id, customer_id, description, outcome, source):
    action_id = new_id()
    stamp = now()

    with db() as conn:
        conn.execute(
            """
            INSERT INTO actions
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                action_id, case_id, customer_id,
                description, outcome, source, stamp, stamp
            )
        )

    return action_id


def get_active_case(customer_id):
    with db() as conn:
        row = conn.execute(
            """
            SELECT * FROM cases
            WHERE customer_id=?
            AND status IN (
                'open', 'in_progress',
                'waiting_for_customer', 'escalated'
            )
            ORDER BY updated_at DESC LIMIT 1
            """,
            (customer_id,)
        ).fetchone()

    return dict(row) if row else None


def case_context(case_id, customer_id):
    with db() as conn:
        case = conn.execute(
            """
            SELECT * FROM cases
            WHERE case_id=? AND customer_id=?
            """,
            (case_id, customer_id)
        ).fetchone()

        messages = conn.execute(
            """
            SELECT role, content, created_at
            FROM messages
            WHERE case_id=?
            ORDER BY created_at DESC LIMIT 20
            """,
            (case_id,)
        ).fetchall()

        actions = conn.execute(
            """
            SELECT action_id, description, outcome, source, created_at
            FROM actions
            WHERE case_id=?
            ORDER BY created_at DESC
            """,
            (case_id,)
        ).fetchall()

    if not case:
        raise HTTPException(status_code=404, detail="Problem not found.")

    return {
        "case": dict(case),
        "messages": [dict(x) for x in reversed(messages)],
        "actions": [dict(x) for x in actions]
    }


# --------------------------------------------------
# CATEGORY DETECTION
# --------------------------------------------------

def detect_category(message):
    text = message.lower()

    categories = {
        "laptop": [
            "laptop", "computer", "pc", "overheating",
            "battery", "keyboard", "screen"
        ],
        "internet": [
            "wifi", "wi-fi", "internet", "router", "network"
        ],
        "phone": [
            "phone", "mobile", "android", "iphone", "charging"
        ],
        "appliance": [
            "fridge", "refrigerator", "washing machine",
            "air conditioner", "microwave"
        ],
        "banking": [
            "bank", "upi", "payment", "transaction", "atm"
        ]
    }

    for category, words in categories.items():
        if any(word in text for word in words):
            return category

    return "general"


def auto_title(message):
    title = re.sub(r"\s+", " ", message).strip()
    return title[:75] + ("..." if len(title) > 75 else "")


# --------------------------------------------------
# HINDSIGHT MEMORY - ASYNC
# --------------------------------------------------

async def retain_memory(customer_id, content, context, metadata):
    try:
        await memory.aretain(
            bank_id=bank_for(customer_id),
            content=content,
            context=context,
            metadata={
                "customer_id": customer_id,
                **metadata
            },
            retain_async=False
        )

        log.info("Hindsight memory saved for %s", customer_id)
        return True

    except Exception as exc:
        log.exception("Hindsight retain failed: %s", exc)
        return False


async def recall_memory(customer_id, query):
    try:
        result = await memory.arecall(
            bank_id=bank_for(customer_id),
            query=query,
            max_tokens=1200,
            budget="low"
        )

        items = getattr(result, "results", []) or []

        memories = [
            item.text
            for item in items
            if getattr(item, "text", None)
        ]

        log.info(
            "Hindsight recalled %s memories for %s",
            len(memories),
            customer_id
        )

        return memories

    except Exception as exc:
        log.exception("Hindsight recall failed: %s", exc)
        return []


# --------------------------------------------------
# GROQ AI
# --------------------------------------------------

def call_ai(system_prompt, user_message, max_tokens=1200):
    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ],
        temperature=0.25,
        max_tokens=max_tokens
    )

    answer = response.choices[0].message.content

    log.info(
        "GROQ FINISH REASON: %s",
        response.choices[0].finish_reason
    )

    log.info(
        "GROQ RESPONSE LENGTH: %s",
        len(answer or "")
    )

    return (
        answer or "I couldn't prepare a response. Please try again."
    ).strip()


# --------------------------------------------------
# BASIC ROUTES
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "status": "success",
        "app": APP_NAME,
        "version": "3.1.0"
    }


@app.get("/health")
def health():
    try:
        with db() as conn:
            conn.execute("SELECT 1")

        database_status = "ok"

    except Exception:
        database_status = "error"

    return {
        "status": "healthy" if database_status == "ok" else "degraded",
        "checks": {
            "database": database_status,
            "groq_configured": bool(GROQ_API_KEY),
            "hindsight_configured": bool(
                HINDSIGHT_API_URL and HINDSIGHT_API_KEY
            )
        }
    }


@app.post("/customers")
def register_customer(request: CustomerRequest):
    customer_id = ensure_customer(
        request.customer_id,
        request.display_name
    )

    return {
        "customer_id": customer_id,
        "display_name": request.display_name,
        "mode": "demo_id_not_authentication"
    }


# --------------------------------------------------
# CASE MANAGEMENT
# --------------------------------------------------

@app.post("/cases")
async def new_case(request: CaseCreate):
    customer_id = ensure_customer(request.customer_id)

    case_id = create_case(
        customer_id,
        request.title,
        request.category,
        request.description,
        request.priority
    )

    add_message(
        case_id,
        customer_id,
        "customer",
        request.description
    )

    await retain_memory(
        customer_id,
        f"Customer opened case {case_id}: {request.title}. "
        f"Details: {request.description}.",
        "Support case created",
        {"record_type": "case_created", "case_id": case_id}
    )

    return {
        "case_id": case_id,
        "status": "open",
        "message": "Problem created."
    }


@app.get("/cases")
def list_cases(
    customer_id: str = Query(DEFAULT_CUSTOMER_ID),
    status: Optional[str] = None
):
    customer_id = clean_customer_id(customer_id)

    with db() as conn:
        if status:
            rows = conn.execute(
                """
                SELECT * FROM cases
                WHERE customer_id=? AND status=?
                ORDER BY updated_at DESC
                """,
                (customer_id, status)
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM cases
                WHERE customer_id=?
                ORDER BY updated_at DESC
                """,
                (customer_id,)
            ).fetchall()

    return {
        "items": [dict(row) for row in rows],
        "total": len(rows)
    }


@app.get("/cases/{case_id}")
def case_detail(
    case_id: str,
    customer_id: str = Query(DEFAULT_CUSTOMER_ID)
):
    customer_id = clean_customer_id(customer_id)
    data = case_context(case_id, customer_id)

    with db() as conn:
        timeline = conn.execute(
            """
            SELECT 'message' AS item_type,
                   message_id AS item_id,
                   role AS label,
                   content AS description,
                   created_at
            FROM messages WHERE case_id=?

            UNION ALL

            SELECT 'action',
                   action_id,
                   outcome,
                   description,
                   created_at
            FROM actions WHERE case_id=?

            ORDER BY created_at
            """,
            (case_id, case_id)
        ).fetchall()

    data["timeline"] = [dict(x) for x in timeline]

    return data


@app.patch("/cases/{case_id}")
async def update_case(
    case_id: str,
    request: CaseUpdate,
    customer_id: str = Query(DEFAULT_CUSTOMER_ID)
):
    customer_id = clean_customer_id(customer_id)
    get_case(case_id, customer_id)

    changes = request.model_dump(exclude_unset=True)

    if not changes:
        return {"message": "No changes supplied."}

    allowed = {
        "title", "category", "status",
        "priority", "resolution_summary"
    }

    changes = {
        key: value
        for key, value in changes.items()
        if key in allowed
    }

    changes["updated_at"] = now()

    columns = ", ".join(f"{key}=?" for key in changes)

    with db() as conn:
        conn.execute(
            f"""
            UPDATE cases SET {columns}
            WHERE case_id=? AND customer_id=?
            """,
            (*changes.values(), case_id, customer_id)
        )

    if changes.get("status") == "resolved":
        await retain_memory(
            customer_id,
            f"Case {case_id} was marked resolved. "
            f"Resolution: {changes.get('resolution_summary', 'Not supplied')}",
            "Confirmed case resolution",
            {"record_type": "case_resolved", "case_id": case_id}
        )

    return {
        "message": "Problem updated.",
        "case": get_case(case_id, customer_id)
    }


# --------------------------------------------------
# SUPPORT CHAT
# --------------------------------------------------

@app.post("/chat")
async def chat(request: ChatRequest):
    customer_id = ensure_customer(request.customer_id)
    message = request.message.strip()

    if not message:
        raise HTTPException(
            status_code=400,
            detail="Please enter a message."
        )

    case = None

    if request.case_id:
        case = get_case(request.case_id, customer_id)

        if case["status"] in ("resolved", "closed"):
            raise HTTPException(
                status_code=409,
                detail="This problem is closed. Reopen it or create a new problem."
            )

    elif not request.create_new_case:
        case = get_active_case(customer_id)

    if not case:
        category = detect_category(message)

        case_id = create_case(
            customer_id,
            auto_title(message),
            category,
            message
        )

        case = get_case(case_id, customer_id)

    case_id = case["case_id"]

    add_message(case_id, customer_id, "customer", message)

    context = case_context(case_id, customer_id)

    recalled = await recall_memory(
        customer_id,
        "Relevant confirmed customer support history for: " + message
    )

    action_lines = [
        f"- {a['description']} | outcome: {a['outcome']}"
        for a in context["actions"]
    ]

    previous_lines = [
        f"- {m['role']}: {m['content'][:500]}"
        for m in context["messages"][-8:]
    ]

    system_prompt = f"""
You are RECALLX, an AI customer-support resolution agent.

Your goal is to solve customer problems quickly.
You are NOT a general-purpose chatbot.

CURRENT CASE:
ID: {case_id}
Title: {case['title']}
Category: {case['category']}
Priority: {case['priority']}

RECENT CONVERSATION:
{chr(10).join(previous_lines)}

TRACKED ACTIONS:
{chr(10).join(action_lines) or "No tracked actions."}

CUSTOMER MEMORY:
{chr(10).join(recalled[:8]) or "No relevant memory found."}

RULES:
- Give useful steps immediately.
- Use simple and clear language.
- Give 1-3 steps, not a huge checklist.
- Ask at most ONE necessary question.
- Do not ask for information already provided.
- Never say a suggestion was completed unless confirmed.
- Never repeat a failed action for this case.
- Suggested and not_tried actions are not failed actions.
- Never invent phone numbers, addresses, prices or service centres.
- For safety risks, recommend stopping use and contacting official support.
- Do not claim you booked appointments or contacted companies.
- Keep replies under 110 words unless more detail is requested.
- Avoid long introductions and unnecessary apologies.
"""

    try:
        answer = call_ai(
            system_prompt,
            message,
            max_tokens=1200
        )

    except Exception as exc:
        log.exception("Groq request failed")
        raise HTTPException(
            status_code=502,
            detail="AI service is temporarily unavailable. Please try again."
        )

    add_message(case_id, customer_id, "assistant", answer)

    await retain_memory(
        customer_id,
        f"CUSTOMER STATEMENT in case {case_id}: {message}. "
        "This is customer-reported information.",
        "Customer support conversation",
        {"record_type": "customer_message", "case_id": case_id}
    )

    await retain_memory(
        customer_id,
        f"AI GUIDANCE in case {case_id}: {answer}. "
        "This is advice only. It is not proof the customer tried it.",
        "AI support suggestion",
        {
            "record_type": "ai_suggestion",
            "case_id": case_id,
            "outcome": "unknown"
        }
    )

    with db() as conn:
        conn.execute(
            """
            UPDATE cases
            SET status='in_progress', updated_at=?
            WHERE case_id=? AND status='open'
            """,
            (now(), case_id)
        )

    return {
        "customer_id": customer_id,
        "case_id": case_id,
        "case_title": case["title"],
        "reply": answer,
        "previous_memories_used": len(recalled),
        "memory_status": "available" if recalled else "no_results_or_unavailable",
        "case_status": "in_progress"
    }


# --------------------------------------------------
# ACTION TRACKING
# --------------------------------------------------

@app.post("/cases/{case_id}/actions")
async def create_action(case_id: str, request: ActionCreate):
    customer_id = clean_customer_id(request.customer_id)
    get_case(case_id, customer_id)

    action_id = add_action(
        case_id,
        customer_id,
        request.description,
        request.outcome,
        "customer_or_ai"
    )

    if request.outcome in ("worked", "failed", "attempted"):
        await retain_memory(
            customer_id,
            f"Action for case {case_id}: {request.description}. "
            f"Customer-reported outcome: {request.outcome}.",
            "Customer-confirmed troubleshooting outcome",
            {
                "record_type": "action_outcome",
                "case_id": case_id,
                "outcome": request.outcome
            }
        )

    return {
        "action_id": action_id,
        "message": "Action saved."
    }


@app.patch("/actions/{action_id}")
async def update_action(action_id: str, request: ActionUpdate):
    customer_id = clean_customer_id(request.customer_id)

    with db() as conn:
        action = conn.execute(
            """
            SELECT * FROM actions
            WHERE action_id=? AND customer_id=?
            """,
            (action_id, customer_id)
        ).fetchone()

        if not action:
            raise HTTPException(status_code=404, detail="Action not found.")

        conn.execute(
            """
            UPDATE actions
            SET outcome=?, updated_at=?
            WHERE action_id=? AND customer_id=?
            """,
            (request.outcome, now(), action_id, customer_id)
        )

    if request.outcome in ("worked", "failed", "attempted"):
        await retain_memory(
            customer_id,
            f"Action '{action['description']}' in case "
            f"{action['case_id']} has customer-reported outcome "
            f"'{request.outcome}'. Note: {request.note or 'None'}.",
            "Confirmed troubleshooting outcome",
            {
                "record_type": "action_outcome",
                "case_id": action["case_id"],
                "outcome": request.outcome
            }
        )

    return {"message": "Action outcome updated."}


# --------------------------------------------------
# FEEDBACK
# --------------------------------------------------

@app.post("/feedback")
def submit_feedback(request: FeedbackCreate):
    customer_id = clean_customer_id(request.customer_id)
    get_case(request.case_id, customer_id)

    with db() as conn:
        conn.execute(
            """
            INSERT INTO feedback
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                new_id(),
                request.case_id,
                customer_id,
                request.rating,
                request.comment,
                now()
            )
        )

    return {"message": "Feedback saved."}


# --------------------------------------------------
# HINDSIGHT MEMORY VIEW
# --------------------------------------------------

@app.get("/memory")
async def get_memory(
    customer_id: str = Query(DEFAULT_CUSTOMER_ID),
    query: str = Query("customer support history")
):
    customer_id = clean_customer_id(customer_id)
    memories = await recall_memory(customer_id, query)

    return {
        "customer_id": customer_id,
        "items": memories,
        "total": len(memories)
    }


# --------------------------------------------------
# KNOWLEDGE HUB
# --------------------------------------------------

@app.post("/knowledge")
def add_knowledge(request: KnowledgeEntry):
    resource_id = new_id()

    with db() as conn:
        conn.execute(
            """
            INSERT INTO knowledge_resources
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                resource_id,
                request.category,
                request.brand,
                request.title,
                request.summary,
                request.url,
                request.source_name,
                request.verified_at
            )
        )

    return {
        "resource_id": resource_id,
        "message": "Knowledge resource saved."
    }


@app.get("/knowledge")
def list_knowledge(
    category: Optional[str] = None,
    brand: Optional[str] = None
):
    query = "SELECT * FROM knowledge_resources WHERE 1=1"
    params = []

    if category:
        query += " AND category=?"
        params.append(category)

    if brand:
        query += " AND LOWER(brand)=LOWER(?)"
        params.append(brand)

    query += " ORDER BY title"

    with db() as conn:
        rows = conn.execute(query, params).fetchall()

    return {
        "items": [dict(row) for row in rows],
        "total": len(rows)
    }


# --------------------------------------------------
# SERVICE FINDER
# --------------------------------------------------

@app.post("/services")
def add_service(request: ServiceEntry):
    service_id = new_id()

    with db() as conn:
        conn.execute(
            """
            INSERT INTO service_directory
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                service_id,
                request.category,
                request.brand,
                request.name,
                request.phone,
                request.address,
                request.city,
                request.website,
                request.source_url,
                request.verified_at,
                request.notes
            )
        )

    return {
        "service_id": service_id,
        "message": "Service entry saved."
    }


@app.get("/services")
def find_services(
    category: Optional[str] = None,
    brand: Optional[str] = None,
    city: Optional[str] = None
):
    query = "SELECT * FROM service_directory WHERE 1=1"
    params = []

    if category:
        query += " AND LOWER(category)=LOWER(?)"
        params.append(category)

    if brand:
        query += " AND LOWER(brand)=LOWER(?)"
        params.append(brand)

    if city:
        query += " AND LOWER(city)=LOWER(?)"
        params.append(city)

    query += " ORDER BY name"

    with db() as conn:
        rows = conn.execute(query, params).fetchall()

    return {
        "items": [dict(row) for row in rows],
        "total": len(rows),
        "note": "Only entries added to the RECALLX directory are shown. Verify contact details before use."
    }


# --------------------------------------------------
# CASE SUMMARY
# --------------------------------------------------

@app.get("/cases/{case_id}/summary")
def case_summary(
    case_id: str,
    customer_id: str = Query(DEFAULT_CUSTOMER_ID)
):
    customer_id = clean_customer_id(customer_id)
    context = case_context(case_id, customer_id)

    case = context["case"]

    messages = context["messages"]
    actions = context["actions"]

    customer_messages = [
        m["content"] for m in messages
        if m["role"] == "customer"
    ]

    assistant_messages = [
        m["content"] for m in messages
        if m["role"] == "assistant"
    ]

    return {
        "case_id": case_id,
        "title": case["title"],
        "category": case["category"],
        "status": case["status"],
        "priority": case["priority"],
        "problem_description": case["description"],
        "customer_statements": customer_messages,
        "support_guidance": assistant_messages,
        "actions": actions,
        "resolution_summary": case["resolution_summary"]
    }


# --------------------------------------------------
# DASHBOARD AND ANALYTICS
# --------------------------------------------------

@app.get("/dashboard")
def dashboard(
    customer_id: str = Query(DEFAULT_CUSTOMER_ID)
):
    customer_id = clean_customer_id(customer_id)

    with db() as conn:
        cases = conn.execute(
            """
            SELECT status, COUNT(*) AS total
            FROM cases
            WHERE customer_id=?
            GROUP BY status
            """,
            (customer_id,)
        ).fetchall()

        recent = conn.execute(
            """
            SELECT case_id, title, category,
                   status, priority, updated_at
            FROM cases
            WHERE customer_id=?
            ORDER BY updated_at DESC LIMIT 8
            """,
            (customer_id,)
        ).fetchall()

        total = conn.execute(
            "SELECT COUNT(*) FROM cases WHERE customer_id=?",
            (customer_id,)
        ).fetchone()[0]

        actions = conn.execute(
            "SELECT COUNT(*) FROM actions WHERE customer_id=?",
            (customer_id,)
        ).fetchone()[0]

    status_counts = {
        row["status"]: row["total"]
        for row in cases
    }

    return {
        "total_cases": total,
        "active_cases": sum(
            status_counts.get(s, 0)
            for s in (
                "open", "in_progress",
                "waiting_for_customer", "escalated"
            )
        ),
        "resolved_cases": status_counts.get("resolved", 0),
        "closed_cases": status_counts.get("closed", 0),
        "total_actions": actions,
        "status_breakdown": status_counts,
        "recent_cases": [dict(row) for row in recent]
    }


@app.get("/analytics")
def analytics(
    customer_id: str = Query(DEFAULT_CUSTOMER_ID)
):
    customer_id = clean_customer_id(customer_id)

    with db() as conn:
        categories = conn.execute(
            """
            SELECT category, COUNT(*) AS total
            FROM cases
            WHERE customer_id=?
            GROUP BY category
            ORDER BY total DESC
            """,
            (customer_id,)
        ).fetchall()

        outcomes = conn.execute(
            """
            SELECT outcome, COUNT(*) AS total
            FROM actions
            WHERE customer_id=?
            GROUP BY outcome
            """,
            (customer_id,)
        ).fetchall()

    return {
        "cases_by_category": [dict(row) for row in categories],
        "action_outcomes": [dict(row) for row in outcomes]
    }


# --------------------------------------------------
# SEARCH
# --------------------------------------------------

@app.get("/search")
def search(
    q: str = Query(min_length=1, max_length=200),
    customer_id: str = Query(DEFAULT_CUSTOMER_ID)
):
    customer_id = clean_customer_id(customer_id)
    term = f"%{q.strip()}%"

    with db() as conn:
        cases = conn.execute(
            """
            SELECT case_id, title, category, status, updated_at
            FROM cases
            WHERE customer_id=?
            AND (title LIKE ? OR description LIKE ?)
            ORDER BY updated_at DESC
            LIMIT 20
            """,
            (customer_id, term, term)
        ).fetchall()

        messages = conn.execute(
            """
            SELECT message_id, case_id, role, content, created_at
            FROM messages
            WHERE customer_id=? AND content LIKE ?
            ORDER BY created_at DESC
            LIMIT 20
            """,
            (customer_id, term)
        ).fetchall()

    return {
        "cases": [dict(row) for row in cases],
        "messages": [dict(row) for row in messages]
    }


# --------------------------------------------------
# RUN:
# python -m uvicorn backend.main:app --host 127.0.0.1 --port 8001
# --------------------------------------------------

