"""HTTP API for the web client: ask a question, then sign the answer off.

  pip install -r server/requirements.txt
  uvicorn server.app:app --reload          # from the repository root, port 8000

The agent package stays standard-library only. This layer translates HTTP into the same
calls the command line makes (run_agent, then review) and adds nothing to what they decide:
code still drops unverifiable claims, the judge still only flags, and a report is still
saved only when a named reviewer decides every claim and releases it.

Search: BM25 needs nothing; embedding and hybrid search embed each query the model writes
with Gemini, so they need GEMINI_API_KEY (the answering model can still be Claude). With
that key the default is embedding search, the best of the three in the retrieval
evaluation; DIARY_AGENT_RETRIEVER overrides the default.

Answers are kept in memory between /api/ask and the review, so the reviewer signs off the
claims the server produced, not whatever a browser sends back. A restart forgets them.

Follow-up questions: POST /api/ask with the session_id an earlier answer returned continues
that conversation (agent.session): the model sees a recap of the earlier turns and may cite
entries retrieved earlier in the session. Each turn is still its own answer to sign off.

Spoken entries: POST /api/transcribe takes an audio file and returns whisper.cpp's transcript
with a probability per word; it adds nothing. The client shows that to the speaker to confirm
or correct, then sends the confirmed text as spoken_entry with a new question, and the
conversation's diary has that entry for its turns. Only that conversation: the diary on disk
and other conversations do not see it, the same as --audio on the command line. Needs
whisper.cpp and DIARY_AGENT_WHISPER_MODEL on the server; /api/health says whether it has them.
"""
from __future__ import annotations

import copy
import json
import os
import tempfile
import time
import threading
import uuid
from collections import OrderedDict
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Literal

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from agent.agent import Result, run_agent
from agent.corpus import Diary, Entry, load_diary
from agent.embeddings import Embedder, EmbeddingError, live_embedder
from agent.llm import LLM, LLMError, estimate_cost, make_llm
from agent.memory import MemoryStore
from agent.review import APPROVE, REJECT, review
from agent.session import DEFAULT_BUDGET, Session
from agent.transcribe import TranscribeError, configured as speech_configured, transcribe
from .monitor import RequestLog, metrics as metrics_for

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIARY = ROOT / "data" / "synthetic_diary.json"
DEFAULT_REPORTS = ROOT / "reports"
MAX_KEPT_ANSWERS = 100
MAX_SESSIONS = 50
MAX_AUDIO_BYTES = 10 * 1024 * 1024
AUDIO_SUFFIXES = (".wav", ".flac", ".mp3", ".ogg")
LOW_CONFIDENCE = 0.5   # as agent/cli.py: words under this are pointed out, never removed
Retriever = Literal["bm25", "embed", "hybrid"]


class SpokenEntry(BaseModel):
    """A transcribed entry the speaker has confirmed, for this conversation only."""
    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    pain: int = Field(ge=0, le=10)
    mobility: int = Field(ge=0, le=10)
    text: str = Field(min_length=1, max_length=2000)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    judge: bool = True
    retriever: Retriever | None = None   # None: the server's default (see /api/health)
    session_id: str | None = None        # continue an earlier conversation
    max_steps: int = Field(default=8, ge=1, le=12)
    spoken_entry: SpokenEntry | None = None   # only with a new conversation


class Decision(BaseModel):
    decision: Literal["approve", "reject"]
    reason: str = Field(default="", max_length=500)


class ReviewRequest(BaseModel):
    reviewer: str = Field(min_length=1, max_length=100)
    decisions: list[Decision]
    release: bool


def answer_payload(answer_id: str, question: str, result: Result, model: str | None,
                   retriever: str, session: dict | None = None) -> dict:
    """The JSON the web client renders. Also what server/make_demo.py saves for the demo."""
    body = asdict(result)
    # Result.flagged decides what counts as flagged; this only marks those claims. A copy,
    # so the claims kept for review are not changed by what is added for display.
    flagged = {id(c) for c in result.flagged}
    body["claims"] = [{**copy.deepcopy(c), "flagged": id(c) in flagged} for c in result.claims]
    agent_cost = estimate_cost(model or "", result.input_tokens, result.cache_read_tokens,
                               result.cache_write_tokens, result.output_tokens)
    judge_cost = (estimate_cost(model or "", result.judge_input_tokens, 0, 0,
                                result.judge_output_tokens)
                  if result.judge_input_tokens else 0.0)
    return {
        "id": answer_id,
        "question": question,
        "model": model,
        "retriever": retriever,
        "session": session,   # {"id", "turn", "recap_turns", "recap_full"} or None
        **body,
        "cost_usd": {"agent": agent_cost, "judge": judge_cost},
    }


def session_lock(session: Session) -> threading.Lock:
    """One lock per conversation, created on first use."""
    if not hasattr(session, "_lock"):
        session._lock = threading.Lock()  # type: ignore[attr-defined]
    return session._lock  # type: ignore[attr-defined]


def create_app(diary: Diary | None = None,
               llm_factory: Callable[[], LLM] = make_llm,
               embedder_factory: Callable[[], Embedder] = lambda: live_embedder("embed"),
               reports_dir: Path = DEFAULT_REPORTS,
               cors_origins: tuple[str, ...] = ("http://localhost:5173",)) -> FastAPI:
    diary = diary or load_diary(DEFAULT_DIARY)
    entries = {e.date: e for e in diary.entries}
    answers: OrderedDict[str, dict] = OrderedDict()   # id -> {"question", "result", "reviewed"}
    sessions: OrderedDict[str, Session] = OrderedDict()
    memory = MemoryStore(reports_dir / "memory.json")   # reviewers' decisions, across restarts
    log = RequestLog(reports_dir)                       # requests.jsonl + traces/, for /api/metrics
    lock = threading.Lock()
    shared: dict[str, Embedder] = {}   # one embedder, so its in-memory query cache is reused

    def embedder() -> Embedder:
        """The shared embedder; EmbeddingError if GEMINI_API_KEY is not set."""
        if "e" not in shared:
            made = embedder_factory()
            if made is None:
                raise EmbeddingError("embedding search needs GEMINI_API_KEY")
            shared["e"] = made
        return shared["e"]

    def can_embed() -> tuple[bool, str | None]:
        try:
            embedder()
            return True, None
        except EmbeddingError as exc:
            return False, str(exc)

    def default_retriever() -> str:
        chosen = os.environ.get("DIARY_AGENT_RETRIEVER", "").lower()
        if chosen in ("bm25", "embed", "hybrid"):
            return chosen
        return "embed" if can_embed()[0] else "bm25"

    app = FastAPI(title="diary-agent", version="0.3.0")
    app.add_middleware(CORSMiddleware, allow_origins=list(cors_origins),
                       allow_methods=["GET", "POST"], allow_headers=["Content-Type"])

    @app.get("/api/health")
    def health() -> dict:
        try:
            llm_factory()
            live, problem = True, None
        except LLMError as exc:
            live, problem = False, str(exc)
        embed_ok, embed_problem = can_embed()
        speech_problem = speech_configured()
        return {"ok": True, "live": live, "problem": problem,
                "patient_id": diary.patient_id, "entries": len(diary.entries),
                "retrievers": {"bm25": True, "embed": embed_ok, "hybrid": embed_ok},
                "retriever_problem": embed_problem,
                "default_retriever": default_retriever(),
                "speech": speech_problem is None, "speech_problem": speech_problem}

    @app.get("/api/entries")
    def list_entries() -> list[dict]:
        return [asdict(e) for e in diary.entries]

    @app.get("/api/entries/{date}")
    def get_entry(date: str) -> dict:
        if date not in entries:
            raise HTTPException(404, f"no entry for {date}")
        return asdict(entries[date])

    @app.get("/api/metrics")
    def get_metrics(window_hours: float = 24.0) -> dict:
        """Rates, latency, cost and alerts over the request log for the last window_hours."""
        return metrics_for(log, max(0.01, min(window_hours, 24 * 365)))

    @app.post("/api/transcribe")
    def transcribe_audio(file: UploadFile) -> dict:
        """whisper.cpp on one uploaded file. Returns the transcript and each word's probability;
        the client shows it to the speaker, who confirms or corrects it before it is used."""
        problem = speech_configured()
        if problem:
            raise HTTPException(503, f"transcription is not set up on this server: {problem}")
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in AUDIO_SUFFIXES:
            raise HTTPException(415, f"send one of {', '.join(AUDIO_SUFFIXES)}; got {suffix or 'no extension'}")
        data = file.file.read(MAX_AUDIO_BYTES + 1)
        if len(data) > MAX_AUDIO_BYTES:
            raise HTTPException(413, f"audio over {MAX_AUDIO_BYTES // (1024 * 1024)} MB")
        if not data:
            raise HTTPException(422, "empty file")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"upload{suffix}"
            path.write_bytes(data)
            try:
                t = transcribe(path)
            except TranscribeError as exc:
                raise HTTPException(422, f"could not transcribe: {exc}") from exc
        return {"text": t.text, "model": t.model,
                "words": [{"word": w.text, "p": round(w.p, 3)} for w in t.words],
                "low_confidence": [w.text for w in t.low_confidence(LOW_CONFIDENCE)],
                "threshold": LOW_CONFIDENCE}

    def fail(question: str, status: int, detail: str, t0: float) -> HTTPException:
        log.error(question, status, detail, time.perf_counter() - t0)
        return HTTPException(status, detail)

    # Plain def, not async: run_agent blocks on HTTPS, so FastAPI runs it in a worker thread.
    @app.post("/api/ask")
    def ask(req: AskRequest) -> dict:
        t0 = time.perf_counter()
        try:
            llm = llm_factory()
        except LLMError as exc:
            raise fail(req.question, 503, str(exc), t0) from exc
        retriever = req.retriever or default_retriever()
        emb = None
        if retriever != "bm25":
            try:
                emb = embedder()
            except EmbeddingError as exc:
                raise fail(req.question, 503, str(exc), t0) from exc
        with lock:
            if req.session_id is not None:
                if req.spoken_entry is not None:
                    raise fail(req.question, 422, "a spoken entry starts a new conversation; do not send session_id with it", t0)
                session = sessions.get(req.session_id)
                if session is None:
                    raise fail(req.question, 404, "unknown session id (the server may have restarted)", t0)
                session.llm, session.judge = llm, (llm if req.judge else None)
                session.retriever, session.embedder = retriever, emb
                session_id = req.session_id
                sessions.move_to_end(session_id)
            else:
                conversation_diary = diary
                if req.spoken_entry is not None:
                    se = req.spoken_entry
                    if se.date in entries:
                        raise fail(req.question, 409, f"the diary already has an entry for {se.date}", t0)
                    # This conversation's diary only: the file and other conversations are unchanged.
                    conversation_diary = Diary(diary.patient_id,
                                               diary.entries + (Entry(se.date, se.pain, se.mobility, se.text),))
                session = Session(conversation_diary, llm, max_steps=req.max_steps, retriever=retriever, embedder=emb,
                                  judge=llm if req.judge else None, budget=DEFAULT_BUDGET,
                                  memory_notes=memory.recall(req.question, diary.patient_id))
                session_id = uuid.uuid4().hex[:12]
                sessions[session_id] = session
                while len(sessions) > MAX_SESSIONS:
                    sessions.popitem(last=False)
        try:
            # The session serialises its own turns; one conversation answers one question at a time.
            with session_lock(session):
                result = session.ask(req.question)
        except LLMError as exc:
            raise fail(req.question, 502, f"model call failed: {exc}", t0) from exc
        except EmbeddingError as exc:     # a search query could not be embedded
            raise fail(req.question, 502, f"embedding call failed: {exc}", t0) from exc
        answer_id = uuid.uuid4().hex[:12]
        with lock:
            answers[answer_id] = {"question": req.question, "result": result, "reviewed": False}
            while len(answers) > MAX_KEPT_ANSWERS:
                answers.popitem(last=False)
        recap = session.last_recap
        payload = answer_payload(answer_id, req.question, result, getattr(llm, "model", None), retriever,
                                 session={"id": session_id, "turn": len(session.turns),
                                          "recap_turns": recap.turns, "recap_full": recap.full,
                                          "context_chars": result.context_chars})
        payload["memory"] = list(session.memory_notes)
        try:
            log.ask(answer_id, req.question, result, retriever=retriever, judge=req.judge, session_id=session_id,
                    turn=len(session.turns), latency_s=time.perf_counter() - t0,
                    cost=(payload["cost_usd"]["agent"] or 0) + (payload["cost_usd"]["judge"] or 0)
                    if payload["cost_usd"]["agent"] is not None else None, model=getattr(llm, "model", None))
        except OSError as exc:            # logging must never cost the clinician the answer
            payload["log_error"] = str(exc)
        return payload

    @app.post("/api/answers/{answer_id}/review")
    def sign_off(answer_id: str, req: ReviewRequest) -> dict:
        with lock:
            kept = answers.get(answer_id)
            if kept is None:
                raise HTTPException(404, "unknown answer id (the server may have restarted)")
            if kept["reviewed"]:
                raise HTTPException(409, "this answer has already been signed off")
            result: Result = kept["result"]
            if len(req.decisions) != len(result.claims):
                raise HTTPException(422, f"expected {len(result.claims)} decisions, "
                                         f"got {len(req.decisions)}")
            pending = iter(req.decisions)

            def ask_one(_claim, _i, _n):
                d = next(pending)
                return (APPROVE if d.decision == "approve" else REJECT), d.reason

            try:
                report = review(kept["question"], result, req.reviewer, ask_one,
                                lambda _line: req.release)
            except ValueError as exc:      # e.g. a reviewer name of only spaces
                raise HTTPException(422, str(exc)) from exc
            if report is None:
                log.review(answer_id, False, 0, 0, req.reviewer)
                return {"released": False, "report": None, "path": None}
            # Marked as reviewed only once the report is on disk, so a failed write can be
            # retried instead of leaving an answer that is "signed off" with no record.
            path = reports_dir / f"{answer_id}.json"
            try:
                reports_dir.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            except OSError as exc:
                raise HTTPException(500, f"could not save the report: {exc}") from exc
            kept["reviewed"] = True
            memory.record(report, diary.patient_id)
            log.review(answer_id, True, len(report["approved_claims"]), len(report["rejected_claims"]), req.reviewer)
        return {"released": True, "report": report, "path": str(path)}

    return app


app = create_app()
