import { useEffect, useState } from "react";
import type { Retriever } from "../types";

const LABELS: Record<Retriever, { name: string; hint: string }> = {
  bm25: { name: "BM25", hint: "Keyword search. No key needed; misses paraphrases." },
  embed: { name: "Embedding", hint: "Search by meaning (Gemini embeddings). Best in the retrieval evaluation." },
  hybrid: { name: "Hybrid", hint: "BM25 and embedding rankings fused (RRF)." },
};

interface Props {
  suggestions?: string[];
  loading: boolean;
  retrievers?: Record<Retriever, boolean>;
  defaultRetriever?: Retriever;
  retrieverProblem?: string | null;
  followUp?: boolean; // a conversation is open: the next question continues it
  onAsk: (question: string, judge: boolean, retriever?: Retriever) => void;
  onNewConversation?: () => void;
}

export default function AskForm({ suggestions, loading, retrievers, defaultRetriever, retrieverProblem, followUp, onAsk, onNewConversation }: Props) {
  const [question, setQuestion] = useState("");
  const [judge, setJudge] = useState(true);
  const [retriever, setRetriever] = useState<Retriever | undefined>(undefined);

  // Follow the server's default until the user picks one; the default arrives with /api/health.
  useEffect(() => {
    setRetriever((current) => current ?? defaultRetriever);
  }, [defaultRetriever]);

  function submit(q: string) {
    if (!q.trim() || loading) return;
    setQuestion(q);
    onAsk(q.trim(), judge, retriever);
  }

  return (
    <form
      className="composer"
      onSubmit={(e) => {
        e.preventDefault();
        submit(question);
      }}
    >
      <label htmlFor="question" className="sr-only">
        Question
      </label>
      <textarea
        id="question"
        rows={2}
        value={question}
        onChange={(e) => setQuestion(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
            e.preventDefault();
            submit(question);
          }
        }}
        placeholder={followUp ? "Ask a follow-up… (\"that\", \"afterwards\" refer to the earlier answers)" : "Ask about this patient's diary…"}
        maxLength={500}
      />
      <div className="composer-bar">
        <label className={`toggle ${judge ? "on" : ""}`}>
          <input type="checkbox" checked={judge} onChange={(e) => setJudge(e.target.checked)} />
          <span className="switch" aria-hidden />
          Judge
        </label>
        {retrievers && (
          <div className="segmented" role="radiogroup" aria-label="Search method">
            {(Object.keys(LABELS) as Retriever[]).map((r) => (
              <button
                key={r}
                type="button"
                role="radio"
                aria-checked={retriever === r}
                disabled={!retrievers[r] || loading}
                title={retrievers[r] ? LABELS[r].hint : (retrieverProblem ?? "Not available")}
                onClick={() => setRetriever(r)}
              >
                {LABELS[r].name}
              </button>
            ))}
          </div>
        )}
        {followUp && onNewConversation && (
          <button type="button" className="chip" onClick={onNewConversation} disabled={loading}>
            New conversation
          </button>
        )}
        <button type="submit" className="send" disabled={loading || !question.trim()} aria-label="Ask">
          {loading ? "…" : "↑"}
        </button>
      </div>
      {suggestions && suggestions.length > 0 && (
        <div className="suggest">
          {suggestions.map((s) => (
            <button type="button" key={s} className="chip" onClick={() => submit(s)} disabled={loading}>
              {s}
            </button>
          ))}
        </div>
      )}
    </form>
  );
}
