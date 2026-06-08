import { useState, useEffect } from "react";
import axios from "axios";

interface Props {
  filename: string | null;
  onSelect: (question: string) => void;
}

export function SuggestedQuestions({ filename, onSelect }: Props) {
  const [questions, setQuestions] = useState<string[]>([]);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!filename) { setQuestions([]); return; }
    setLoading(true);
    setQuestions([]);

    axios
      .post("http://localhost:8000/documents/suggest-questions", {
        filename,
        collection_name: "default",
      })
      .then((r) => setQuestions(r.data.questions || []))
      .catch(() => setQuestions([]))
      .finally(() => setLoading(false));
  }, [filename]);

  if (!filename) return null;

  return (
    <div className="suggestions">
      <p className="suggestions-label">
        {loading ? "Generating questions…" : questions.length > 0 ? "Suggested questions:" : ""}
      </p>
      {loading && <div className="suggestions-skeleton" />}
      {questions.map((q, i) => (
        <button key={i} className="suggestion-chip" onClick={() => onSelect(q)}>
          {q}
        </button>
      ))}
    </div>
  );
}
