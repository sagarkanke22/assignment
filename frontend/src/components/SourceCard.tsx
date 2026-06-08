import { useState } from "react";
import type { Source } from "../types";

interface Props {
  sources: Source[];
}

export function SourceCard({ sources }: Props) {
  const [expanded, setExpanded] = useState<number | null>(null);

  if (!sources.length) return null;

  const matchLabel = (src: Source) => {
    if (src.in_semantic && src.in_keyword) return { text: "semantic + keyword", cls: "match-both" };
    if (src.in_keyword) return { text: "keyword", cls: "match-keyword" };
    return { text: "semantic", cls: "match-semantic" };
  };

  return (
    <div className="sources">
      <p className="sources-header">
        <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
          <circle cx="11" cy="11" r="8" /><line x1="21" y1="21" x2="16.65" y2="16.65" />
        </svg>
        {sources.length} source{sources.length > 1 ? "s" : ""}
      </p>
      <div className="source-list">
        {sources.map((src, i) => {
          const label = matchLabel(src);
          return (
            <div key={i} className="source-item">
              <button
                className="source-header"
                onClick={() => setExpanded(expanded === i ? null : i)}
              >
                <span className="source-file">{src.filename}</span>
                <span className={`match-badge ${label.cls}`}>{label.text}</span>
                <span className="source-score">{(src.similarity * 100).toFixed(0)}%</span>
                <span className="source-chevron">{expanded === i ? "▾" : "▸"}</span>
              </button>
              {expanded === i && (
                <p className="source-content">{src.content}</p>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
