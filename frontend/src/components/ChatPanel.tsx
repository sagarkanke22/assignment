import { useState, useRef, useEffect, KeyboardEvent } from "react";
import ReactMarkdown from "react-markdown";
import { useChat } from "../hooks/useChat";
import { SourceCard } from "./SourceCard";
import { SuggestedQuestions } from "./SuggestedQuestions";
import { ConfidenceBadge } from "./ConfidenceBadge";

interface Props {
  hasDocuments: boolean;
  latestFilename: string | null;
}

export function ChatPanel({ hasDocuments, latestFilename }: Props) {
  const { messages, isLoading, error, send, clear } = useChat("default");
  const [input, setInput] = useState("");
  const [showSuggestions, setShowSuggestions] = useState(true);
  const bottomRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  // Show suggestions again whenever a new doc is uploaded
  useEffect(() => {
    if (latestFilename) setShowSuggestions(true);
  }, [latestFilename]);

  const handleSend = (text?: string) => {
    const msg = (text ?? input).trim();
    if (!msg || isLoading || !hasDocuments) return;
    setShowSuggestions(false);
    send(msg);
    setInput("");
    if (textareaRef.current) textareaRef.current.style.height = "auto";
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  const handleInput = () => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = Math.min(el.scrollHeight, 160) + "px";
  };

  const hasMessages = messages.length > 0;

  return (
    <div className="chat-panel">
      <div className="chat-header">
        <h2 className="panel-title">Chat</h2>
        {hasMessages && (
          <button className="clear-btn" onClick={() => { clear(); setShowSuggestions(true); }}>
            New conversation
          </button>
        )}
      </div>

      <div className="messages">
        {!hasDocuments && (
          <div className="empty-chat">
            <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1" opacity="0.3">
              <path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8z" />
              <polyline points="14 2 14 8 20 8" />
              <line x1="16" y1="13" x2="8" y2="13" />
              <line x1="16" y1="17" x2="8" y2="17" />
            </svg>
            <p>Upload documents on the left to get started.</p>
          </div>
        )}

        {hasDocuments && !hasMessages && showSuggestions && (
          <div className="welcome-area">
            <p className="welcome-hint">Ask anything about your documents, or try one of these:</p>
            <SuggestedQuestions
              filename={latestFilename}
              onSelect={(q) => handleSend(q)}
            />
          </div>
        )}

        {messages.map((msg, i) => (
          <div key={i} className={`message ${msg.role}`}>
            <div className="message-bubble">
              {msg.isLoading ? (
                <div className="typing-indicator"><span /><span /><span /></div>
              ) : (
                <>
                  <div className="message-content">
                    <ReactMarkdown>{msg.content}</ReactMarkdown>
                  </div>
                  {msg.role === "assistant" && msg.meta?.confidence && (
                    <ConfidenceBadge
                      confidence={msg.meta.confidence}
                      faithfulness={msg.meta.faithfulness_score ?? 0}
                      flags={msg.meta.flags ?? []}
                    />
                  )}
                  {msg.role === "assistant" && msg.sources && (
                    <SourceCard sources={msg.sources} />
                  )}
                </>
              )}
            </div>
          </div>
        ))}

        {error && <div className="chat-error">{error}</div>}
        <div ref={bottomRef} />
      </div>

      <div className="input-area">
        <textarea
          ref={textareaRef}
          className="chat-input"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleKeyDown}
          onInput={handleInput}
          placeholder={
            hasDocuments
              ? "Ask a question… (Enter to send, Shift+Enter for newline)"
              : "Upload documents first"
          }
          disabled={!hasDocuments || isLoading}
          rows={1}
        />
        <button
          className="send-btn"
          onClick={() => handleSend()}
          disabled={!hasDocuments || isLoading || !input.trim()}
        >
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <line x1="22" y1="2" x2="11" y2="13" />
            <polygon points="22 2 15 22 11 13 2 9 22 2" />
          </svg>
        </button>
      </div>
    </div>
  );
}
