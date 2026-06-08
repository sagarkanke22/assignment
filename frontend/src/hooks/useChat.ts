import { useState, useCallback } from "react";
import type { ChatMessage, Source } from "../types";
import { streamMessage } from "../api/client";

export interface AssistantMeta {
  confidence?: "high" | "medium" | "low";
  faithfulness_score?: number;
  is_non_answer?: boolean;
  flags?: string[];
}

interface MessageWithSources extends ChatMessage {
  sources?: Source[];
  meta?: AssistantMeta;
  isLoading?: boolean;
}

export function useChat(collectionName: string) {
  const [messages, setMessages] = useState<MessageWithSources[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const send = useCallback(
    async (text: string) => {
      if (!text.trim() || isLoading) return;

      const userMsg: MessageWithSources = { role: "user", content: text };
      const placeholder: MessageWithSources = { role: "assistant", content: "", isLoading: true };

      setMessages((prev) => [...prev, userMsg, placeholder]);
      setIsLoading(true);
      setError(null);

      const history: ChatMessage[] = messages.map(({ role, content }) => ({ role, content }));

      try {
        for await (const event of streamMessage(text, history, collectionName)) {
          if (event.type === "sources") {
            setMessages((prev) => {
              const last = prev[prev.length - 1];
              return [...prev.slice(0, -1), { ...last, sources: event.sources }];
            });
          } else if (event.type === "token") {
            setMessages((prev) => {
              const last = prev[prev.length - 1];
              return [...prev.slice(0, -1), { ...last, content: last.content + event.token }];
            });
          } else if (event.type === "meta") {
            setMessages((prev) => {
              const last = prev[prev.length - 1];
              return [...prev.slice(0, -1), {
                ...last,
                isLoading: false,
                meta: {
                  confidence: event.confidence,
                  faithfulness_score: event.faithfulness_score,
                  is_non_answer: event.is_non_answer,
                  flags: event.flags,
                },
              }];
            });
          } else if (event.type === "done") {
            setMessages((prev) => {
              const last = prev[prev.length - 1];
              return [...prev.slice(0, -1), { ...last, isLoading: false }];
            });
          }
        }
      } catch (err: unknown) {
        const message = (err as Error).message || "Something went wrong. Please try again.";
        setError(message);
        setMessages((prev) => prev.slice(0, -1));
      } finally {
        setIsLoading(false);
      }
    },
    [messages, isLoading, collectionName]
  );

  const clear = useCallback(() => {
    setMessages([]);
    setError(null);
  }, []);

  return { messages, isLoading, error, send, clear };
}
