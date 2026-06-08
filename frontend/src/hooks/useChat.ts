import { useState, useCallback } from "react";
import type { ChatMessage, Source } from "../types";
import { sendMessage } from "../api/client";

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
        const response = await sendMessage(text, history, collectionName);
        setMessages((prev) => [
          ...prev.slice(0, -1),
          {
            role: "assistant",
            content: response.answer,
            sources: response.sources,
            meta: {
              confidence: response.confidence,
              faithfulness_score: response.faithfulness_score,
              is_non_answer: response.is_non_answer,
              flags: response.flags,
            },
          },
        ]);
      } catch (err: unknown) {
        const message =
          (err as { response?: { data?: { detail?: string } } })?.response?.data?.detail ||
          "Something went wrong. Please try again.";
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
