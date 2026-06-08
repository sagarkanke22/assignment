import axios from "axios";
import type { ChatMessage, ChatResponse, CollectionInfo, DocumentInfo, StreamEvent } from "../types";

const api = axios.create({ baseURL: "http://localhost:8000" });

export async function uploadDocument(
  file: File,
  collectionName: string = "default"
): Promise<DocumentInfo> {
  const form = new FormData();
  form.append("file", file);
  form.append("collection_name", collectionName);
  const { data } = await api.post<DocumentInfo>("/documents/upload", form);
  return data;
}

export async function getCollection(name: string = "default"): Promise<CollectionInfo> {
  const { data } = await api.get<CollectionInfo>(`/documents/${name}`);
  return data;
}

export async function deleteDocument(filename: string, collectionName: string = "default"): Promise<void> {
  await api.delete("/documents/", {
    data: { filename, collection_name: collectionName },
  });
}

export async function sendMessage(
  message: string,
  history: ChatMessage[],
  collectionName: string = "default"
): Promise<ChatResponse> {
  const { data } = await api.post<ChatResponse>("/chat/", {
    message,
    history,
    collection_name: collectionName,
  });
  return data;
}

export async function* streamMessage(
  message: string,
  history: ChatMessage[],
  collectionName: string = "default"
): AsyncGenerator<StreamEvent> {
  const response = await fetch("http://localhost:8000/chat/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, history, collection_name: collectionName }),
  });

  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || "Stream request failed");
  }

  const reader = response.body!.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split("\n\n");
    buffer = parts.pop() ?? "";

    for (const part of parts) {
      if (part.startsWith("data: ")) {
        yield JSON.parse(part.slice(6)) as StreamEvent;
      }
    }
  }
}
