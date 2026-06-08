import axios from "axios";
import type { ChatMessage, ChatResponse, CollectionInfo, DocumentInfo } from "../types";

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
