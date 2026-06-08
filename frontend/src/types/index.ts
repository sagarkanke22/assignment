export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
}

export interface Source {
  filename: string;
  chunk_index: number;
  content: string;
  similarity: number;
  bm25_score: number;
  rrf_score: number;
  in_semantic: boolean;
  in_keyword: boolean;
}

export interface ChatResponse {
  answer: string;
  sources: Source[];
  confidence: "high" | "medium" | "low";
  faithfulness_score: number;
  is_non_answer: boolean;
  flags: string[];
}

export interface DocumentInfo {
  id: string;
  filename: string;
  chunk_count: number;
  collection_name: string;
  chunking_strategy: string;
  ocr_used: boolean;
}

export interface CollectionInfo {
  name: string;
  document_count: number;
  documents: string[];
}

export type StreamEvent =
  | { type: "sources"; sources: Source[] }
  | { type: "token"; token: string }
  | { type: "meta"; confidence: "high" | "medium" | "low"; faithfulness_score: number; is_non_answer: boolean; flags: string[] }
  | { type: "done" };
