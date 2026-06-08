import { useState, useEffect, useCallback } from "react";
import { DocumentUpload } from "./components/DocumentUpload";
import { ChatPanel } from "./components/ChatPanel";
import { ToastContainer } from "./components/Toast";
import { getCollection } from "./api/client";
import type { CollectionInfo } from "./types";
import "./styles.css";

export default function App() {
  const [collection, setCollection] = useState<CollectionInfo | null>(null);
  const [latestFilename, setLatestFilename] = useState<string | null>(null);

  const refreshCollection = useCallback(async (filename?: string) => {
    try {
      const data = await getCollection("default");
      setCollection(data);
      if (filename) setLatestFilename(filename);
    } catch {
      setCollection({ name: "default", document_count: 0, documents: [] });
    }
  }, []);

  useEffect(() => {
    refreshCollection();
  }, [refreshCollection]);

  const hasDocuments = (collection?.documents.length ?? 0) > 0;

  return (
    <div className="app">
      <header className="app-header">
        <div className="header-inner">
          <div className="logo">
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8z" />
              <polyline points="14 2 14 8 20 8" />
              <line x1="16" y1="13" x2="8" y2="13" />
              <line x1="16" y1="17" x2="8" y2="17" />
            </svg>
            DocChat
          </div>
          <span className="header-divider">|</span>
          <p className="header-subtitle">Chat with your documents using AI</p>
        </div>
      </header>

      <main className="app-main">
        <aside className="sidebar">
          <DocumentUpload collection={collection} onUpload={refreshCollection} />
        </aside>
        <section className="chat-section">
          <ChatPanel hasDocuments={hasDocuments} latestFilename={latestFilename} />
        </section>
      </main>

      <ToastContainer />
    </div>
  );
}
