import { useState, useRef } from "react";
import { uploadDocument, deleteDocument } from "../api/client";
import { toast } from "./Toast";
import type { CollectionInfo } from "../types";

interface Props {
  collection: CollectionInfo | null;
  onUpload: (lastFilename?: string) => void;
}

export function DocumentUpload({ collection, onUpload }: Props) {
  const [uploading, setUploading] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);

  const handleFiles = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setUploading(true);
    let lastFilename: string | undefined;
    try {
      for (const file of Array.from(files)) {
        const result = await uploadDocument(file, "default");
        lastFilename = result.filename;
        const ocrNote = result.ocr_used ? " · OCR" : "";
        toast(
          `"${result.filename}" indexed — ${result.chunk_count} chunks · ${result.chunking_strategy}${ocrNote}`,
          "success"
        );
      }
      onUpload(lastFilename);
    } catch (err: unknown) {
      const msg =
        (err as { response?: { data?: { detail?: string } } })?.response?.data?.detail ||
        "Upload failed.";
      toast(msg, "error");
    } finally {
      setUploading(false);
      if (fileRef.current) fileRef.current.value = "";
    }
  };

  const handleDelete = async (filename: string) => {
    try {
      await deleteDocument(filename, "default");
      toast(`"${filename}" removed`, "info");
      onUpload();
    } catch {
      toast("Failed to delete document.", "error");
    }
  };

  const docs = collection?.documents ?? [];

  return (
    <div className="upload-panel">
      <h2 className="panel-title">Documents</h2>

      <div
        className={`drop-zone ${dragOver ? "drag-over" : ""} ${uploading ? "uploading" : ""}`}
        onClick={() => !uploading && fileRef.current?.click()}
        onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => { e.preventDefault(); setDragOver(false); handleFiles(e.dataTransfer.files); }}
      >
        <input
          ref={fileRef}
          type="file"
          multiple
          accept=".pdf,.txt,.md,.rst,.png,.jpg,.jpeg,.webp,.tiff"
          style={{ display: "none" }}
          onChange={(e) => handleFiles(e.target.files)}
        />
        {uploading ? (
          <div className="upload-status">
            <div className="spinner" />
            <span>Indexing document…</span>
          </div>
        ) : (
          <div className="upload-prompt">
            <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
              <path d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-8l-4-4m0 0L8 8m4-4v12" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            <span>Drop files or click to upload</span>
            <small>PDF · TXT · MD · RST · PNG · JPG &nbsp;·&nbsp; Max 50 MB</small>
          </div>
        )}
      </div>

      {docs.length > 0 ? (
        <div className="doc-list">
          <h3 className="doc-list-title">Indexed ({docs.length})</h3>
          {docs.map((doc) => (
            <div key={doc} className="doc-item">
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8z" />
                <polyline points="14 2 14 8 20 8" />
              </svg>
              <span className="doc-name" title={doc}>{doc}</span>
              <button className="doc-delete" onClick={() => handleDelete(doc)} title="Remove">×</button>
            </div>
          ))}
          {collection && (
            <p className="doc-stats">{collection.document_count.toLocaleString()} total chunks indexed</p>
          )}
        </div>
      ) : (
        <p className="empty-docs">No documents uploaded yet.</p>
      )}
    </div>
  );
}
