import React, { useRef, useState } from "react";
import { AlertCircle, CheckCircle2, FileText, Loader2, UploadCloud } from "lucide-react";
import type { SourceItemSummary } from "../types";

interface Props {
  sources: SourceItemSummary[];
  uploading: boolean;
  extracting: boolean;
  onUploadFiles: (files: File[]) => Promise<void>;
  onNextExtract: () => Promise<void>;
}

const ACCEPTED = ".pdf,.png,.jpg,.jpeg,.docx,.doc,.xlsx,.xlsm,.xls,.csv,.txt";

export const Step1Sources: React.FC<Props> = ({
  sources,
  uploading,
  extracting,
  onUploadFiles,
  onNextExtract,
}) => {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [manualText, setManualText] = useState("");

  const handleFiles = (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    void onUploadFiles(Array.from(fileList));
  };

  const handleAddManualText = async () => {
    const trimmed = manualText.trim();
    if (!trimmed) return;
    const blob = new Blob([trimmed], { type: "text/plain" });
    const file = new File([blob], `manual_notes_${Date.now()}.txt`, { type: "text/plain" });
    setManualText("");
    await onUploadFiles([file]);
  };

  const readyCount = sources.filter((s) => s.status === "ready").length;

  return (
    <section className="space-y-6">
      <div className="bg-white rounded-xl border border-slate-200 p-6 shadow-sm">
        <h2 className="text-lg font-semibold text-slate-900">
          Upload source documents
        </h2>
        <p className="text-sm text-slate-500 mt-1">
          Add ID cards, scanned PDFs, images, Word documents, or spreadsheets (max 25 MB each).
        </p>

        <div
          role="button"
          tabIndex={0}
          aria-label="Drop source files or click to browse"
          onClick={() => !uploading && inputRef.current?.click()}
          onKeyDown={(e) => {
            if (!uploading && (e.key === "Enter" || e.key === " ")) {
              e.preventDefault();
              inputRef.current?.click();
            }
          }}
          onDragOver={(e) => {
            e.preventDefault();
            if (!uploading) setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            if (!uploading) handleFiles(e.dataTransfer.files);
          }}
          className={`mt-5 border-2 border-dashed rounded-xl p-10 text-center cursor-pointer transition focus:outline-none focus:ring-2 focus:ring-indigo-500 ${
            dragging
              ? "border-indigo-500 bg-indigo-50/50"
              : "border-slate-300 hover:border-indigo-400 hover:bg-slate-50/60"
          }`}
        >
          <input
            ref={inputRef}
            type="file"
            multiple
            accept={ACCEPTED}
            className="hidden"
            onChange={(e) => {
              handleFiles(e.target.files);
              e.target.value = "";
            }}
          />
          <UploadCloud className="w-10 h-10 text-indigo-600 mx-auto mb-3" />
          <p className="text-sm font-medium text-slate-800">
            Drag & drop files here, or click to select
          </p>
          <p className="text-xs text-slate-500 mt-1">
            Supports PDF, PNG, JPG, DOCX, DOC, XLSX, XLSM, XLS, CSV, TXT
          </p>
        </div>

        <div className="mt-6 pt-5 border-t border-slate-100 space-y-2.5">
          <label className="block text-sm font-medium text-slate-800">
            Or type / paste source details directly
          </label>
          <textarea
            rows={3}
            value={manualText}
            onChange={(e) => setManualText(e.target.value)}
            placeholder={"Example:\nName: Rahul Sen\nMobile: 9876543210\nEmail: rahul@example.com"}
            className="w-full px-3 py-2 text-sm border border-slate-300 rounded-xl focus:outline-none focus:ring-2 focus:ring-indigo-500"
          />
          <div className="flex justify-end">
            <button
              type="button"
              disabled={!manualText.trim() || uploading}
              onClick={() => void handleAddManualText()}
              className="px-3.5 py-1.5 rounded-lg border border-indigo-200 bg-indigo-50 text-indigo-700 text-xs font-medium hover:bg-indigo-100 disabled:opacity-40 transition"
            >
              Add text to sources
            </button>
          </div>
        </div>

        {(uploading || sources.length > 0) && (
          <div className="mt-6 space-y-3">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              Uploaded files
            </h3>
            <div className="flex flex-wrap gap-2.5">
              {sources.map((src) => (
                <div
                  key={src.filename}
                  className={`inline-flex items-center gap-2 px-3 py-2 rounded-xl border text-sm ${
                    src.status === "error"
                      ? "bg-red-50 border-red-200 text-red-800"
                      : src.status === "reading"
                      ? "bg-indigo-50 border-indigo-200 text-indigo-800"
                      : "bg-slate-50 border-slate-200 text-slate-800"
                  }`}
                >
                  <FileText className="w-4 h-4 shrink-0" />
                  <span className="font-medium">{src.filename}</span>
                  <span className="text-xs text-slate-500">
                    ({src.page_count} {src.file_type === "xlsx" ? "sheet" : "pg"})
                  </span>
                  {src.status === "reading" && (
                    <span className="inline-flex items-center gap-1 text-xs text-indigo-600">
                      <Loader2 className="w-3.5 h-3.5 animate-spin" /> reading...
                    </span>
                  )}
                  {src.status === "ready" && (
                    <span className="inline-flex items-center gap-1 text-xs text-emerald-700">
                      <CheckCircle2 className="w-3.5 h-3.5" /> done
                    </span>
                  )}
                  {src.status === "error" && (
                    <span
                      className="inline-flex items-center gap-1 text-xs text-red-700"
                      title={src.error || "Failed"}
                    >
                      <AlertCircle className="w-3.5 h-3.5" /> failed
                    </span>
                  )}
                </div>
              ))}
              {uploading && sources.every((s) => s.status !== "reading") && (
                <div className="inline-flex items-center gap-2 px-3 py-2 rounded-xl bg-indigo-50 border border-indigo-200 text-sm text-indigo-700">
                  <Loader2 className="w-4 h-4 animate-spin" />
                  reading...
                </div>
              )}
            </div>
            {sources.some((s) => s.status === "error" && s.error) && (
              <div className="space-y-1 pt-1">
                {sources
                  .filter((s) => s.status === "error" && s.error)
                  .map((s) => (
                    <p key={s.filename} className="text-xs text-red-700">
                      {s.filename}: {s.error}
                    </p>
                  ))}
              </div>
            )}
          </div>
        )}
      </div>

      {extracting && (
        <div className="bg-white rounded-xl border border-slate-200 p-6 space-y-3 animate-pulse">
          <div className="h-4 bg-slate-200 rounded w-1/3" />
          <div className="h-3 bg-slate-100 rounded w-2/3" />
          <div className="h-3 bg-slate-100 rounded w-1/2" />
        </div>
      )}

      <div className="flex justify-end">
        <button
          type="button"
          disabled={readyCount === 0 || uploading || extracting}
          onClick={() => void onNextExtract()}
          className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-indigo-600 text-white text-sm font-medium hover:bg-indigo-700 disabled:opacity-50 disabled:cursor-not-allowed transition"
        >
          {extracting && <Loader2 className="w-4 h-4 animate-spin" />}
          {extracting ? "Extracting facts..." : "Extract & review data"}
        </button>
      </div>
    </section>
  );
};
