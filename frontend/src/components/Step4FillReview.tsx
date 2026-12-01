import React, { useState } from "react";
import { Download, Loader2 } from "lucide-react";
import type { Fact, FillResponse, FormField, Mapping } from "../types";

interface Props {
  sessionId: string;
  fields: FormField[];
  mappings: Mapping[];
  facts: Fact[];
  fillResult: FillResponse | null;
  saving: boolean;
  onPatchMapping: (
    fieldId: string,
    patch: { value?: string | null; source_fact_id?: string | null }
  ) => Promise<void>;
}

type FilterTab = "all" | "review" | "empty";

export const Step4FillReview: React.FC<Props> = ({
  sessionId,
  fields,
  mappings,
  facts,
  fillResult,
  saving,
  onPatchMapping,
}) => {
  const [filter, setFilter] = useState<FilterTab>("all");
  const [page, setPage] = useState(1);
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const [previewTick, setPreviewTick] = useState(0);

  const fieldById = new Map(fields.map((f) => [f.id, f]));
  const factById = new Map(facts.map((f) => [f.id, f]));

  const filtered = mappings.filter((m) => {
    if (filter === "review") return m.status === "review";
    if (filter === "empty") return m.status === "empty";
    return true;
  });

  const handleSave = async (fieldId: string, val: string) => {
    await onPatchMapping(fieldId, { value: val });
    setPreviewTick((t) => t + 1);
  };

  const handlePickFact = async (fieldId: string, factId: string) => {
    if (!factId) return;
    await onPatchMapping(fieldId, { source_fact_id: factId });
    setPreviewTick((t) => t + 1);
  };

  const reviewCount = mappings.filter((m) => m.status === "review").length;
  const emptyCount = mappings.filter((m) => m.status === "empty").length;

  return (
    <section className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
        <div>
          <h2 className="text-lg font-semibold text-slate-900">
            Review &amp; download filled form
          </h2>
          <p className="text-sm text-slate-500 mt-0.5">
            Verify mapped values on the right and preview the rendered document on the left.
          </p>
        </div>
        {fillResult && (
          <a
            href={fillResult.download_url}
            download={fillResult.filename}
            className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-indigo-600 text-white text-sm font-medium hover:bg-indigo-700 transition shrink-0"
          >
            <Download className="w-4 h-4" />
            Download filled form
          </a>
        )}
      </div>

      <div className="grid grid-cols-1 md:grid-cols-12 gap-6 items-start">
        <div className="md:col-span-6 bg-white rounded-xl border border-slate-200 p-4 shadow-sm">
          <div className="flex items-center justify-between mb-3">
            <span className="text-sm font-semibold text-slate-900">
              Filled preview
            </span>
            {fillResult && fillResult.preview_pages > 1 && (
              <div className="flex items-center gap-2 text-xs">
                <button
                  type="button"
                  disabled={page <= 1}
                  onClick={() => setPage((p) => Math.max(1, p - 1))}
                  className="px-2.5 py-1 rounded-lg border border-slate-200 disabled:opacity-40"
                >
                  Prev
                </button>
                <span>
                  Page {page} / {fillResult.preview_pages}
                </span>
                <button
                  type="button"
                  disabled={page >= fillResult.preview_pages}
                  onClick={() =>
                    setPage((p) => Math.min(fillResult.preview_pages, p + 1))
                  }
                  className="px-2.5 py-1 rounded-lg border border-slate-200 disabled:opacity-40"
                >
                  Next
                </button>
              </div>
            )}
          </div>
          {fillResult ? (
            <img
              src={`/api/sessions/${sessionId}/preview/${page}?t=${previewTick}`}
              alt={`Filled form preview page ${page}`}
              className="w-full rounded-lg border border-slate-200 bg-slate-50 object-contain"
            />
          ) : (
            <div className="h-80 rounded-lg bg-slate-50 flex items-center justify-center text-sm text-slate-400">
              Generating preview...
            </div>
          )}
        </div>

        <div className="md:col-span-6 bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
          <div className="px-4 py-3 border-b border-slate-200 flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5" role="tablist">
              {(
                [
                  { id: "all", label: `All (${mappings.length})` },
                  { id: "review", label: `Needs review (${reviewCount})` },
                  { id: "empty", label: `Empty (${emptyCount})` },
                ] as const
              ).map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  role="tab"
                  aria-selected={filter === tab.id}
                  onClick={() => setFilter(tab.id)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-medium transition ${
                    filter === tab.id
                      ? "bg-indigo-600 text-white"
                      : "text-slate-600 hover:bg-slate-100"
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>
            {saving && <Loader2 className="w-4 h-4 animate-spin text-indigo-600" />}
          </div>

          <div className="divide-y divide-slate-100 max-h-[560px] overflow-y-auto">
            {filtered.map((m) => {
              const fld = fieldById.get(m.field_id);
              if (!fld) return null;
              const srcFact = m.source_fact_ids.length
                ? factById.get(m.source_fact_ids[0])
                : undefined;
              const dotClass =
                m.status === "auto"
                  ? "bg-emerald-500"
                  : m.status === "review"
                  ? "bg-amber-500"
                  : m.status === "empty"
                  ? "bg-rose-500"
                  : "bg-slate-300";
              const currentVal = drafts[m.field_id] ?? m.value ?? "";

              return (
                <div
                  key={m.field_id}
                  title={
                    srcFact
                      ? `Source (${srcFact.source.file}): ${srcFact.source.snippet}`
                      : m.reason || undefined
                  }
                  className="p-4 space-y-2 hover:bg-slate-50/70 transition"
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2 min-w-0">
                      <span
                        className={`w-2.5 h-2.5 rounded-full shrink-0 ${dotClass}`}
                        aria-label={`Status: ${m.status}`}
                      />
                      <span className="text-sm font-medium text-slate-900 truncate">
                        {fld.label}
                      </span>
                    </div>
                    <span className="text-xs text-slate-400 shrink-0">
                      {m.status}
                    </span>
                  </div>

                  {m.reason && (
                    <p className="text-xs text-amber-700">{m.reason}</p>
                  )}

                  {m.status !== "skipped" && (
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                      <div className="flex gap-1.5">
                        <input
                          type="text"
                          value={currentVal}
                          placeholder="Enter value..."
                          onChange={(e) =>
                            setDrafts((prev) => ({
                              ...prev,
                              [m.field_id]: e.target.value,
                            }))
                          }
                          onBlur={() => {
                            if (
                              drafts[m.field_id] !== undefined &&
                              drafts[m.field_id] !== (m.value ?? "")
                            ) {
                              void handleSave(m.field_id, drafts[m.field_id]);
                            }
                          }}
                          onKeyDown={(e) => {
                            if (e.key === "Enter") {
                              void handleSave(m.field_id, currentVal);
                            }
                          }}
                          className="w-full px-2.5 py-1.5 text-sm border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-indigo-500"
                        />
                      </div>

                      <select
                        aria-label={`Pick from profile for ${fld.label}`}
                        value=""
                        onChange={(e) =>
                          void handlePickFact(m.field_id, e.target.value)
                        }
                        className="px-2.5 py-1.5 text-xs border border-slate-200 rounded-lg bg-white text-slate-700 focus:outline-none focus:ring-2 focus:ring-indigo-500"
                      >
                        <option value="">Pick from profile...</option>
                        {facts.map((fct) => (
                          <option key={fct.id} value={fct.id}>
                            {fct.label_in_doc}: {fct.value}
                          </option>
                        ))}
                      </select>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </section>
  );
};
