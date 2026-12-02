import React, { useState } from "react";
import { AlertTriangle, Check, Edit3, Eye } from "lucide-react";
import { sourceCropUrl } from "../api";
import type { Fact, FactConflict, Profile } from "../types";

interface Props {
  sessionId: string;
  profiles: Profile[];
  selectedProfileId: string;
  onSelectProfile: (profileId: string) => void;
  onPatchFact: (factId: string, value: string, resolveConflict?: boolean) => Promise<void>;
  onContinue: () => void;
}

export const Step2ReviewData: React.FC<Props> = ({
  sessionId,
  profiles,
  selectedProfileId,
  onSelectProfile,
  onPatchFact,
  onContinue,
}) => {
  const activeProfile =
    profiles.find((p) => p.id === selectedProfileId) ?? profiles[0] ?? null;

  const [editingId, setEditingId] = useState<string | null>(null);
  const [draftVal, setDraftVal] = useState("");
  const [selectedFact, setSelectedFact] = useState<Fact | null>(null);
  const [cropError, setCropError] = useState(false);

  if (!activeProfile) {
    return (
      <div className="bg-white rounded-xl border border-slate-200 p-8 text-center text-sm text-slate-500">
        No extracted profile data yet.
      </div>
    );
  }

  const conflictBySem: Record<string, FactConflict> = {};
  for (const c of activeProfile.conflicts) {
    if (c.conflict) conflictBySem[c.semantic_type] = c;
  }

  const saveEdit = async (factId: string) => {
    if (!draftVal.trim()) return;
    await onPatchFact(factId, draftVal.trim(), true);
    setEditingId(null);
  };

  return (
    <section className="space-y-6">
      {profiles.length > 1 && (
        <div className="bg-white rounded-xl border border-slate-200 p-4 flex items-center justify-between">
          <span className="text-sm font-medium text-slate-700">
            Select extracted record profile
          </span>
          <select
            value={activeProfile.id}
            onChange={(e) => onSelectProfile(e.target.value)}
            className="text-sm border border-slate-300 rounded-lg px-3 py-1.5 focus:outline-none focus:ring-2 focus:ring-indigo-500"
          >
            {profiles.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name} ({p.facts.length} facts)
              </option>
            ))}
          </select>
        </div>
      )}

      <div className="grid grid-cols-1 md:grid-cols-12 gap-6 items-start">
        <div className="md:col-span-8 bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
          <div className="px-6 py-4 border-b border-slate-200 flex items-center justify-between">
            <div>
              <h2 className="text-lg font-semibold text-slate-900">
                Extracted profile facts
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Click any row to inspect its source location, or edit values inline.
              </p>
            </div>
            {activeProfile.conflicts.length > 0 && (
              <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-amber-100 text-amber-800 text-xs font-medium">
                <AlertTriangle className="w-3.5 h-3.5" />
                {activeProfile.conflicts.length} conflict(s)
              </span>
            )}
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-sm text-left">
              <thead className="bg-slate-50 text-xs uppercase text-slate-500 border-b border-slate-200">
                <tr>
                  <th className="px-4 py-3 font-semibold">Field</th>
                  <th className="px-4 py-3 font-semibold">Value</th>
                  <th className="px-4 py-3 font-semibold">Source</th>
                  <th className="px-4 py-3 font-semibold">Confidence</th>
                  <th className="px-4 py-3 font-semibold text-right">Edit</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {activeProfile.facts.map((fact) => {
                  const conflict = conflictBySem[fact.semantic_type];
                  const isEditing = editingId === fact.id;
                  const isSelected = selectedFact?.id === fact.id;
                  return (
                    <React.Fragment key={fact.id}>
                      <tr
                        onClick={() => {
                          setCropError(false);
                          setSelectedFact(fact);
                        }}
                        className={`cursor-pointer transition ${
                          conflict
                            ? "bg-amber-50/70 hover:bg-amber-50"
                            : isSelected
                            ? "bg-indigo-50/50"
                            : "hover:bg-slate-50"
                        }`}
                      >
                        <td className="px-4 py-3">
                          <div className="font-medium text-slate-900">
                            {fact.label_in_doc}
                          </div>
                          <div className="text-xs text-slate-400">
                            {fact.semantic_type}
                          </div>
                        </td>
                        <td
                          className="px-4 py-3"
                          onClick={(e) => isEditing && e.stopPropagation()}
                        >
                          {isEditing ? (
                            <div className="flex items-center gap-1.5">
                              <input
                                type="text"
                                value={draftVal}
                                onChange={(e) => setDraftVal(e.target.value)}
                                onKeyDown={(e) => {
                                  if (e.key === "Enter") void saveEdit(fact.id);
                                  if (e.key === "Escape") setEditingId(null);
                                }}
                                autoFocus
                                className="w-full px-2.5 py-1 text-sm border border-indigo-400 rounded-lg focus:outline-none focus:ring-2 focus:ring-indigo-500"
                              />
                              <button
                                type="button"
                                aria-label="Save fact"
                                onClick={() => void saveEdit(fact.id)}
                                className="p-1.5 rounded-lg bg-indigo-600 text-white hover:bg-indigo-700"
                              >
                                <Check className="w-3.5 h-3.5" />
                              </button>
                            </div>
                          ) : (
                            <span className="text-slate-800 font-medium">
                              {fact.value}
                            </span>
                          )}
                        </td>
                        <td className="px-4 py-3 text-xs text-slate-600">
                          <div>{fact.source.file}</div>
                          <div className="text-slate-400">
                            {fact.source.cell
                              ? `${fact.source.sheet || "Sheet"}!${fact.source.cell}`
                              : fact.source.page
                              ? `Page ${fact.source.page}`
                              : ""}
                          </div>
                        </td>
                        <td className="px-4 py-3">
                          <span
                            className={`inline-flex items-center px-2 py-0.5 rounded-full text-xs font-medium ${
                              fact.confidence >= 0.85
                                ? "bg-emerald-100 text-emerald-800"
                                : "bg-amber-100 text-amber-800"
                            }`}
                          >
                            {Math.round(fact.confidence * 100)}%
                          </span>
                        </td>
                        <td
                          className="px-4 py-3 text-right"
                          onClick={(e) => e.stopPropagation()}
                        >
                          <button
                            type="button"
                            aria-label={`Edit ${fact.label_in_doc}`}
                            onClick={() => {
                              setEditingId(fact.id);
                              setDraftVal(fact.value);
                            }}
                            className="p-1.5 rounded-lg text-slate-500 hover:text-indigo-600 hover:bg-indigo-50"
                          >
                            <Edit3 className="w-4 h-4" />
                          </button>
                        </td>
                      </tr>
                      {conflict && (
                        <tr className="bg-amber-50/90">
                          <td colSpan={5} className="px-4 py-2.5">
                            <div className="flex flex-wrap items-center gap-2 text-xs">
                              <span className="font-semibold text-amber-800">
                                Conflict detected — pick the correct value:
                              </span>
                              {conflict.candidates.map((cand) => (
                                <button
                                  key={cand.id}
                                  type="button"
                                  onClick={() =>
                                    void onPatchFact(cand.id, cand.value, true)
                                  }
                                  className="px-2.5 py-1 rounded-lg bg-white border border-amber-300 text-amber-900 hover:border-indigo-500 hover:text-indigo-700 font-medium transition"
                                >
                                  {cand.value}{" "}
                                  <span className="text-slate-400">
                                    ({cand.source.file})
                                  </span>
                                </button>
                              ))}
                            </div>
                          </td>
                        </tr>
                      )}
                    </React.Fragment>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        <aside className="md:col-span-4 bg-white rounded-xl border border-slate-200 p-5 shadow-sm sticky top-36">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-900 mb-3">
            <Eye className="w-4 h-4 text-indigo-600" />
            Source Inspector
          </div>
          {!selectedFact ? (
            <p className="text-xs text-slate-500 leading-relaxed">
              Select any fact row on the left to view the original document crop or cell reference.
            </p>
          ) : (
            <div className="space-y-3">
              <div className="text-xs text-slate-600 bg-slate-50 rounded-lg p-3 border border-slate-100">
                <div className="font-semibold text-slate-800">
                  {selectedFact.source.file}
                </div>
                {selectedFact.source.cell && (
                  <div className="mt-1 text-indigo-700 font-mono">
                    Cell: {selectedFact.source.sheet}!{selectedFact.source.cell}
                  </div>
                )}
                <div className="mt-1 text-slate-500">
                  Snippet: &ldquo;{selectedFact.source.snippet}&rdquo;
                </div>
              </div>
              {selectedFact.source.page &&
                !selectedFact.source.cell &&
                /\.(pdf|png|jpe?g|bmp|tiff?|webp)$/i.test(selectedFact.source.file) &&
                !cropError && (
                  <img
                    src={sourceCropUrl(
                      sessionId,
                      selectedFact.source.file,
                      selectedFact.source.page,
                      selectedFact.source.bbox
                    )}
                    alt={`Source crop for ${selectedFact.label_in_doc}`}
                    onError={() => setCropError(true)}
                    className="w-full rounded-lg border border-slate-200 bg-slate-50 object-contain max-h-72"
                  />
                )}
              {cropError && (
                <p className="text-xs text-slate-500">
                  Visual source crop unavailable for this fact.
                </p>
              )}
            </div>
          )}
        </aside>
      </div>

      <div className="flex justify-end">
        <button
          type="button"
          onClick={onContinue}
          className="px-5 py-2.5 rounded-xl bg-indigo-600 text-white text-sm font-medium hover:bg-indigo-700 transition"
        >
          Continue to target form
        </button>
      </div>
    </section>
  );
};
