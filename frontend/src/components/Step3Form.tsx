import React, { useRef, useState } from "react";
import { AlertTriangle, FileUp, Loader2 } from "lucide-react";
import type { FieldKind, FormField, FormFieldsResponse } from "../types";

interface Props {
  sessionId: string;
  formInfo: FormFieldsResponse | null;
  analyzing: boolean;
  mappingBusy: boolean;
  onUploadForm: (file: File) => Promise<void>;
  onPatchField: (
    fieldId: string,
    patch: Partial<Pick<FormField, "label" | "kind" | "semantic_type" | "skip">>
  ) => Promise<void>;
  onNextMapAndFill: () => Promise<void>;
}

const ACCEPTED_FORM = ".pdf,.doc,.docx,.xls,.xlsx,.xlsm,.png,.jpg,.jpeg";
const FIELD_KINDS: FieldKind[] = [
  "text",
  "date",
  "checkbox",
  "radio",
  "dropdown",
  "comb",
  "signature",
  "table_cell",
  "textarea",
];

export const Step3Form: React.FC<Props> = ({
  sessionId,
  formInfo,
  analyzing,
  mappingBusy,
  onUploadForm,
  onPatchField,
  onNextMapAndFill,
}) => {
  const inputRef = useRef<HTMLInputElement>(null);
  const [page, setPage] = useState(1);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [selectedSheet, setSelectedSheet] = useState<string>("__all__");
  const [dragging, setDragging] = useState(false);
  const [previewNonce, setPreviewNonce] = useState(0);

  const fields = formInfo?.fields ?? [];
  const sheetNames = Array.from(
    new Set(
      fields
        .map((f) => (typeof f.location?.sheet === "string" ? f.location.sheet : ""))
        .filter(Boolean)
    )
  );
  const visibleFields =
    selectedSheet === "__all__"
      ? fields
      : fields.filter((f) => f.location?.sheet === selectedSheet);
  const selectedField =
    visibleFields.find((f) => f.id === selectedId) ?? visibleFields[0] ?? null;

  const handleFile = async (f: File | undefined) => {
    if (!f) return;
    setPage(1);
    setSelectedSheet("__all__");
    await onUploadForm(f);
    setPreviewNonce((n) => n + 1);
  };

  return (
    <section className="space-y-6">
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          void handleFile(e.dataTransfer.files?.[0]);
        }}
        className={`bg-white rounded-xl border-2 p-6 shadow-sm flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 transition ${
          dragging ? "border-indigo-500 bg-indigo-50/40" : "border-slate-200 border"
        }`}
      >
        <div>
          <h2 className="text-lg font-semibold text-slate-900">
            Upload blank target form
          </h2>
          <p className="text-sm text-slate-500 mt-0.5">
            Drag & drop or choose one blank PDF, DOC/DOCX, XLS/XLSX/XLSM, or image form.
          </p>
        </div>
        <div>
          <input
            ref={inputRef}
            type="file"
            accept={ACCEPTED_FORM}
            className="hidden"
            onChange={(e) => {
              void handleFile(e.target.files?.[0]);
              e.target.value = "";
            }}
          />
          <button
            type="button"
            disabled={analyzing}
            onClick={() => inputRef.current?.click()}
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-indigo-600 text-white text-sm font-medium hover:bg-indigo-700 disabled:opacity-50 transition"
          >
            {analyzing ? (
              <Loader2 className="w-4 h-4 animate-spin" />
            ) : (
              <FileUp className="w-4 h-4" />
            )}
            {formInfo ? "Replace form" : "Choose blank form"}
          </button>
        </div>
      </div>

      {formInfo?.protected_sheets && formInfo.protected_sheets.length > 0 && (
        <div className="bg-amber-50 border border-amber-200 rounded-xl p-4 text-sm text-amber-900 flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0" />
          Protected sheet(s) detected: {formInfo.protected_sheets.join(", ")}. Unprotect before filling.
        </div>
      )}

      {analyzing && (
        <div className="bg-white rounded-xl border border-slate-200 p-8 animate-pulse space-y-4">
          <div className="h-5 bg-slate-200 rounded w-1/4" />
          <div className="h-64 bg-slate-100 rounded-xl" />
        </div>
      )}

      {formInfo && !analyzing && (
        <div className="grid grid-cols-1 md:grid-cols-12 gap-6 items-start">
          <div className="md:col-span-7 bg-white rounded-xl border border-slate-200 p-4 shadow-sm">
            <div className="flex items-center justify-between mb-3">
              <span className="text-sm font-semibold text-slate-900">
                {formInfo.filename} ({fields.length} fields)
              </span>
              {formInfo.page_count > 1 && (
                <div className="flex items-center gap-2 text-xs">
                  <button
                    type="button"
                    disabled={page <= 1}
                    onClick={() => setPage((p) => Math.max(1, p - 1))}
                    className="px-2.5 py-1 rounded-lg border border-slate-200 disabled:opacity-40"
                  >
                    Prev
                  </button>
                  <span className="text-slate-600">
                    Page {page} / {formInfo.page_count}
                  </span>
                  <button
                    type="button"
                    disabled={page >= formInfo.page_count}
                    onClick={() => setPage((p) => Math.min(formInfo.page_count, p + 1))}
                    className="px-2.5 py-1 rounded-lg border border-slate-200 disabled:opacity-40"
                  >
                    Next
                  </button>
                </div>
              )}
            </div>
            <img
              src={`/api/sessions/${sessionId}/form/preview/${page}?v=${previewNonce}`}
              alt={`Blank form preview page ${page}`}
              className="w-full rounded-lg border border-slate-200 bg-slate-50 object-contain"
            />
          </div>

          <div className="md:col-span-5 space-y-4">
            {sheetNames.length > 1 && (
              <div className="bg-white rounded-xl border border-slate-200 p-3 shadow-sm space-y-2">
                <div className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Excel sheets
                </div>
                <div className="flex flex-wrap gap-1.5">
                  <button
                    type="button"
                    onClick={() => setSelectedSheet("__all__")}
                    className={`px-2.5 py-1 rounded-lg text-xs font-medium transition ${
                      selectedSheet === "__all__"
                        ? "bg-indigo-600 text-white"
                        : "bg-slate-100 text-slate-700 hover:bg-slate-200"
                    }`}
                  >
                    All sheets ({fields.length})
                  </button>
                  {sheetNames.map((sname) => (
                    <button
                      key={sname}
                      type="button"
                      onClick={() => setSelectedSheet(sname)}
                      className={`px-2.5 py-1 rounded-lg text-xs font-medium transition ${
                        selectedSheet === sname
                          ? "bg-indigo-600 text-white"
                          : "bg-slate-100 text-slate-700 hover:bg-slate-200"
                      }`}
                    >
                      {sname}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {selectedField && (
              <div className="bg-white rounded-xl border border-indigo-200 p-4 shadow-sm space-y-3">
                <div className="text-xs font-semibold uppercase tracking-wider text-indigo-600">
                  Selected field: {selectedField.id}
                </div>
                <label className="block text-xs font-medium text-slate-700">
                  Label
                  <input
                    type="text"
                    value={selectedField.label}
                    onChange={(e) =>
                      void onPatchField(selectedField.id, { label: e.target.value })
                    }
                    className="mt-1 w-full px-3 py-1.5 text-sm border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-indigo-500"
                  />
                </label>
                <div className="grid grid-cols-2 gap-3">
                  <label className="block text-xs font-medium text-slate-700">
                    Type
                    <select
                      value={selectedField.kind}
                      onChange={(e) =>
                        void onPatchField(selectedField.id, {
                          kind: e.target.value as FieldKind,
                        })
                      }
                      className="mt-1 w-full px-2.5 py-1.5 text-sm border border-slate-300 rounded-lg"
                    >
                      {FIELD_KINDS.map((k) => (
                        <option key={k} value={k}>
                          {k}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="flex items-center gap-2 text-xs font-medium text-slate-700 pt-5">
                    <input
                      type="checkbox"
                      checked={selectedField.skip}
                      onChange={(e) =>
                        void onPatchField(selectedField.id, { skip: e.target.checked })
                      }
                      className="rounded border-slate-300 text-indigo-600"
                    />
                    Skip field
                  </label>
                </div>
              </div>
            )}

            <div className="bg-white rounded-xl border border-slate-200 shadow-sm max-h-[420px] overflow-y-auto divide-y divide-slate-100">
              {visibleFields.map((fld) => {
                const active = selectedField?.id === fld.id;
                return (
                  <button
                    key={fld.id}
                    type="button"
                    onClick={() => setSelectedId(fld.id)}
                    className={`w-full text-left px-4 py-3 flex items-center justify-between gap-2 transition ${
                      active ? "bg-indigo-50" : "hover:bg-slate-50"
                    }`}
                  >
                    <div className="min-w-0">
                      <div className="text-sm font-medium text-slate-900 truncate">
                        {fld.label}
                      </div>
                      <div className="text-xs text-slate-500 truncate">
                        {fld.semantic_type} · {fld.kind}
                      </div>
                    </div>
                    {fld.skip && (
                      <span className="px-2 py-0.5 rounded-full text-xs bg-slate-100 text-slate-600">
                        skip
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      )}

      <div className="flex justify-end">
        <button
          type="button"
          disabled={!formInfo || analyzing || mappingBusy}
          onClick={() => void onNextMapAndFill()}
          className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-indigo-600 text-white text-sm font-medium hover:bg-indigo-700 disabled:opacity-50 transition"
        >
          {mappingBusy && <Loader2 className="w-4 h-4 animate-spin" />}
          {mappingBusy ? "Mapping & filling..." : "Auto-fill form"}
        </button>
      </div>
    </section>
  );
};
