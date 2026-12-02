import React, { useCallback, useEffect, useRef, useState } from "react";
import { AlertCircle, Info, X } from "lucide-react";
import {
  createSession,
  extractFacts,
  mapAndFill,
  patchFact,
  patchFormField,
  patchMapping,
  subscribeEvents,
  uploadForm,
  uploadSources,
} from "./api";
import { Step1Sources } from "./components/Step1Sources";
import { Step2ReviewData } from "./components/Step2ReviewData";
import { Step3Form } from "./components/Step3Form";
import { Step4FillReview } from "./components/Step4FillReview";
import { StepperHeader } from "./components/StepperHeader";
import type {
  FillResponse,
  FormField,
  FormFieldsResponse,
  Mapping,
  Profile,
  ProgressEvent,
  SourceItemSummary,
} from "./types";

export function App() {
  const [sessionId, setSessionId] = useState<string>("");
  const [step, setStep] = useState<number>(1);
  const [maxStep, setMaxStep] = useState<number>(1);

  const [sources, setSources] = useState<SourceItemSummary[]>([]);
  const [profiles, setProfiles] = useState<Profile[]>([]);
  const [selectedProfileId, setSelectedProfileId] = useState<string>("");
  const [formInfo, setFormInfo] = useState<FormFieldsResponse | null>(null);
  const [mappings, setMappings] = useState<Mapping[]>([]);
  const [fillResult, setFillResult] = useState<FillResponse | null>(null);

  const [busyFlag, setBusyFlag] = useState<string | null>(null);
  const [progressEv, setProgressEv] = useState<ProgressEvent | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [toastMsg, setToastMsg] = useState<string | null>(null);
  const initOnceRef = useRef(false);

  const initSession = useCallback(async (showToast = false) => {
    setSessionId("");
    setErrorMsg(null);
    setToastMsg(null);
    setBusyFlag("new_session");
    setProgressEv(null);
    setSources([]);
    setProfiles([]);
    setSelectedProfileId("");
    setFormInfo(null);
    setMappings([]);
    setFillResult(null);
    setStep(1);
    setMaxStep(1);
    try {
      const sid = await createSession();
      setSessionId(sid);
      if (showToast) {
        setToastMsg(`Started new session (${sid}).`);
      }
    } catch (err) {
      setErrorMsg(
        err instanceof Error
          ? `Could not connect to backend: ${err.message}`
          : "Could not connect to backend API."
      );
    } finally {
      setBusyFlag(null);
    }
  }, []);

  useEffect(() => {
    if (initOnceRef.current) return;
    initOnceRef.current = true;
    void initSession();
  }, [initSession]);

  useEffect(() => {
    if (!sessionId || !busyFlag || busyFlag === "new_session") return;
    return subscribeEvents(sessionId, (ev) => {
      if (ev.stage !== "connected") setProgressEv(ev);
    });
  }, [sessionId, busyFlag]);

  const handleUploadSources = async (files: File[]) => {
    let activeSid = sessionId;
    if (!activeSid) {
      try {
        activeSid = await createSession();
        setSessionId(activeSid);
      } catch (err) {
        setErrorMsg(
          err instanceof Error
            ? `Backend unreachable: ${err.message}`
            : "Backend unreachable."
        );
        return;
      }
    }
    setErrorMsg(null);
    setBusyFlag("upload_sources");
    const placeholders: SourceItemSummary[] = files.map((f) => ({
      filename: f.name,
      file_type: f.name.split(".").pop() || "",
      page_count: 1,
      status: "reading",
      layout_text: "",
    }));
    setSources((prev) => [...prev, ...placeholders]);
    try {
      const updated = await uploadSources(activeSid, files);
      setSources(updated);
      const failed = updated.filter((s) => s.status === "error");
      if (failed.length > 0) {
        setErrorMsg(
          failed.map((f) => `${f.filename}: ${f.error || "Failed to read file"}`).join(" | ")
        );
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Source upload failed.");
      setSources((prev) => prev.filter((s) => s.status !== "reading"));
    } finally {
      setBusyFlag(null);
    }
  };

  const handleExtract = async () => {
    if (!sessionId) return;
    setErrorMsg(null);
    setBusyFlag("extract");
    try {
      const profs = await extractFacts(sessionId);
      setProfiles(profs);
      if (profs.length > 0) setSelectedProfileId(profs[0].id);
      setStep(2);
      setMaxStep((m) => Math.max(m, 2));
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Fact extraction failed.");
    } finally {
      setBusyFlag(null);
    }
  };

  const handlePatchFact = async (
    factId: string,
    value: string,
    resolveConflict = true
  ) => {
    if (!sessionId) return;
    setErrorMsg(null);
    try {
      const profs = await patchFact(sessionId, factId, value, resolveConflict);
      setProfiles(profs);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to update fact.");
    }
  };

  const handleUploadForm = async (file: File) => {
    if (!sessionId) return;
    setErrorMsg(null);
    setBusyFlag("upload_form");
    try {
      const res = await uploadForm(sessionId, file);
      setFormInfo(res);
      setMaxStep((m) => Math.max(m, 3));
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Form analysis failed.");
    } finally {
      setBusyFlag(null);
    }
  };

  const handlePatchField = async (
    fieldId: string,
    patch: Partial<Pick<FormField, "label" | "kind" | "semantic_type" | "skip">>
  ) => {
    if (!sessionId) return;
    setErrorMsg(null);
    try {
      const updated = await patchFormField(sessionId, fieldId, patch);
      setFormInfo(updated);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to update form field.");
    }
  };

  const handleMapAndFill = async () => {
    if (!sessionId) return;
    setErrorMsg(null);
    setBusyFlag("map_fill");
    try {
      const { mapping, fill } = await mapAndFill(
        sessionId,
        selectedProfileId || undefined
      );
      setMappings(mapping.mappings);
      setFillResult(fill);
      setStep(4);
      setMaxStep(4);
      const needsReview = mapping.mappings.filter((m) => m.status === "review").length;
      if (needsReview > 0) {
        setToastMsg(`${needsReview} field(s) flagged for review before download.`);
      } else {
        setToastMsg(null);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Mapping or fill failed.");
    } finally {
      setBusyFlag(null);
    }
  };

  const handlePatchMapping = async (
    fieldId: string,
    patch: { value?: string | null; source_fact_id?: string | null }
  ) => {
    if (!sessionId) return;
    setErrorMsg(null);
    setBusyFlag("patch_map");
    try {
      const { mapping, fill } = await patchMapping(sessionId, fieldId, patch);
      setMappings(mapping.mappings);
      setFillResult(fill);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to update mapping.");
    } finally {
      setBusyFlag(null);
    }
  };

  const activeProfile =
    profiles.find((p) => p.id === selectedProfileId) ?? profiles[0] ?? null;

  return (
    <div className="min-h-screen bg-slate-50 flex flex-col">
      <StepperHeader
        sessionId={sessionId}
        currentStep={step}
        maxReachedStep={maxStep}
        onSelectStep={(s) => setStep(s)}
        onResetSession={() => void initSession(true)}
      />

      <main key={sessionId || "pending"} className="flex-1 max-w-6xl w-full mx-auto px-6 py-8 space-y-6">
        {progressEv && busyFlag && (
          <div className="bg-indigo-50 border border-indigo-200 rounded-xl px-4 py-3 text-sm text-indigo-800 flex items-center justify-between">
            <span>{progressEv.message}</span>
            <span className="text-xs font-semibold">{progressEv.progress}%</span>
          </div>
        )}

        {errorMsg && (
          <div
            role="alert"
            className="bg-red-50 border border-red-200 rounded-xl px-4 py-3 text-sm text-red-800 flex items-center justify-between gap-3"
          >
            <span className="inline-flex items-center gap-2">
              <AlertCircle className="w-4 h-4 shrink-0" />
              {errorMsg}
            </span>
            <button
              type="button"
              aria-label="Dismiss error"
              onClick={() => setErrorMsg(null)}
              className="text-red-500 hover:text-red-700"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        )}

        {toastMsg && (
          <div
            role="status"
            className="bg-amber-50 border border-amber-200 rounded-xl px-4 py-3 text-sm text-amber-900 flex items-center justify-between gap-3"
          >
            <span className="inline-flex items-center gap-2">
              <Info className="w-4 h-4 shrink-0 text-amber-600" />
              {toastMsg}
            </span>
            <button
              type="button"
              aria-label="Dismiss notice"
              onClick={() => setToastMsg(null)}
              className="text-amber-600 hover:text-amber-800"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        )}

        {step === 1 && (
          <Step1Sources
            sources={sources}
            uploading={busyFlag === "upload_sources"}
            extracting={busyFlag === "extract"}
            onUploadFiles={handleUploadSources}
            onNextExtract={handleExtract}
          />
        )}

        {step === 2 && (
          <Step2ReviewData
            sessionId={sessionId}
            profiles={profiles}
            selectedProfileId={selectedProfileId}
            onSelectProfile={setSelectedProfileId}
            onPatchFact={handlePatchFact}
            onContinue={() => {
              setStep(3);
              setMaxStep((m) => Math.max(m, 3));
            }}
          />
        )}

        {step === 3 && (
          <Step3Form
            sessionId={sessionId}
            formInfo={formInfo}
            analyzing={busyFlag === "upload_form"}
            mappingBusy={busyFlag === "map_fill"}
            onUploadForm={handleUploadForm}
            onPatchField={handlePatchField}
            onNextMapAndFill={handleMapAndFill}
          />
        )}

        {step === 4 && (
          <Step4FillReview
            sessionId={sessionId}
            fields={formInfo?.fields ?? []}
            mappings={mappings}
            facts={activeProfile?.facts ?? []}
            fillResult={fillResult}
            saving={busyFlag === "patch_map"}
            onPatchMapping={handlePatchMapping}
          />
        )}
      </main>
    </div>
  );
}

export default App;
