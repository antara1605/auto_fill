import React from "react";
import { Check } from "lucide-react";

const STEPS = [
  { id: 1, title: "Sources" },
  { id: 2, title: "Review data" },
  { id: 3, title: "Form" },
  { id: 4, title: "Fill & review" },
] as const;

interface Props {
  sessionId: string;
  currentStep: number;
  maxReachedStep: number;
  onSelectStep: (step: number) => void;
  onResetSession: () => void;
}

export const StepperHeader: React.FC<Props> = ({
  sessionId,
  currentStep,
  maxReachedStep,
  onSelectStep,
  onResetSession,
}) => {
  const progressPct = ((currentStep - 1) / (STEPS.length - 1)) * 100;

  return (
    <header className="bg-white border-b border-slate-200 sticky top-0 z-20">
      <div className="max-w-6xl mx-auto px-6 py-4 flex flex-col gap-4">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 rounded-lg bg-indigo-600 text-white font-semibold flex items-center justify-center text-sm">
              AF
            </div>
            <div>
              <h1 className="text-base font-semibold text-slate-900 leading-tight">
                AutoFill
              </h1>
              <p className="text-xs text-slate-500">
                Fill any PDF, Word, or Excel form from your documents
              </p>
            </div>
          </div>
          <div className="flex items-center gap-3">
            {sessionId && (
              <span className="text-xs font-mono text-slate-400 hidden sm:inline">
                #{sessionId}
              </span>
            )}
            <button
              type="button"
              onClick={onResetSession}
              className="text-xs font-medium text-slate-600 hover:text-indigo-600 px-3 py-1.5 rounded-lg border border-slate-200 hover:border-indigo-200 transition"
            >
              New session
            </button>
          </div>
        </div>

        <nav aria-label="Workflow steps" className="relative">
          <div className="h-1 bg-slate-100 rounded-full overflow-hidden mb-3">
            <div
              className="h-full bg-indigo-600 transition-all duration-300"
              style={{ width: `${progressPct}%` }}
            />
          </div>
          <ol className="grid grid-cols-4 gap-2">
            {STEPS.map((step) => {
              const isActive = step.id === currentStep;
              const isDone = step.id < currentStep;
              const isEnabled = step.id <= maxReachedStep;
              return (
                <li key={step.id}>
                  <button
                    type="button"
                    disabled={!isEnabled}
                    onClick={() => isEnabled && onSelectStep(step.id)}
                    className={`w-full flex items-center gap-2 px-3 py-2 rounded-xl text-left text-sm transition ${
                      isActive
                        ? "bg-indigo-50 text-indigo-700 font-semibold"
                        : isDone
                        ? "text-slate-700 hover:bg-slate-50 font-medium"
                        : isEnabled
                        ? "text-slate-600 hover:bg-slate-50"
                        : "text-slate-400 cursor-not-allowed"
                    }`}
                  >
                    <span
                      className={`w-6 h-6 rounded-full text-xs flex items-center justify-center shrink-0 ${
                        isDone
                          ? "bg-indigo-600 text-white"
                          : isActive
                          ? "bg-indigo-600 text-white"
                          : "bg-slate-200 text-slate-600"
                      }`}
                    >
                      {isDone ? <Check className="w-3.5 h-3.5" /> : step.id}
                    </span>
                    <span className="truncate">{step.title}</span>
                  </button>
                </li>
              );
            })}
          </ol>
        </nav>
      </div>
    </header>
  );
};
