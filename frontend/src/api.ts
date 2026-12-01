import type {
  FillResponse,
  FormField,
  FormFieldsResponse,
  MappingsResponse,
  Profile,
  ProgressEvent,
  SourceItemSummary,
} from "./types";

async function parseError(res: Response): Promise<string> {
  try {
    const data = await res.json();
    if (typeof data?.detail === "string") return data.detail;
  } catch {
    // ignore json parse failure
  }
  return `Request failed (${res.status})`;
}

export async function createSession(): Promise<string> {
  const res = await fetch("/api/sessions", { method: "POST" });
  if (!res.ok) throw new Error(await parseError(res));
  const data = (await res.json()) as { session_id: string };
  return data.session_id;
}

export async function uploadSources(
  sessionId: string,
  files: File[]
): Promise<SourceItemSummary[]> {
  const fd = new FormData();
  for (const file of files) fd.append("files", file);
  const res = await fetch(`/api/sessions/${sessionId}/sources`, {
    method: "POST",
    body: fd,
  });
  if (!res.ok) throw new Error(await parseError(res));
  const data = (await res.json()) as { sources: SourceItemSummary[] };
  return data.sources;
}

export async function extractFacts(sessionId: string): Promise<Profile[]> {
  const res = await fetch(`/api/sessions/${sessionId}/extract`, {
    method: "POST",
  });
  if (!res.ok) throw new Error(await parseError(res));
  const data = (await res.json()) as { profiles: Profile[] };
  return data.profiles;
}

export async function patchFact(
  sessionId: string,
  factId: string,
  value: string,
  resolveConflict = true
): Promise<Profile[]> {
  const res = await fetch(`/api/sessions/${sessionId}/profile/facts/${factId}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ value, resolve_conflict: resolveConflict }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  const data = (await res.json()) as { profiles: Profile[] };
  return data.profiles;
}

export async function uploadForm(
  sessionId: string,
  file: File
): Promise<FormFieldsResponse> {
  const fd = new FormData();
  fd.append("file", file);
  const res = await fetch(`/api/sessions/${sessionId}/form`, {
    method: "POST",
    body: fd,
  });
  if (!res.ok) throw new Error(await parseError(res));
  return (await res.json()) as FormFieldsResponse;
}

export async function patchFormField(
  sessionId: string,
  fieldId: string,
  patch: Partial<Pick<FormField, "label" | "kind" | "semantic_type" | "skip" | "skip_reason">>
): Promise<FormFieldsResponse> {
  const res = await fetch(`/api/sessions/${sessionId}/form/fields/${fieldId}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return (await res.json()) as FormFieldsResponse;
}

export async function mapAndFill(
  sessionId: string,
  profileId?: string
): Promise<{ mapping: MappingsResponse; fill: FillResponse }> {
  const mapRes = await fetch(`/api/sessions/${sessionId}/map`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(profileId ? { profile_id: profileId } : {}),
  });
  if (!mapRes.ok) throw new Error(await parseError(mapRes));
  const mapping = (await mapRes.json()) as MappingsResponse;

  const fillRes = await fetch(`/api/sessions/${sessionId}/fill`, {
    method: "POST",
  });
  if (!fillRes.ok) throw new Error(await parseError(fillRes));
  const fill = (await fillRes.json()) as FillResponse;
  return { mapping, fill };
}

export async function patchMapping(
  sessionId: string,
  fieldId: string,
  patch: { value?: string | null; source_fact_id?: string | null; semantic_type?: string | null }
): Promise<{ mapping: MappingsResponse; fill: FillResponse }> {
  const res = await fetch(`/api/sessions/${sessionId}/mappings/${fieldId}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
  if (!res.ok) throw new Error(await parseError(res));
  const mapping = (await res.json()) as MappingsResponse;

  const fillRes = await fetch(`/api/sessions/${sessionId}/fill`, {
    method: "POST",
  });
  if (!fillRes.ok) throw new Error(await parseError(fillRes));
  const fill = (await fillRes.json()) as FillResponse;
  return { mapping, fill };
}

export function sourceCropUrl(
  sessionId: string,
  file: string,
  page: number | null,
  bbox: [number, number, number, number] | null
): string {
  const params = new URLSearchParams({ file, page: String(page ?? 1) });
  if (bbox) {
    params.set("x0", String(bbox[0]));
    params.set("y0", String(bbox[1]));
    params.set("x1", String(bbox[2]));
    params.set("y1", String(bbox[3]));
  }
  return `/api/sessions/${sessionId}/source-crop?${params.toString()}`;
}

export function subscribeEvents(
  sessionId: string,
  onEvent: (ev: ProgressEvent) => void
): () => void {
  const es = new EventSource(`/api/sessions/${sessionId}/events`);
  es.onmessage = (msg) => {
    try {
      const parsed = JSON.parse(msg.data) as ProgressEvent;
      onEvent(parsed);
    } catch {
      // ignore keep-alive or malformed event
    }
  };
  return () => es.close();
}
