export interface SourceRef {
  file: string;
  page: number | null;
  bbox: [number, number, number, number] | null;
  sheet: string | null;
  cell: string | null;
  snippet: string;
}

export interface Fact {
  id: string;
  label_in_doc: string;
  value: string;
  semantic_type: string;
  data_type: "string" | "date" | "number" | "bool";
  confidence: number;
  source: SourceRef;
}

export interface FactConflict {
  semantic_type: string;
  conflict: boolean;
  selected_fact_id: string | null;
  candidates: Fact[];
}

export interface Profile {
  id: string;
  name: string;
  facts: Fact[];
  conflicts: FactConflict[];
}

export interface SourceItemSummary {
  filename: string;
  file_type: string;
  page_count: number;
  status: "reading" | "ready" | "error" | string;
  layout_text: string;
  error?: string | null;
}

export type FieldKind =
  | "text"
  | "date"
  | "checkbox"
  | "radio"
  | "dropdown"
  | "comb"
  | "signature"
  | "table_cell"
  | "textarea";

export interface FormField {
  id: string;
  label: string;
  semantic_type: string;
  kind: FieldKind;
  options: string[] | null;
  format: string | null;
  max_len: number | null;
  section: string | null;
  skip: boolean;
  skip_reason: string | null;
  location: Record<string, unknown>;
}

export type MappingStatus = "auto" | "review" | "empty" | "skipped";

export interface Mapping {
  field_id: string;
  value: string | null;
  source_fact_ids: string[];
  confidence: number;
  status: MappingStatus;
  reason: string | null;
}

export interface FormFieldsResponse {
  session_id: string;
  filename: string;
  file_type: string;
  page_count: number;
  fields: FormField[];
  protected_sheets: string[];
}

export interface MappingsResponse {
  session_id: string;
  profile_id: string;
  mappings: Mapping[];
}

export interface FillResponse {
  session_id: string;
  filename: string;
  download_url: string;
  preview_pages: number;
}

export interface ProgressEvent {
  stage: string;
  message: string;
  progress: number;
  status: string;
}
