from __future__ import annotations

import os
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Protocol

import cv2
import fitz
import numpy as np
from PIL import Image, ImageOps

from app.readers.common import OCRLine, OCRTable, PageContent, build_layout_text

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"}
_OCR_ENGINE: Any = None
_STRUCTURE_ENGINE: Any = None


class OCREngineProtocol(Protocol):
    """Protocol for injectable OCR engines in production or tests."""

    def predict(self, img: Any) -> list[Any]: ...


class _HTMLTableParser(HTMLParser):
    """Minimal HTML table parser for PP-Structure HTML table results."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self._in_row = False
        self._in_cell = False
        self._current_row: list[str] = []
        self._current_cell: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_l = tag.lower()
        if tag_l == "tr":
            self._in_row = True
            self._current_row = []
        elif tag_l in {"td", "th"} and self._in_row:
            self._in_cell = True
            self._current_cell = []

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._current_cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if tag_l in {"td", "th"} and self._in_cell:
            self._current_row.append("".join(self._current_cell).strip())
            self._in_cell = False
        elif tag_l == "tr" and self._in_row:
            if any(self._current_row):
                self.rows.append(self._current_row)
            self._in_row = False


def _parse_html_table(html_str: str) -> list[list[str]]:
    parser = _HTMLTableParser()
    parser.feed(html_str)
    return parser.rows


def _configure_paddle_env() -> None:
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    os.environ.setdefault("FLAGS_use_onednn", "0")
    try:
        from paddlex.inference.models.runners.paddle_static import runner

        if not getattr(runner.PaddleStaticRunner._create, "_autofill_patched", False):
            orig_create = runner.PaddleStaticRunner._create

            def _patched_create(self: Any) -> Any:
                self._config["enable_new_ir"] = False
                self._config["run_mode"] = "cpu"
                return orig_create(self)

            _patched_create._autofill_patched = True  # type: ignore[attr-defined]
            runner.PaddleStaticRunner._create = _patched_create
    except Exception:
        pass


def get_ocr_engine() -> Any:
    """Lazily initialize PaddleOCR text recognition engine."""
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        _configure_paddle_env()
        from paddleocr import PaddleOCR

        _OCR_ENGINE = PaddleOCR(
            use_doc_unwarping=False,
            use_doc_orientation_classify=False,
            use_textline_orientation=True,
            lang="en",
        )
    return _OCR_ENGINE


def get_structure_engine() -> Any | None:
    """Lazily initialize PaddleOCR PPStructureV3 if available."""
    global _STRUCTURE_ENGINE
    if _STRUCTURE_ENGINE is None:
        _configure_paddle_env()
        try:
            from paddleocr import PPStructureV3

            _STRUCTURE_ENGINE = PPStructureV3(
                use_doc_unwarping=False,
                use_doc_orientation_classify=False,
                use_table_recognition=True,
                use_formula_recognition=False,
                use_chart_recognition=False,
            )
        except Exception:
            _STRUCTURE_ENGINE = False
    return None if _STRUCTURE_ENGINE is False else _STRUCTURE_ENGINE


def estimate_skew_angle(gray: np.ndarray) -> float:
    """Estimate small document skew angle (degrees) via Hough lines / minAreaRect."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=80, minLineLength=60, maxLineGap=10)
    angles: list[float] = []
    if lines is not None:
        for line in lines[:, 0]:
            x1, y1, x2, y2 = line
            dx = float(x2 - x1)
            dy = float(y2 - y1)
            if abs(dx) < 1e-3:
                continue
            angle = float(np.degrees(np.arctan2(dy, dx)))
            if -15.0 <= angle <= 15.0:
                angles.append(angle)
    if angles:
        return float(np.median(angles))

    # Fallback: minAreaRect on inverted binary foreground pixels
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) < 50:
        return 0.0
    rect = cv2.minAreaRect(coords[:, ::-1].astype(np.float32))
    angle = float(rect[-1])
    if angle < -45.0:
        angle = 90.0 + angle
    elif angle > 45.0:
        angle = angle - 90.0
    return angle if -15.0 <= angle <= 15.0 else 0.0


def preprocess_image_for_ocr(rgb_image: np.ndarray) -> np.ndarray:
    """Preprocess image: grayscale -> deskew (Hough/minAreaRect) -> denoise -> 3-channel RGB."""
    if rgb_image.ndim == 2:
        gray = rgb_image
    else:
        gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)

    angle = estimate_skew_angle(gray)
    if abs(angle) >= 0.4:
        h, w = gray.shape[:2]
        center = (w / 2.0, h / 2.0)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        gray = cv2.warpAffine(
            gray,
            matrix,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )

    denoised = cv2.fastNlMeansDenoising(gray, None, h=8, templateWindowSize=7, searchWindowSize=21)
    return cv2.cvtColor(denoised, cv2.COLOR_GRAY2RGB)


def load_image_rgb(image_path: Path, max_dim: int = 2600) -> np.ndarray:
    """Load an image with EXIF orientation fix and optional max dimension scaling."""
    pil_img = Image.open(image_path)
    pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
    largest = max(pil_img.size)
    if largest > max_dim:
        scale = max_dim / float(largest)
        pil_img = pil_img.resize(
            (max(1, int(pil_img.size[0] * scale)), max(1, int(pil_img.size[1] * scale))),
            Image.Resampling.LANCZOS,
        )
    return np.array(pil_img)


def _poly_to_bbox(poly: Any) -> list[float] | None:
    if poly is None:
        return None
    arr = np.asarray(poly, dtype=float)
    if arr.shape == (4,):
        return [round(float(c), 2) for c in arr]
    if arr.ndim == 2 and arr.shape[0] >= 2 and arr.shape[1] >= 2:
        return [
            round(float(np.min(arr[:, 0])), 2),
            round(float(np.min(arr[:, 1])), 2),
            round(float(np.max(arr[:, 0])), 2),
            round(float(np.max(arr[:, 1])), 2),
        ]
    return None


def parse_ocr_predictions(
    results: Any,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> tuple[list[OCRLine], list[OCRTable]]:
    """Parse PaddleOCR / PPStructureV3 predictions into OCRLine and OCRTable objects."""
    lines: list[OCRLine] = []
    tables: list[OCRTable] = []
    if not results:
        return lines, tables

    for res in results:
        # Handle PPStructureV3 table results if present
        table_res_list = []
        if isinstance(res, dict):
            table_res_list = res.get("table_res_list") or []
        elif hasattr(res, "table_res_list"):
            table_res_list = getattr(res, "table_res_list") or []

        for tbl in table_res_list:
            html_str = tbl.get("pred_html", "") if isinstance(tbl, dict) else getattr(tbl, "pred_html", "")
            tbl_bbox = tbl.get("bbox") if isinstance(tbl, dict) else getattr(tbl, "bbox", None)
            cells = _parse_html_table(str(html_str)) if html_str else []
            if cells:
                scaled_tbox = None
                parsed_tbox = _poly_to_bbox(tbl_bbox)
                if parsed_tbox is not None:
                    scaled_tbox = [
                        round(parsed_tbox[0] * scale_x, 2),
                        round(parsed_tbox[1] * scale_y, 2),
                        round(parsed_tbox[2] * scale_x, 2),
                        round(parsed_tbox[3] * scale_y, 2),
                    ]
                tables.append(OCRTable(bbox=scaled_tbox, cells=cells))

        # Handle standard PaddleOCR text lines
        rec_texts: list[str] = []
        rec_scores: list[float] = []
        raw_boxes: list[Any] = []

        if isinstance(res, dict) or (hasattr(res, "rec_texts") and hasattr(res, "rec_scores")):
            getter = res.get if isinstance(res, dict) else lambda k, d=None: getattr(res, k, d)
            rec_texts = [str(t) for t in (getter("rec_texts", []) or [])]
            rec_scores = [float(s) for s in (getter("rec_scores", []) or [])]
            boxes = getter("rec_boxes", None)
            if boxes is None or len(boxes) == 0:
                boxes = getter("dt_polys", []) or []
            raw_boxes = list(boxes)
        elif isinstance(res, list):
            for item in res:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    txt_score = item[1]
                    if isinstance(txt_score, (list, tuple)) and len(txt_score) >= 2:
                        rec_texts.append(str(txt_score[0]))
                        rec_scores.append(float(txt_score[1]))
                        raw_boxes.append(item[0])

        for idx, txt in enumerate(rec_texts):
            cleaned = txt.strip()
            if not cleaned:
                continue
            conf = rec_scores[idx] if idx < len(rec_scores) else 0.85
            bbox = _poly_to_bbox(raw_boxes[idx]) if idx < len(raw_boxes) else None
            if bbox is None:
                bbox = [0.0, float(idx * 20), 100.0, float(idx * 20 + 14)]
            scaled = [
                round(bbox[0] * scale_x, 2),
                round(bbox[1] * scale_y, 2),
                round(bbox[2] * scale_x, 2),
                round(bbox[3] * scale_y, 2),
            ]
            lines.append(OCRLine(text=cleaned, bbox=scaled, conf=max(0.0, min(1.0, conf))))

    return lines, tables


def _extract_native_lines_and_tables(page: fitz.Page) -> tuple[list[OCRLine], list[OCRTable]]:
    """Extract word-grouped lines and vector tables from a native PDF page."""
    words = page.get_text("words")  # (x0, y0, x1, y1, word, block_no, line_no, word_no)
    grouped: dict[tuple[int, int], list[tuple[float, float, float, float, str]]] = {}
    for w in words:
        x0, y0, x1, y1, txt, block_no, line_no, _ = w
        if str(txt).strip():
            grouped.setdefault((int(block_no), int(line_no)), []).append(
                (float(x0), float(y0), float(x1), float(y1), str(txt))
            )

    lines: list[OCRLine] = []
    for _, word_items in grouped.items():
        word_items.sort(key=lambda item: item[0])
        text = " ".join(item[4] for item in word_items).strip()
        if not text:
            continue
        bbox = [
            round(min(item[0] for item in word_items), 2),
            round(min(item[1] for item in word_items), 2),
            round(max(item[2] for item in word_items), 2),
            round(max(item[3] for item in word_items), 2),
        ]
        lines.append(OCRLine(text=text, bbox=bbox, conf=1.0))

    tables: list[OCRTable] = []
    try:
        finder = page.find_tables()
        for tbl in finder.tables:
            extracted = tbl.extract() or []
            cleaned_rows = [
                [re.sub(r"\s+", " ", str(c or "")).strip() for c in row]
                for row in extracted
                if any(str(c or "").strip() for c in row)
            ]
            if cleaned_rows:
                tables.append(
                    OCRTable(
                        bbox=[round(float(c), 2) for c in tbl.bbox],
                        cells=cleaned_rows,
                    )
                )
    except Exception:
        pass

    return lines, tables


def _run_ocr_pipeline(
    rgb_img: np.ndarray,
    ocr_engine: OCREngineProtocol | None,
    structure_engine: Any | None,
    scale_x: float,
    scale_y: float,
) -> tuple[list[OCRLine], list[OCRTable]]:
    processed = preprocess_image_for_ocr(rgb_img)

    # Prefer injected ocr_engine when supplied (e.g. unit tests)
    if ocr_engine is not None:
        raw = ocr_engine.predict(processed)
        return parse_ocr_predictions(raw, scale_x=scale_x, scale_y=scale_y)

    lines: list[OCRLine] = []
    tables: list[OCRTable] = []

    if structure_engine is not None:
        try:
            struct_res = structure_engine.predict(processed)
            s_lines, s_tables = parse_ocr_predictions(struct_res, scale_x=scale_x, scale_y=scale_y)
            lines.extend(s_lines)
            tables.extend(s_tables)
        except Exception:
            pass

    if not lines:
        engine = get_ocr_engine()
        raw = engine.predict(processed)
        o_lines, o_tables = parse_ocr_predictions(raw, scale_x=scale_x, scale_y=scale_y)
        lines.extend(o_lines)
        if not tables:
            tables.extend(o_tables)

    return lines, tables


def read_pdf(
    path: Path,
    render_dir: Path | None = None,
    ocr_engine: OCREngineProtocol | None = None,
    structure_engine: Any | None = None,
    dpi: int = 300,
    use_structure: bool = False,
) -> list[PageContent]:
    """Read a PDF or single image (PNG/JPG) into a list of PageContent objects."""
    if not path.is_file():
        raise FileNotFoundError(f"Source file not found: {path}")

    ext = path.suffix.lower()
    if ext in IMAGE_EXTENSIONS:
        rgb = load_image_rgb(path)
        s_engine = structure_engine or (get_structure_engine() if use_structure and ocr_engine is None else None)
        lines, tables = _run_ocr_pipeline(rgb, ocr_engine, s_engine, scale_x=1.0, scale_y=1.0)
        return [
            PageContent(
                page_no=1,
                image_path=str(path),
                lines=lines,
                tables=tables,
                layout_text=build_layout_text(lines, tables),
            )
        ]

    if ext != ".pdf":
        raise ValueError(f"Unsupported file extension for pdf_ocr: {ext}")

    pages: list[PageContent] = []
    ocr_matrix = fitz.Matrix(dpi / 72.0, dpi / 72.0)
    preview_matrix = fitz.Matrix(150.0 / 72.0, 150.0 / 72.0)

    if render_dir is not None:
        render_dir.mkdir(parents=True, exist_ok=True)

    with fitz.open(path) as doc:
        if doc.is_encrypted or doc.needs_pass:
            raise ValueError("PDF is password-protected; please unlock it before uploading.")
        for page_no, page in enumerate(doc, start=1):
            raw_text = page.get_text("text").strip()
            non_ws_len = len(re.sub(r"\s+", "", raw_text))
            image_path_str: str | None = None

            if non_ws_len > 50:
                if render_dir is not None:
                    pix = page.get_pixmap(matrix=preview_matrix, alpha=False)
                    img_file = render_dir / f"{path.stem}_page_{page_no}.png"
                    pix.save(str(img_file))
                    image_path_str = str(img_file)
                lines, tables = _extract_native_lines_and_tables(page)
            else:
                pix = page.get_pixmap(matrix=ocr_matrix, alpha=False)
                if render_dir is not None:
                    img_file = render_dir / f"{path.stem}_page_{page_no}.png"
                    pix.save(str(img_file))
                    image_path_str = str(img_file)
                rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
                scale_x = page.rect.width / float(pix.width)
                scale_y = page.rect.height / float(pix.height)
                s_engine = structure_engine or (
                    get_structure_engine() if use_structure and ocr_engine is None else None
                )
                lines, tables = _run_ocr_pipeline(rgb, ocr_engine, s_engine, scale_x=scale_x, scale_y=scale_y)

            pages.append(
                PageContent(
                    page_no=page_no,
                    image_path=image_path_str,
                    lines=lines,
                    tables=tables,
                    layout_text=build_layout_text(lines, tables),
                )
            )
    return pages
