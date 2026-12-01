import fnmatch
import os
import shutil
import subprocess
import tarfile
import warnings
import zipfile

from langchain_core.tools import tool
from pydantic import BaseModel, Field
import pypdfium2 as pdfium

from harness.utils.markitdown_config import shared_markitdown
from harness.utils.workspace import DATA_DIR, HARNESS_ROOT, SHARED_DIR

warnings.filterwarnings("ignore", category=DeprecationWarning)

_markitdown_converter = shared_markitdown

MAX_DOC_CHARS = 12_000
MAX_LISTING_ENTRIES = 200
MAX_LISTING_CHARS = 8_000
_MULTIMEDIA_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".gif",
    ".webp",
    ".bmp",
    ".mp3",
    ".wav",
    ".m4a",
    ".ogg",
)

_ALLOWED_READ_ROOTS = (
    os.path.realpath(DATA_DIR),
    os.path.realpath(SHARED_DIR),
)
_ALLOWED_WRITE_ROOTS = (os.path.realpath(SHARED_DIR),)


def _is_within_root(resolved_path: str, root: str) -> bool:
    return os.path.commonpath([resolved_path, root]) == root


def _resolve_allowed_path(
    raw_path: str,
    *,
    roots: tuple[str, ...] = _ALLOWED_READ_ROOTS,
) -> tuple[str | None, str | None]:
    """Resolve raw_path safely and ensure it stays within allowed workspace roots."""
    cleaned = raw_path.strip()
    if not cleaned:
        return None, "Error: Path must not be empty."

    candidates = (
        [os.path.realpath(cleaned)]
        if os.path.isabs(cleaned)
        else [
            os.path.realpath(os.path.join(HARNESS_ROOT, cleaned)),
            os.path.realpath(cleaned),
        ]
    )

    for candidate in candidates:
        if any(_is_within_root(candidate, root) for root in roots):
            return candidate, None

    root_names = ", ".join(os.path.basename(r) + "/" for r in roots)
    return None, (
        f"Error: Access denied for '{raw_path}'. Only paths inside {root_names} are permitted."
    )


def _format_text_window(content: str, start_char: int = 0, max_chars: int = MAX_DOC_CHARS) -> str:
    """Return a cleanly bounded slice of content with pagination notice if truncated."""
    if start_char < 0:
        return "Error: 'start_char' must be non-negative."
    total_len = len(content)
    if total_len == 0:
        return ""
    if start_char >= total_len:
        return (
            f"Error: start_char ({start_char}) is past end of document (total length: {total_len} chars)."
        )

    remaining = content[start_char:]
    if len(remaining) <= max_chars and start_char == 0:
        return remaining

    sample_end = min(total_len, start_char + max_chars)
    notice = (
        f"\n\n[Showing chars {start_char}-{sample_end} of {total_len}. "
        f"Call with start_char={sample_end} to continue.]"
    )
    if start_char > 0 and len(remaining) <= max_chars - len(notice):
        return remaining + f"\n\n[Showing final chars {start_char}-{total_len} of {total_len}.]"

    budget = max(1, max_chars - len(notice))
    end_char = min(total_len, start_char + budget)
    notice = (
        f"\n\n[Truncated: showing chars {start_char}-{end_char} of {total_len}. "
        f"Call with start_char={end_char} to continue.]"
    )
    budget = max(0, max_chars - len(notice))
    end_char = min(total_len, start_char + budget)
    return content[start_char:end_char] + notice


def _format_bounded_lines(entries: list[str], empty_message: str) -> str:
    """Format sorted entries deterministically within MAX_LISTING_ENTRIES and MAX_LISTING_CHARS."""
    if not entries:
        return empty_message
    total = len(entries)
    kept = entries[:MAX_LISTING_ENTRIES]
    truncated = total > MAX_LISTING_ENTRIES
    text = "\n".join(kept)
    while kept and len(text) > MAX_LISTING_CHARS:
        kept.pop()
        truncated = True
        text = "\n".join(kept)
    if not truncated:
        return text
    notice = f"\n... [Truncated: showing {len(kept)} of {total} entries]"
    while kept and len("\n".join(kept)) + len(notice) > MAX_LISTING_CHARS:
        kept.pop()
        notice = f"\n... [Truncated: showing {len(kept)} of {total} entries]"
    return "\n".join(kept) + notice


def _validate_archive_safety(archive_path: str, extract_to: str) -> str | None:
    """Reject archive members attempting path traversal outside extract_to."""
    target_root = os.path.realpath(extract_to)
    try:
        if zipfile.is_zipfile(archive_path):
            with zipfile.ZipFile(archive_path, "r") as zf:
                for member in zf.namelist():
                    dest = os.path.realpath(os.path.join(target_root, member))
                    if not _is_within_root(dest, target_root):
                        return f"Error: Unsafe archive path traversal detected ('{member}')."
        elif tarfile.is_tarfile(archive_path):
            with tarfile.open(archive_path, "r:*") as tf:
                for member in tf.getmembers():
                    dest = os.path.realpath(os.path.join(target_root, member.name))
                    if not _is_within_root(dest, target_root):
                        return f"Error: Unsafe archive path traversal detected ('{member.name}')."
    except Exception:
        pass
    return None


class ReadFileInput(BaseModel):
    file_path: str = Field(description="Path to file inside data/ or shared/.")
    start_char: int = Field(
        default=0,
        description="0-indexed character offset for paginated reading of large files (default 0).",
    )


class FileSearchInput(BaseModel):
    dir_path: str = Field(
        default=".",
        description="Directory inside data/ or shared/ to search in ('.' searches both).",
    )
    pattern: str = Field(description="Glob filename pattern, e.g. '*.csv' or '*report*'.")


class ListDirectoryInput(BaseModel):
    dir_path: str = Field(
        default=".",
        description="Directory inside data/ or shared/ to list ('.' lists workspace roots).",
    )


@tool("read_file", args_schema=ReadFileInput)
def read_file_tool(file_path: str, start_char: int = 0) -> str:
    """Read UTF-8 plain text from a text/code/JSON/CSV file inside data/ or shared/ (max 12,000 chars per call; pass start_char to continue).

    Strictly for plain-text files; for PDF, DOCX, XLSX, or PPTX documents use 'convert_file_to_markdown_and_read'.
    """
    resolved, err = _resolve_allowed_path(file_path)
    if err or resolved is None:
        return err or "Error: Invalid file path."
    if not os.path.exists(resolved):
        return f"Error: File '{file_path}' not found."
    if not os.path.isfile(resolved):
        return f"Error: '{file_path}' is not a regular file."
    _, ext = os.path.splitext(resolved.lower())
    if ext in _MULTIMEDIA_EXTENSIONS:
        return f"Error: '{file_path}' is a multimedia file ({ext}). Use media_reader instead."
    try:
        with open(resolved, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
        return _format_text_window(content, start_char=start_char, max_chars=MAX_DOC_CHARS)
    except Exception as e:
        return f"Error reading file '{file_path}': {e}"


@tool("file_search", args_schema=FileSearchInput)
def file_search_tool(pattern: str, dir_path: str = ".") -> str:
    """Recursively search for files matching pattern inside data/ and/or shared/ in deterministic sorted order."""
    cleaned_dir = dir_path.strip()
    if cleaned_dir in {"", "."}:
        search_roots = [("data", _ALLOWED_READ_ROOTS[0]), ("shared", _ALLOWED_READ_ROOTS[1])]
    else:
        resolved, err = _resolve_allowed_path(cleaned_dir)
        if err or resolved is None:
            return err or "Error: Invalid directory path."
        if not os.path.isdir(resolved):
            return f"Error: Directory '{dir_path}' not found."
        rel_base = os.path.relpath(resolved, HARNESS_ROOT)
        search_roots = [(rel_base, resolved)]

    matches: list[str] = []
    for label, root_dir in search_roots:
        if not os.path.isdir(root_dir):
            continue
        for current_root, dirs, files in os.walk(root_dir):
            dirs.sort()
            for filename in sorted(files):
                if fnmatch.fnmatch(filename, pattern):
                    full_p = os.path.join(current_root, filename)
                    rel_p = os.path.relpath(full_p, root_dir)
                    matches.append(os.path.join(label, rel_p) if rel_p != "." else label)

    matches.sort()
    return _format_bounded_lines(matches, f"No files matching '{pattern}' found in '{dir_path}'.")


@tool("list_directory", args_schema=ListDirectoryInput)
def list_directory_tool(dir_path: str = ".") -> str:
    """List files and subdirectories inside data/ or shared/ in deterministic sorted order."""
    cleaned = dir_path.strip()
    if cleaned in {"", "."}:
        entries = []
        if os.path.isdir(_ALLOWED_READ_ROOTS[0]):
            entries.append("data/")
        if os.path.isdir(_ALLOWED_READ_ROOTS[1]):
            entries.append("shared/")
        return _format_bounded_lines(entries, "No workspace directories found.")

    resolved, err = _resolve_allowed_path(cleaned)
    if err or resolved is None:
        return err or "Error: Invalid directory path."
    if not os.path.isdir(resolved):
        return f"Error: Directory '{dir_path}' not found."

    formatted: list[str] = []
    for name in sorted(os.listdir(resolved)):
        full_p = os.path.join(resolved, name)
        formatted.append(f"{name}/" if os.path.isdir(full_p) else name)
    return _format_bounded_lines(formatted, f"Directory '{dir_path}' is empty.")


@tool
def convert_file_to_markdown_and_read(path: str, start_char: int = 0) -> str:
    """Converts a document, presentation, or spreadsheet (PDF, DOCX, PPTX, XLSX, CSV, HTML, XML, etc.)
    in data/ or shared/ into clean Markdown text and tables (bounded per call; pass start_char to read further).

    IMPORTANT: This tool is STRICTLY for extracting text and tabular data. It CANNOT see images, figures,
    charts, diagrams, visual slide layouts, or cell background styling/colors. For visual understanding of
    pages, slides, or sheets, use 'render_document_to_image'.

    Args:
        path: Path to the target file inside data/ or shared/.
        start_char: 0-indexed character offset for paginated reading of large documents (default 0).
    """
    resolved, err = _resolve_allowed_path(path)
    if err or resolved is None:
        return err or "Error: Invalid file path."
    if not os.path.exists(resolved):
        return f"Error: File '{path}' not found."
    _, ext = os.path.splitext(resolved.lower())
    if ext in _MULTIMEDIA_EXTENSIONS:
        return f"Error: '{path}' is a multimedia file ({ext}). It cannot be parsed by doc_reader."
    try:
        result = _markitdown_converter.convert(resolved)
        content = result.text_content or ""
        return _format_text_window(content, start_char=start_char, max_chars=MAX_DOC_CHARS)
    except Exception as e:
        return f"MarkItDown conversion failed for '{path}': {e}"


@tool
def render_document_to_image(file_path: str, page_number: int = 1) -> str:
    """Renders a specific page or slide of a PDF, PPTX presentation, or Excel workbook
    into a high-resolution PNG image in the shared directory for visual understanding
    (e.g. inspecting diagrams, charts, figures, flowcharts, slide layouts, or colors).

    Use this tool whenever visual understanding is needed that raw text extraction cannot provide.

    Args:
        file_path: Path to the target document (.pdf, .pptx, .ppt, .xlsx, .xls, .docx, .doc).
        page_number: 1-indexed page or slide number to render (defaults to 1).
    """
    resolved, err = _resolve_allowed_path(file_path)
    if err or resolved is None:
        return err or "Error: Invalid file path."
    if not os.path.exists(resolved):
        return f"Error: File '{file_path}' not found."

    ext = os.path.splitext(resolved)[1].lower()
    base_name = os.path.splitext(os.path.basename(resolved))[0]

    if ext == ".pdf":
        pdf_path = resolved
    elif ext in (".pptx", ".ppt", ".xlsx", ".xls", ".docx", ".doc"):
        cmd = [
            "libreoffice",
            "--headless",
            "--convert-to",
            "pdf",
            resolved,
            "--outdir",
            SHARED_DIR,
        ]
        try:
            res = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=45,
            )
            if res.returncode != 0:
                return f"Error converting '{file_path}' to PDF: {res.stderr}"
        except Exception as e:
            return f"Error running LibreOffice conversion: {e}"
        pdf_path = os.path.join(SHARED_DIR, f"{base_name}.pdf")
    else:
        return f"Error: Unsupported file format '{ext}' for visual rendering."

    try:
        pdf = pdfium.PdfDocument(pdf_path)
        total_pages = len(pdf)
        if page_number < 1 or page_number > total_pages:
            return f"Error: Page number {page_number} is out of range. The document has {total_pages} page(s)."

        page = pdf[page_number - 1]
        image = page.render(scale=2.0).to_pil()

        out_filename = f"{base_name}_page_{page_number}.png"
        out_path = os.path.join(SHARED_DIR, out_filename)
        image.save(out_path)
        os.chmod(out_path, 0o666)

        return (
            f"Successfully rendered page {page_number} of {total_pages} to: {out_path}\n"
            f"Total pages in document: {total_pages}. You can now visually inspect this image."
        )
    except Exception as e:
        return f"Error rendering page {page_number} from '{file_path}': {e}"


@tool
def unzip_file(archive_path: str, extract_to: str | None = None) -> str:
    """Extracts an archive (ZIP, TAR, TAR.GZ, TGZ, TAR.BZ2, TAR.XZ) into a destination directory
    in the shared workspace and returns the sorted list of extracted files.

    Args:
        archive_path: Path to the archive file inside data/ or shared/.
        extract_to: Destination inside shared/. If omitted, extracts into shared/<archive_name>.
    """
    resolved_archive, err = _resolve_allowed_path(archive_path)
    if err or resolved_archive is None:
        return err or "Error: Invalid archive path."
    if not os.path.exists(resolved_archive):
        return f"Error: Archive file '{archive_path}' not found."

    if extract_to is None:
        base_name = os.path.basename(resolved_archive)
        for ext in (".tar.gz", ".tar.bz2", ".tar.xz", ".tgz", ".zip", ".tar"):
            if base_name.lower().endswith(ext):
                base_name = base_name[: -len(ext)]
                break
        else:
            base_name = os.path.splitext(base_name)[0]
        resolved_dest = os.path.join(SHARED_DIR, base_name)
    else:
        resolved_dest, dest_err = _resolve_allowed_path(extract_to, roots=_ALLOWED_WRITE_ROOTS)
        if dest_err or resolved_dest is None:
            return dest_err or "Error: Invalid destination directory."

    safety_err = _validate_archive_safety(resolved_archive, resolved_dest)
    if safety_err:
        return safety_err

    os.makedirs(resolved_dest, exist_ok=True)
    try:
        shutil.unpack_archive(resolved_archive, resolved_dest)
        extracted_files = []
        for root, dirs, files in os.walk(resolved_dest):
            dirs.sort()
            for d in dirs:
                try:
                    os.chmod(os.path.join(root, d), 0o777)
                except Exception:
                    pass
            for f in sorted(files):
                full_p = os.path.join(root, f)
                rel_p = os.path.relpath(full_p, resolved_dest)
                extracted_files.append(rel_p)
                try:
                    os.chmod(full_p, 0o666)
                except Exception:
                    pass

        extracted_files.sort()
        return (
            f"Successfully extracted {len(extracted_files)} file(s) to '{resolved_dest}':\n"
            + "\n".join(f"- {f}" for f in extracted_files[:50])
            + (f"\n... and {len(extracted_files) - 50} more files." if len(extracted_files) > 50 else "")
        )
    except Exception as e:
        return f"Failed to unpack archive '{archive_path}': {e}"


DOC_READER_TOOLS = [
    convert_file_to_markdown_and_read,
    render_document_to_image,
    unzip_file,
    read_file_tool,
    file_search_tool,
    list_directory_tool,
]

__all__ = [
    "DOC_READER_TOOLS",
    "convert_file_to_markdown_and_read",
    "render_document_to_image",
    "unzip_file",
    "read_file_tool",
    "file_search_tool",
    "list_directory_tool",
]
