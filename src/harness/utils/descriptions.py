WEB_SEARCH_DESCRIPTION = (
    "Searches the web and Wikipedia for facts, documentation, citations, and reference data. "
    "Fetches static webpages as readable text, navigates interactive or JavaScript-rendered "
    "pages in a headless browser (clicking links/elements and extracting text or hyperlinks), "
    "and downloads files from web links into shared/. "
    "Use when external information or web files must be fetched from the internet."
)

DOC_READER_DESCRIPTION = (
    "Reads, searches, and extracts text and tables from documents and spreadsheets (PDF, DOCX, XLSX, CSV, PPTX, TXT). "
    "Renders document pages or presentation slides into high-resolution images when visual understanding of figures, diagrams, charts, layouts, or colors is needed. "
    "Explores directory listings, locates files, and unpacks archive files (such as ZIP or TAR). "
    "Use when examining local documents, workspace files, or extracted archives."
)

MEDIA_READER_DESCRIPTION = (
    "Inspects visual images, diagrams, photos, audio files (JPG, PNG, MP3, WAV, M4A, OGG), and videos (local video files or YouTube/web URLs). "
    "Performs OCR, visual reasoning on images, audio transcription, YouTube subtitle/transcript retrieval, and visual video frame analysis. "
    "Use when image, audio, or video files/URLs need to be transcribed, read, or visually analyzed."
)

CODE_INTERPRETER_DESCRIPTION = (
    "Executes offline Python code and shell commands (no internet/network access) to perform calculations, programmatic data manipulation (e.g. Pandas/CSV/JSON), and algorithmic problem solving. "
    "Use when numerical computation or data transformations are required, or as a fallback when another subagent failed or lacked the specific tool, as self-coding can directly inspect local files and compute the solution."
)

FINALIZER_DESCRIPTION = (
    "Synthesizes the gathered findings and produces the final answer when all required information has been collected and the task is complete."
)

FINALIZER_OPTION_DESCRIPTION = FINALIZER_DESCRIPTION

__all__ = [
    "WEB_SEARCH_DESCRIPTION",
    "DOC_READER_DESCRIPTION",
    "MEDIA_READER_DESCRIPTION",
    "CODE_INTERPRETER_DESCRIPTION",
    "FINALIZER_DESCRIPTION",
    "FINALIZER_OPTION_DESCRIPTION",
]
