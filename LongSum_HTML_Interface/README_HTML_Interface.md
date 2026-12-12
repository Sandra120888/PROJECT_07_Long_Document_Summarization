# LongSum HTML Interface

This is a browser-based replacement for the old Tkinter interface. It keeps the existing
Project 7 summarization engine and calls its CLI:

- `python -m longsum.cli inspect ...`
- `python -m longsum.cli summarize ...`

## Installation / folder placement

1. Put `index.html`, `server.py`, and `Start_LongSum_HTML.bat` in your interface folder.
2. Keep that folder beside your existing `PROJECT_07_Long_Document_Summarization` folder.
3. The server tries to find the existing `03_CODE` folder automatically.
4. If it cannot find it, enter the full path to `03_CODE` in the Project code folder field.
   That folder must contain `src/longsum`.
5. Double-click `Start_LongSum_HTML.bat`. It opens `http://127.0.0.1:8765`.
6. Keep the black terminal window open while using the browser interface.

## Requirements

- Python 3.10+
- Existing Project 7 environment and dependencies installed in `03_CODE/.venv`
- Ollama running locally with `llama3` pulled for summarization

No Flask or other web framework is required; the interface server uses Python's standard library.

## Notes

- The HTML interface uploads the selected document to a local `uploads` folder next to `server.py`.
- The summarization command is executed by the existing project's virtual environment when available.
- Summary output is saved to the path entered in the interface. The original project's pipeline
  continues to create its JSON metadata file beside the summary.
- The browser interface is bound to `127.0.0.1` and is intended for use on this computer.
- The existing Tkinter `app.py` is not modified. You can keep it as a fallback.
