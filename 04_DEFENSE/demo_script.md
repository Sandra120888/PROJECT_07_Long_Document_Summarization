# Project 7 demo recording script (about 4 minutes)

## Before recording

1. Start Ollama and confirm the `llama3` model is available.
2. Double-click `LongSum_HTML_Interface\Start_LongSum_HTML.bat` and keep its terminal window open.
3. Open `http://127.0.0.1:8765` in a browser.
4. For a short live demo, choose `03_CODE\data\sample_short.txt`. This is a demonstration sample, not one of the held-out benchmark papers.
5. Set the output to `03_CODE\results\interface_demo\sample_short_interface_summary.txt`. The project code folder should point to the existing `03_CODE` directory.
6. Start the screen recorder before showing the browser. Keep the video focused on the app and project files.

## 0:00–0:35 — Problem and architecture

“Project 7 summarizes long documents with a map-reduce pipeline. The browser interface sends the selected document to a local Python server, which calls the existing project CLI. Ollama runs Llama 3 locally. The system splits the document, summarizes the chunks, and combines those summaries.”

## 0:35–1:10 — Select and inspect a document

Upload `sample_short.txt` in the interface and click **Inspect**.

“This sample contains 276 words. The pipeline detects one chunk. For longer documents, the configured target is 2,000 tokens with 200-token overlap. The tokenizer count is an estimate for the local model.”

Show the inspection result in the interface.

## 1:10–2:10 — Generate and show a summary

Click **Summarize** and wait for completion. Show the result and the saved output path.

“The map stage summarizes chunks, and the reduce stage combines intermediate summaries when needed. The output limit is 300 words. In our backend validation, this sample produced an 82-word summary. This short sample demonstrates the interface flow; it is separate from the held-out benchmark.”

The validated output is at `03_CODE\results\interface_demo\sample_short_interface_summary.txt`.

## 2:10–3:15 — Report the held-out evaluation

Show the results slide.

“We evaluated 10 held-out papers. ROUGE-1 / ROUGE-2 / ROUGE-L were 0.2351 / 0.0433 / 0.1305 for lead-3, and 0.3548 / 0.1081 / 0.1874 for map-reduce at 1k. Map-reduce at 2k scored 0.3547 / 0.1150 / 0.1942. Direct summarization produced no valid summaries for these 10 papers, so it has no ROUGE score. Human ratings are means from one rating per paper: coherence, faithfulness, and coverage were 4.10 / 5.00 / 1.70 for lead-3, 4.00 / 3.80 / 3.10 for map-reduce 1k, and 3.30 / 3.60 / 3.90 for map-reduce 2k.”

## 3:15–3:45 — Error example and limits

Show the source-checked error slide.

“Source checking found that one summary added a self-critique absent from its paper. Another misread a math placeholder as ‘19-dimensional’ and ended an author list unfinished. These examples show why automatic ROUGE scores need human review.”

## 3:45–4:00 — Close

“The interface demonstrates the local workflow, while the held-out results compare summary quality. Our next improvements are to handle math placeholders more carefully and collect independent ratings from multiple reviewers.”

## Recording note

Record the actual browser interaction and save the video in `04_DEFENSE`. Do not present this script or the backend validation as a recorded browser demo. If the local model times out during recording, show the inspection step and use the already-saved sample output, clearly identifying it as a saved result.

