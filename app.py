"""Local browser interface for single-message and batch sentiment analysis."""

import argparse
import csv
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

from sentiment_engine import load_model, predict_texts


PAGE = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Sentiment Analyzer</title>
  <style>
    :root { color-scheme: light; font-family: system-ui, sans-serif; color: #172033; }
    body { max-width: 1000px; margin: 3rem auto; padding: 0 1rem; background: #f5f7fb; }
    main { padding: 2rem; background: white; border-radius: 14px; box-shadow: 0 8px 30px #18223a12; }
    h1 { margin-top: 0; }
    textarea, input[type="text"] { box-sizing: border-box; width: 100%; padding: 12px; }
    textarea { min-height: 170px; }
    input, button { margin: 0.6rem 0; }
    button { padding: 0.7rem 1rem; border: 0; border-radius: 7px; color: white; background: #3157c8; cursor: pointer; }
    button:disabled { opacity: 0.6; cursor: wait; }
    #status { min-height: 1.5rem; }
    .table-wrap { overflow-x: auto; }
    table { width: 100%; border-collapse: collapse; }
    th, td { padding: 0.65rem; border-bottom: 1px solid #e6e9f0; text-align: left; }
    th { background: #f5f7fb; }
    .hint { color: #5d6678; }
    .error { color: #a51d2d; }
  </style>
</head>
<body>
  <main>
    <h1>Sentiment Analyzer</h1>
    <p id="model-info" class="hint">Selected classifier: {{SELECTED_MODEL}}</p>
    <p>Classify the overall tone, or provide the subject to get a topic-focused estimate from text that mentions it.</p>
    <p class="hint">Confidence is a score for comparing predictions, not a calibrated probability.</p>
    <label for="topic">Topic or subject (optional; e.g. delivery, product quality)</label>
    <input id="topic" type="text" placeholder="What is this comment about?">
    <label for="messages">Messages</label>
    <textarea id="messages" placeholder="I love this product!&#10;The delivery was disappointing."></textarea>
    <div><label for="csv-file">Or choose a CSV file:</label> <input id="csv-file" type="file" accept=".csv,text/csv"></div>
    <p class="hint">A CSV may include a topic column for different subjects on each row. Topic-specific predictions are only learned when training data includes labelled topic/comment pairs. Without those labels, the app only analyzes sentences that explicitly mention the topic.</p>
    <button id="analyze" type="button">Analyze sentiment</button>
    <span id="status" role="status" class="hint"></span>
    <div class="table-wrap"><table id="results"></table></div>
    <button id="download" type="button" hidden>Download results as CSV</button>
  </main>
  <script>
    const textArea = document.querySelector("#messages");
    const topicInput = document.querySelector("#topic");
    const fileInput = document.querySelector("#csv-file");
    const analyzeButton = document.querySelector("#analyze");
    const downloadButton = document.querySelector("#download");
    const status = document.querySelector("#status");
    const table = document.querySelector("#results");
    let rows = [];

    function renderResults(items) {
      rows = items;
      table.replaceChildren();
      downloadButton.hidden = items.length === 0;
      if (!items.length) return;
      const columns = Object.keys(items[0]);
      const head = document.createElement("tr");
      for (const column of columns) {
        const cell = document.createElement("th");
        const headings = {
          sentiment: "Overall sentiment",
          confidence: "Overall confidence",
          topic_sentiment: "Topic sentiment",
          topic_confidence: "Topic confidence",
          topic_status: "Topic context",
          topic_evidence: "Topic-matched text"
        };
        cell.textContent = headings[column] || (column === "topic" ? "Topic" : "Text");
        head.append(cell);
      }
      const thead = document.createElement("thead");
      thead.append(head);
      const tbody = document.createElement("tbody");
      for (const item of items) {
        const row = document.createElement("tr");
        for (const column of columns) {
          const cell = document.createElement("td");
          const value = item[column];
          cell.textContent = column.endsWith("confidence") && value != null
            ? `${(Number(value) * 100).toFixed(1)}%`
            : String(value ?? "");
          row.append(cell);
        }
        tbody.append(row);
      }
      table.append(thead, tbody);
    }

    analyzeButton.addEventListener("click", async () => {
      analyzeButton.disabled = true;
      status.className = "hint";
      status.textContent = "Analyzing…";
      try {
        const file = fileInput.files[0];
        const response = file
          ? await fetch(`/predict-csv?topic=${encodeURIComponent(topicInput.value)}`, {
              method: "POST",
              headers: { "Content-Type": "text/csv; charset=utf-8" },
              body: await file.text()
            })
          : await fetch("/predict", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                texts: textArea.value.split(String.fromCharCode(10)).map(text => text.trim()).filter(Boolean),
                topic: topicInput.value.trim()
              })
            });
        const result = await response.json();
        if (!response.ok) throw new Error(result.error || "Prediction failed.");
        renderResults(result.results);
        status.textContent = `Analyzed ${result.results.length} message(s).`;
      } catch (error) {
        renderResults([]);
        status.className = "error";
        status.textContent = error.message;
      } finally {
        analyzeButton.disabled = false;
      }
    });

    downloadButton.addEventListener("click", () => {
      if (!rows.length) return;
      const columns = Object.keys(rows[0]);
      const quote = value => `"${String(value ?? "").replaceAll('"', '""')}"`;
      const content = [
        columns.map(quote).join(","),
        ...rows.map(row => columns.map(column => quote(row[column])).join(","))
      ].join(String.fromCharCode(13, 10));
      const link = document.createElement("a");
      link.href = URL.createObjectURL(new Blob([content], { type: "text/csv;charset=utf-8" }));
      link.download = "sentiment_predictions.csv";
      link.click();
      URL.revokeObjectURL(link.href);
    });
  </script>
</body>
</html>
"""

MODEL = None


def extract_csv_texts(content: str) -> tuple[list[str], str]:
    """Choose a text column from uploaded CSV content."""
    rows, column, _ = extract_csv_rows(content)
    return [row["text"] for row in rows], column


def extract_csv_rows(
    content: str, default_topic: str = ""
) -> tuple[list[dict[str, str]], str, str | None]:
    """Read message and optional topic columns from an uploaded CSV."""
    reader = csv.DictReader(io.StringIO(content))
    if not reader.fieldnames or not any(name and name.strip() for name in reader.fieldnames):
        raise ValueError("The uploaded CSV must include a header row.")

    first_column = next(name for name in reader.fieldnames if name and name.strip())
    column = next(
        (
            name
            for name in reader.fieldnames
            if name and name.strip().casefold() in {"text", "message", "content"}
        ),
        first_column,
    )
    topic_column = next(
        (
            name for name in reader.fieldnames
            if name and name.strip().casefold() == "topic"
        ),
        None,
    )
    rows = []
    for row in reader:
        value = row.get(column)
        if value and value.strip():
            row_topic = row.get(topic_column, "") if topic_column else ""
            rows.append({
                "text": value.strip(),
                "topic": (row_topic or "").strip() or default_topic.strip(),
            })
    if not rows:
        raise ValueError("The uploaded CSV contains no non-empty message rows.")
    return rows, column, topic_column


class SentimentRequestHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        if self.path != "/":
            self.send_error(404)
            return
        body = PAGE.replace("{{SELECTED_MODEL}}", MODEL.model_name).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                raise ValueError("Request body is empty.")
            content = self.rfile.read(length).decode("utf-8")
            if self.path == "/predict":
                payload = json.loads(content)
                if not isinstance(payload, dict):
                    raise ValueError("Expected a JSON object containing text strings.")
                texts = payload.get("texts")
                if not isinstance(texts, list) or not all(
                    isinstance(text, str) for text in texts
                ):
                    raise ValueError("Expected a JSON object with a list of text strings.")
                topic = payload.get("topic", "")
                topics = payload.get("topics")
                if not isinstance(topic, str):
                    raise ValueError("The topic must be a text string.")
                if topics is not None and (
                    not isinstance(topics, list)
                    or not all(value is None or isinstance(value, str) for value in topics)
                ):
                    raise ValueError("Per-message topics must be a list of text strings.")
                results = predict_texts(MODEL, texts, topic=topic, topics=topics)
            elif urlsplit(self.path).path == "/predict-csv":
                default_topic = parse_qs(urlsplit(self.path).query).get("topic", [""])[0]
                rows, _, _ = extract_csv_rows(content, default_topic)
                texts = [row["text"] for row in rows]
                topics = [row["topic"] for row in rows]
                results = predict_texts(MODEL, texts, topics=topics)
            else:
                self.send_error(404)
                return

            self._send_json({"results": results})
        except (UnicodeDecodeError, json.JSONDecodeError, csv.Error, ValueError) as error:
            self._send_json({"error": str(error)}, status=400)

    def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False, default=_json_value).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format_string: str, *args: Any) -> None:
        print(f"{self.address_string()} - {format_string % args}")


def _json_value(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    global MODEL
    MODEL = load_model()
    server = ThreadingHTTPServer((args.host, args.port), SentimentRequestHandler)
    print(f"Sentiment Analyzer is available at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Sentiment Analyzer.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
