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
  <title>Comment Pulse</title>
  <style>
    :root {
      color-scheme: light;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
      color: #17213a;
      background: #f3f5fb;
      font-synthesis: none;
    }
    * { box-sizing: border-box; }
    body { margin: 0; min-height: 100vh; background: radial-gradient(ellipse at 85% 0, #e1e9ff 0, transparent 38%), #f3f5fb; }
    .page { width: min(1120px, calc(100% - 32px)); margin: 0 auto; padding: 24px 0 56px; }
    .topbar, .brand, .topbar-actions, .section-heading, .action-row, .progress-heading { display: flex; align-items: center; }
    .topbar { justify-content: space-between; gap: 20px; margin-bottom: 38px; }
    .brand { gap: 12px; }
    .brand-mark { display: grid; place-items: center; width: 42px; height: 42px; border-radius: 14px; color: white; background: linear-gradient(145deg, #536dfe, #9b64ee); font-size: 23px; }
    .brand-name { font-weight: 800; letter-spacing: -.04em; font-size: 19px; }
    .brand-caption, .muted, .helper { color: #74809b; }
    .brand-caption { margin-top: 2px; font-size: 12px; }
    .topbar-actions { gap: 10px; }
    .live-pill, .model-pill { padding: 8px 12px; border: 1px solid #e5e9f3; border-radius: 999px; background: #fff; font-size: 12px; color: #606c86; }
    .live-dot { display: inline-block; width: 7px; height: 7px; margin-right: 6px; border-radius: 50%; background: #30b87a; }
    .hero { margin-bottom: 25px; }
    .eyebrow { color: #5869db; text-transform: uppercase; letter-spacing: .12em; font-size: 11px; font-weight: 800; }
    h1 { max-width: 740px; margin: 10px 0 9px; font-size: clamp(32px, 5vw, 48px); line-height: 1.07; letter-spacing: -.055em; }
    .hero-copy { max-width: 700px; margin: 0; color: #66728b; font-size: 16px; line-height: 1.65; }
    .layout { display: grid; grid-template-columns: minmax(0, 1fr) 292px; gap: 20px; align-items: start; }
    .card { border: 1px solid #e6eaf2; border-radius: 20px; background: #fff; box-shadow: 0 10px 36px #2632520a; }
    .composer { padding: 24px; }
    .section-heading { justify-content: space-between; gap: 12px; margin-bottom: 18px; }
    h2 { margin: 0; font-size: 17px; letter-spacing: -.025em; }
    .step { color: #8993a9; font-size: 12px; font-weight: 700; }
    .category-grid { display: flex; flex-wrap: wrap; gap: 9px; margin-bottom: 19px; }
    .category {
      display: inline-flex; align-items: center; gap: 7px; min-height: 38px; padding: 0 13px;
      border: 1px solid #e4e8f1; border-radius: 999px; background: #fff; color: #55617a;
      font: inherit; font-size: 13px; font-weight: 650; cursor: pointer; transition: .16s ease;
    }
    .category:hover { transform: translateY(-1px); border-color: #9da9ff; background: #f7f8ff; }
    .category[aria-pressed="true"] { border-color: #536dfe; background: #eef0ff; color: #3e50c8; box-shadow: inset 0 0 0 1px #536dfe1c; }
    label { display: block; margin: 15px 0 8px; color: #3e4961; font-size: 13px; font-weight: 750; }
    textarea, input[type="text"] { width: 100%; border: 1px solid #dfe4ee; border-radius: 12px; padding: 13px 14px; outline: none; background: #fbfcff; color: #202a42; font: inherit; font-size: 14px; transition: border-color .16s, box-shadow .16s; }
    textarea { min-height: 150px; resize: vertical; line-height: 1.6; }
    textarea:focus, input[type="text"]:focus { border-color: #7988ff; box-shadow: 0 0 0 3px #7181ff20; }
    .helper { margin: 7px 0 0; font-size: 12px; line-height: 1.55; }
    .custom-topic[hidden] { display: none; }
    .upload-row { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-top: 15px; padding: 12px 14px; border: 1px dashed #d5dced; border-radius: 12px; background: #fafbfe; }
    .upload-row label { display: inline; margin: 0; }
    input[type="file"] { max-width: 100%; color: #68748e; font: inherit; font-size: 12px; }
    .action-row { justify-content: space-between; gap: 12px; margin-top: 18px; }
    .primary {
      min-height: 47px; padding: 0 19px; border: 0; border-radius: 12px;
      background: linear-gradient(110deg, #536dfe, #865fe4); color: #fff;
      font: inherit; font-size: 14px; font-weight: 800; cursor: pointer;
      box-shadow: 0 7px 16px #655ef43b; transition: transform .16s, box-shadow .16s;
    }
    .primary:hover { transform: translateY(-1px); box-shadow: 0 10px 20px #655ef44d; }
    .primary:disabled { opacity: .65; cursor: wait; transform: none; }
    #status { min-height: 20px; color: #76819a; font-size: 12px; text-align: right; }
    .error { color: #a51d2d !important; }
    .side-stack { display: grid; gap: 16px; }
    .quest { overflow: hidden; padding: 18px; background: linear-gradient(145deg, #252b55, #49488a); color: #fff; border: 0; }
    .quest-title { margin: 0; font-weight: 800; font-size: 14px; }
    .quest-copy { margin: 6px 0 14px; color: #d3d5f1; font-size: 12px; line-height: 1.5; }
    .progress-heading { justify-content: space-between; margin-bottom: 8px; color: #e4e5f7; font-size: 11px; }
    .progress-track { height: 8px; overflow: hidden; border-radius: 999px; background: #ffffff30; }
    .progress-fill { width: 0; height: 100%; border-radius: inherit; background: linear-gradient(90deg, #ffca78, #ff91c8); transition: width .3s ease; }
    .badge { display: inline-flex; margin-top: 12px; padding: 6px 9px; border: 1px solid #ffffff36; border-radius: 999px; color: #ffe6aa; font-size: 11px; font-weight: 750; }
    .summary { padding: 18px; }
    .summary h2 { margin-bottom: 13px; }
    .sentiment-counts { display: grid; gap: 9px; }
    .sentiment-count { display: flex; justify-content: space-between; align-items: center; padding: 10px 11px; border-radius: 11px; background: #f7f8fc; color: #59657d; font-size: 12px; }
    .sentiment-count strong { color: #27324a; font-size: 16px; }
    .count-label::before { display: inline-block; width: 8px; height: 8px; margin-right: 7px; border-radius: 50%; content: ""; vertical-align: 1px; }
    .positive-dot::before { background: #29ad79; }
    .neutral-dot::before { background: #e2a53c; }
    .negative-dot::before { background: #ea667b; }
    .results { margin-top: 20px; padding: 22px; }
    .results[hidden] { display: none; }
    .results-header { display: flex; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 13px; }
    .table-wrap { overflow-x: auto; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th, td { padding: 11px 10px; border-bottom: 1px solid #edf0f5; text-align: left; vertical-align: top; }
    th { color: #78839a; font-size: 11px; font-weight: 750; text-transform: uppercase; letter-spacing: .06em; }
    .mood { display: inline-block; padding: 5px 8px; border-radius: 999px; font-size: 11px; font-weight: 800; white-space: nowrap; }
    .mood-positive { background: #e9f8f0; color: #188452; }
    .mood-neutral { background: #fff6e3; color: #9d6a11; }
    .mood-negative { background: #fff0f2; color: #bd4056; }
    .download { padding: 8px 11px; border: 1px solid #dfe4ee; border-radius: 9px; background: #fff; color: #52607c; font: inherit; font-size: 12px; font-weight: 700; cursor: pointer; }
    .engine-details { margin-top: 20px; color: #7d879e; font-size: 11px; }
    .engine-details summary { width: fit-content; cursor: pointer; }
    .engine-details p { max-width: 650px; line-height: 1.6; }
    @media (max-width: 760px) {
      .page { width: min(100% - 22px, 620px); padding-top: 15px; }
      .layout { grid-template-columns: 1fr; }
      .topbar { margin-bottom: 28px; }
      .model-pill { display: none; }
      .composer { padding: 17px; }
      .quest { order: 0; }
      .summary { order: 1; }
    }
    @media (prefers-reduced-motion: reduce) { *, *::before, *::after { scroll-behavior: auto !important; transition-duration: .01ms !important; } }
  </style>
</head>
<body>
  <div class="page">
    <header class="topbar">
      <div class="brand">
        <div class="brand-mark" aria-hidden="true">✦</div>
        <div><div class="brand-name">Comment Pulse</div><div class="brand-caption">Community mood, by topic</div></div>
      </div>
      <div class="topbar-actions">
        <span class="live-pill"><span class="live-dot"></span>Ready to explore</span>
      </div>
    </header>
    <section class="hero">
      <div class="eyebrow">Your conversation dashboard</div>
      <h1>What's the mood around your topics?</h1>
      <p class="hero-copy">Choose a timeline, add comments, and see the conversation at a glance. Explore overall reactions or focus on a topic mentioned in the post.</p>
    </section>
    <div class="layout">
      <section class="card composer" aria-labelledby="composer-title">
        <div class="section-heading">
          <h2 id="composer-title">Choose your timeline</h2>
          <span class="step">01 / TOPIC</span>
        </div>
        <div id="categories" class="category-grid" aria-label="Choose a topic category">
          <button class="category" type="button" data-topic="" aria-pressed="true">✨ For you</button>
          <button class="category" type="button" data-topic="Science" aria-pressed="false">🔬 Science</button>
          <button class="category" type="button" data-topic="Technology" aria-pressed="false">💻 Technology</button>
          <button class="category" type="button" data-topic="Art & culture" aria-pressed="false">🎨 Art & culture</button>
          <button class="category" type="button" data-topic="Soccer" aria-pressed="false">⚽ Soccer</button>
          <button class="category" type="button" data-topic="Entertainment" aria-pressed="false">🎬 Entertainment</button>
          <button class="category" type="button" data-topic="Gaming" aria-pressed="false">🎮 Gaming</button>
          <button class="category" type="button" data-topic="Business" aria-pressed="false">📈 Business</button>
          <button class="category" type="button" data-topic="Politics" aria-pressed="false">🏛️ Politics</button>
          <button class="category" type="button" data-topic="Health" aria-pressed="false">🩺 Health</button>
          <button class="category" type="button" data-topic="Climate" aria-pressed="false">🌱 Climate</button>
          <button class="category" type="button" data-topic="Education" aria-pressed="false">📚 Education</button>
          <button class="category" type="button" data-topic="World news" aria-pressed="false">🌍 World news</button>
          <button class="category" type="button" data-topic="__custom__" aria-pressed="false">＋ Custom</button>
        </div>
        <div id="custom-topic" class="custom-topic" hidden>
          <label for="topic">Create a topic</label>
          <input id="topic" type="text" placeholder="e.g. delivery, product quality, a news story">
        </div>
        <div class="section-heading">
          <h2>Bring in the conversation</h2>
          <span class="step">02 / COMMENTS</span>
        </div>
        <label for="messages">Paste comments, one per line</label>
        <textarea id="messages" placeholder="The new design looks fantastic.&#10;The update made my phone slower."></textarea>
        <p class="helper">Tip: choose the subject people are discussing. Topic insights use text that refers to that category.</p>
        <div class="upload-row">
          <label for="csv-file">Or upload a comments CSV</label>
          <input id="csv-file" type="file" accept=".csv,text/csv">
        </div>
        <p class="helper">CSV columns: <code>message</code> (or <code>text</code>); optional <code>topic</code> for row-by-row topics.</p>
        <div class="action-row">
          <button id="analyze" class="primary" type="button">✨ Reveal the conversation mood</button>
          <span id="status" role="status" aria-live="polite"></span>
        </div>
      </section>
      <aside class="side-stack" aria-label="Your exploration progress">
        <section class="card quest">
          <p class="quest-title">Pulse explorer</p>
          <p class="quest-copy">Earn insight points for each completed analysis and collect badges as you explore. Progress lasts for this browser session.</p>
          <div class="progress-heading"><span id="progress-label">0 / 3 posts to your first badge</span><strong id="points">0 pts</strong></div>
          <div class="progress-track" role="progressbar" aria-label="Progress to next badge" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0">
            <div id="progress-fill" class="progress-fill"></div>
          </div>
          <span id="badge" class="badge">🏁 First pulse · 3 posts</span>
        </section>
        <section class="card summary" aria-labelledby="summary-title">
          <h2 id="summary-title">Comment counts by mood</h2>
          <p id="summary-hint" class="helper">Each number is a count of comments, not a model label.</p>
          <div class="sentiment-counts">
            <div class="sentiment-count"><span class="count-label positive-dot">Positive</span><strong id="positive-count">—</strong></div>
            <div class="sentiment-count"><span class="count-label neutral-dot">Neutral</span><strong id="neutral-count">—</strong></div>
            <div class="sentiment-count"><span class="count-label negative-dot">Negative</span><strong id="negative-count">—</strong></div>
          </div>
        </section>
      </aside>
    </div>
    <section id="results-section" class="card results" hidden>
      <div class="results-header">
        <div><div class="eyebrow">Conversation results</div><h2>What people are saying</h2></div>
        <button id="download" class="download" type="button">Download CSV</button>
      </div>
      <div class="table-wrap"><table id="results"></table></div>
    </section>
    <details class="engine-details">
      <summary>About the analysis</summary>
      <p>Classifier: {{SELECTED_MODEL}}. Topic sentiment is estimated only from text that matches the selected topic. With the current general-sentiment training data, topic matches are estimates rather than topic-supervised predictions. A topic that is not mentioned is left unclassified.</p>
      <p>Confidence is a comparison score, not a calibrated probability. The points and badges reward completed analyses; they do not represent prediction accuracy.</p>
    </details>
  </div>
  <script>
    const textArea = document.querySelector("#messages");
    const topicInput = document.querySelector("#topic");
    const fileInput = document.querySelector("#csv-file");
    const analyzeButton = document.querySelector("#analyze");
    const downloadButton = document.querySelector("#download");
    const status = document.querySelector("#status");
    const table = document.querySelector("#results");
    const resultsSection = document.querySelector("#results-section");
    const categories = document.querySelector("#categories");
    const customTopic = document.querySelector("#custom-topic");
    const progressTrack = document.querySelector(".progress-track");
    let rows = [];
    let selectedTopic = "";
    let analyzedPosts = 0;
    let insightPoints = 0;

    function updateProgress() {
      const badges = [
        { count: 3, label: "🏁 First pulse" },
        { count: 10, label: "🧭 Topic tracker" },
        { count: 25, label: "🌟 Pulse pro" }
      ];
      const next = badges.find(item => analyzedPosts < item.count);
      const previousCount = next ? (badges[badges.indexOf(next) - 1]?.count || 0) : 25;
      const progress = next
        ? ((analyzedPosts - previousCount) / (next.count - previousCount)) * 100
        : 100;
      document.querySelector("#points").textContent = `${insightPoints} pts`;
      document.querySelector("#progress-fill").style.width = `${Math.max(0, progress)}%`;
      progressTrack.setAttribute("aria-valuenow", String(Math.round(progress)));
      document.querySelector("#progress-label").textContent = next
        ? `${next.count - analyzedPosts} post${next.count - analyzedPosts === 1 ? "" : "s"} to your next badge`
        : "All explorer badges collected!";
      document.querySelector("#badge").textContent = next
        ? `${next.label} · ${next.count} posts`
        : "🏆 Pulse master · complete";
    }

    function updateSnapshot(items) {
      const counts = { Positive: 0, Neutral: 0, Negative: 0 };
      for (const item of items) counts[item.sentiment] = (counts[item.sentiment] || 0) + 1;
      const formatCount = count => `${count} ${count === 1 ? "post" : "posts"}`;
      document.querySelector("#positive-count").textContent = formatCount(counts.Positive);
      document.querySelector("#neutral-count").textContent = formatCount(counts.Neutral);
      document.querySelector("#negative-count").textContent = formatCount(counts.Negative);
      document.querySelector("#summary-hint").textContent =
        `Counts from ${items.length} analyzed comment${items.length === 1 ? "" : "s"}; these are totals, not encoded labels.`;
    }

    function moodCell(value) {
      const cell = document.createElement("td");
      if (!value) {
        cell.textContent = "No topic signal";
        cell.className = "muted";
        return cell;
      }
      const badge = document.createElement("span");
      badge.className = `mood mood-${String(value).toLowerCase()}`;
      badge.textContent = value;
      cell.append(badge);
      return cell;
    }

    function renderResults(items) {
      rows = items;
      resultsSection.hidden = items.length === 0;
      table.replaceChildren();
      if (!items.length) return;
      const headings = ["Comment", "Overall mood", "Topic", "Topic mood", "Matched context"];
      const header = document.createElement("tr");
      for (const heading of headings) {
        const cell = document.createElement("th");
        cell.textContent = heading;
        header.append(cell);
      }
      const thead = document.createElement("thead");
      thead.append(header);
      const tbody = document.createElement("tbody");
      for (const item of items) {
        const row = document.createElement("tr");
        const textCell = document.createElement("td");
        textCell.textContent = item.text;
        row.append(textCell, moodCell(item.sentiment));
        const topicCell = document.createElement("td");
        topicCell.textContent = item.topic || "All topics";
        row.append(topicCell, moodCell(item.topic_sentiment));
        const evidenceCell = document.createElement("td");
        evidenceCell.textContent = item.topic_evidence || item.topic_status || "Overall tone only";
        row.append(evidenceCell);
        tbody.append(row);
      }
      table.append(thead, tbody);
      updateSnapshot(items);
    }

    categories.addEventListener("click", event => {
      const button = event.target.closest("button[data-topic]");
      if (!button) return;
      for (const item of categories.querySelectorAll("button")) {
        item.setAttribute("aria-pressed", String(item === button));
      }
      selectedTopic = button.dataset.topic === "__custom__" ? "custom" : button.dataset.topic;
      customTopic.hidden = selectedTopic !== "custom";
      if (selectedTopic === "custom") topicInput.focus();
    });

    analyzeButton.addEventListener("click", async () => {
      analyzeButton.disabled = true;
      status.className = "";
      status.textContent = "Reading the conversation…";
      try {
        const file = fileInput.files[0];
        const topic = selectedTopic === "custom" ? topicInput.value.trim() :
          (selectedTopic || "");
        if (selectedTopic === "custom" && !topic) {
          throw new Error("Add a custom topic, or choose one of the timeline categories.");
        }
        const response = file
          ? await fetch(`/predict-csv?topic=${encodeURIComponent(topic)}`, {
              method: "POST",
              headers: { "Content-Type": "text/csv; charset=utf-8" },
              body: await file.text()
            })
          : await fetch("/predict", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                texts: textArea.value.split(String.fromCharCode(10)).map(text => text.trim()).filter(Boolean),
                topic
              })
            });
        const result = await response.json();
        if (!response.ok) throw new Error(result.error || "Analysis failed. Please try again.");
        renderResults(result.results);
        analyzedPosts += result.results.length;
        insightPoints += result.results.length * 10;
        updateProgress();
        const topicOnly = result.results.filter(item => item.topic);
        const unavailable = topicOnly.filter(item => !item.topic_sentiment).length;
        status.textContent = `✨ ${result.results.length} post${result.results.length === 1 ? "" : "s"} explored · +${result.results.length * 10} insight points` +
          (unavailable ? ` · ${unavailable} without a clear topic mention` : "");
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

    updateProgress();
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
