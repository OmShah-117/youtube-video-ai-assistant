let currentVideoId = null;

const statusDot = document.getElementById("status-dot");
const statusText = document.getElementById("status-text");
const chatBox = document.getElementById("chat-box");
const emptyState = document.getElementById("empty-state");
const inputEl = document.getElementById("question");
const sendBtn = document.getElementById("send");
const clearBtn = document.getElementById("clear-btn");

chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
  const url = tabs[0]?.url || "";
  const match = url.match(/(?:v=|youtu\.be\/|shorts\/)([a-zA-Z0-9_-]{11})/);

  if (match && match[1]) {
    currentVideoId = match[1];
    statusDot.classList.add("online");
    statusText.textContent = `Connected • ${currentVideoId}`;
  } else {
    statusDot.classList.add("offline");
    statusText.textContent = "No YouTube video detected";
    sendBtn.disabled = true;
    inputEl.disabled = true;
    inputEl.placeholder = "Open a YouTube video first...";
  }
});

function renderMarkdown(text) {
  let html = text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");

  html = html.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/\*(.+?)\*/g, "<em>$1</em>");
  html = html.replace(/`([^`]+)`/g, "<code>$1</code>");

  const lines = html.split("\n");
  let output = [];
  let inList = false;

  for (let line of lines) {
    const bulletMatch = line.match(/^\s*[-*•]\s+(.*)/);
    const numMatch = line.match(/^\s*\d+\.\s+(.*)/);

    if (bulletMatch || numMatch) {
      if (!inList) {
        output.push("<ul>");
        inList = true;
      }
      output.push(`<li>${bulletMatch ? bulletMatch[1] : numMatch[1]}</li>`);
    } else {
      if (inList) {
        output.push("</ul>");
        inList = false;
      }
      if (line.trim() !== "") {
        output.push(`<p>${line}</p>`);
      }
    }
  }
  if (inList) output.push("</ul>");
  return output.join("");
}

function appendMessage(text, className, isMarkdown = false) {
  if (emptyState) emptyState.style.display = "none";

  const div = document.createElement("div");
  div.className = `msg ${className}`;

  if (isMarkdown) {
    div.innerHTML = renderMarkdown(text);
  } else {
    div.textContent = text;
  }

  chatBox.appendChild(div);
  chatBox.scrollTop = chatBox.scrollHeight;
  return div;
}

function appendTypingIndicator() {
  if (emptyState) emptyState.style.display = "none";

  const div = document.createElement("div");
  div.className = "msg bot";
  div.innerHTML = `<div class="typing"><span></span><span></span><span></span></div>`;
  chatBox.appendChild(div);
  chatBox.scrollTop = chatBox.scrollHeight;
  return div;
}

async function askQuestion(customQuestion = null) {
  const question = (customQuestion || inputEl.value).trim();
  if (!question || !currentVideoId) return;

  appendMessage(question, "user");
  if (!customQuestion) inputEl.value = "";
  sendBtn.disabled = true;

  const loadingBubble = appendTypingIndicator();

  try {
    const response = await fetch("http://localhost:8000/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ video_id: currentVideoId, question })
    });

    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Server error");

    loadingBubble.innerHTML = renderMarkdown(data.answer);
  } catch (err) {
    loadingBubble.textContent = `Error: ${err.message}`;
  } finally {
    sendBtn.disabled = false;
    inputEl.focus();
    chatBox.scrollTop = chatBox.scrollHeight;
  }
}

// Quick-action chips
document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    if (!sendBtn.disabled) {
      askQuestion(chip.getAttribute("data-q"));
    }
  });
});

clearBtn.addEventListener("click", async () => {
  chatBox.innerHTML = "";
  if (emptyState) {
    emptyState.style.display = "block";
    chatBox.appendChild(emptyState);
  }
  if (!currentVideoId) return;
  try {
    await fetch("http://localhost:8000/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ video_id: currentVideoId, question: "", clear_history: true })
    });
  } catch (e) {}
});

sendBtn.addEventListener("click", () => askQuestion());
inputEl.addEventListener("keypress", (e) => {
  if (e.key === "Enter") askQuestion();
});
