const themeToggle = document.querySelector("#theme-toggle");
const themeColorMeta = document.querySelector('meta[name="theme-color"]');
const savedTheme = window.localStorage.getItem("medscriber-theme");

if (savedTheme === "light") {
  document.documentElement.dataset.theme = "light";
}

function updateThemeControl() {
  const isDark = document.documentElement.dataset.theme === "dark";
  themeToggle.textContent = isDark ? "Light mode" : "Dark mode";
  themeToggle.setAttribute("aria-label", `Switch to ${isDark ? "light" : "dark"} mode`);
  themeToggle.setAttribute("aria-pressed", String(isDark));
  themeColorMeta.content = isDark ? "#0c1220" : "#f5f8fc";
}

updateThemeControl();
themeToggle.addEventListener("click", () => {
  const nextTheme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = nextTheme;
  window.localStorage.setItem("medscriber-theme", nextTheme);
  updateThemeControl();
});

const form = document.querySelector("#chat-form");
const questionInput = document.querySelector("#question");
const sendButton = document.querySelector("#send-button");
const messages = document.querySelector("#messages");
const conversationHistory = [];
const MAX_HISTORY_MESSAGES = 20;

function addMessage(text, role, pending = false) {
  const article = document.createElement("article");
  article.className = `message ${role}-message${pending ? " pending" : ""}`;

  if (role === "assistant") {
    const avatar = document.createElement("span");
    avatar.className = "avatar";
    avatar.setAttribute("aria-hidden", "true");
    const image = document.createElement("img");
    image.src = "/static/physician-avatar.svg";
    image.alt = "";
    avatar.append(image);
    article.append(avatar);
  }

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  const paragraph = document.createElement("p");
  paragraph.textContent = text;
  bubble.append(paragraph);
  article.append(bubble);
  messages.append(article);
  messages.scrollTop = messages.scrollHeight;
  return article;
}

async function readAnswerStream(response, output) {
  if (!response.body) {
    throw new Error("Streaming is unavailable in this browser.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let receivedDone = false;

  while (!receivedDone) {
    const { value, done } = await reader.read();
    buffer += decoder.decode(value, { stream: !done });
    const frames = buffer.split(/\r?\n\r?\n/);
    buffer = frames.pop() || "";

    for (const frame of frames) {
      const data = frame
        .split(/\r?\n/)
        .filter((line) => line.startsWith("data:"))
        .map((line) => line.slice(5).trimStart())
        .join("\n");
      if (!data) {
        continue;
      }

      const event = JSON.parse(data);
      if (event.error) {
        throw new Error(event.error);
      }
      if (typeof event.token === "string") {
        output.textContent += event.token;
        messages.scrollTop = messages.scrollHeight;
      }
      if (event.done === true) {
        receivedDone = true;
        break;
      }
    }

    if (done && !receivedDone) {
      throw new Error("The answer stream ended unexpectedly. Check the Flask server logs.");
    }
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = questionInput.value.trim();
  if (!question) {
    questionInput.focus();
    return;
  }

  addMessage(question, "user");
  questionInput.value = "";
  questionInput.style.height = "auto";
  sendButton.disabled = true;
  const pendingMessage = addMessage("Searching the reference material…", "assistant", true);

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, history: conversationHistory }),
    });
    if (!response.ok) {
      const result = await response.json().catch(() => ({}));
      throw new Error(result.error || "The request failed. Check the Flask server logs.");
    }

    pendingMessage.remove();
    const answerMessage = addMessage("", "assistant");
    const answer = answerMessage.querySelector("p");
    await readAnswerStream(response, answer);
    conversationHistory.push(
      { role: "user", content: question },
      { role: "assistant", content: answer.textContent },
    );
    if (conversationHistory.length > MAX_HISTORY_MESSAGES) {
      conversationHistory.splice(0, conversationHistory.length - MAX_HISTORY_MESSAGES);
    }
  } catch (error) {
    pendingMessage.remove();
    addMessage(error.message || "Something went wrong. Please try again.", "assistant");
  } finally {
    sendButton.disabled = false;
    if (!chatWidget.hidden) questionInput.focus();
  }
});

questionInput.addEventListener("input", () => {
  questionInput.style.height = "auto";
  questionInput.style.height = `${Math.min(questionInput.scrollHeight, 160)}px`;
});

questionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

const chatWidget = document.querySelector("#chat-widget");
const chatLauncher = document.querySelector("#chat-launcher");
const chatCloseButton = document.querySelector("#chat-close");

function setChatOpen(open) {
  chatWidget.hidden = !open;
  chatLauncher.setAttribute("aria-expanded", String(open));
  chatLauncher.setAttribute("aria-label", `${open ? "Close" : "Open"} reference chat`);
  if (open) {
    messages.scrollTop = messages.scrollHeight;
    questionInput.focus();
  } else {
    chatLauncher.focus();
  }
}

chatLauncher.addEventListener("click", () => setChatOpen(chatWidget.hidden));
chatCloseButton.addEventListener("click", () => setChatOpen(false));
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !chatWidget.hidden) setChatOpen(false);
});

const scribeForm = document.querySelector("#scribe-form");
const audioFileInput = document.querySelector("#audio-file");
const templateInput = document.querySelector("#template");
const recordButton = document.querySelector("#record-button");
const recordingStatus = document.querySelector("#recording-status");
const scribeButton = document.querySelector("#scribe-button");
const scribeResult = document.querySelector("#scribe-result");
const scribeNote = document.querySelector("#scribe-note");
const scribeTranscript = document.querySelector("#scribe-transcript");
const copyNoteButton = document.querySelector("#copy-note-button");
let mediaRecorder = null;
let recordedChunks = [];
let recordedBlob = null;

recordButton.addEventListener("click", async () => {
  if (mediaRecorder && mediaRecorder.state !== "inactive") {
    mediaRecorder.stop();
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const preferredType = ["audio/webm", "audio/mp4", "audio/mpeg"].find(
      (type) => MediaRecorder.isTypeSupported(type),
    );
    mediaRecorder = preferredType
      ? new MediaRecorder(stream, { mimeType: preferredType })
      : new MediaRecorder(stream);
    recordedChunks = [];
    mediaRecorder.addEventListener("dataavailable", (event) => {
      if (event.data.size > 0) recordedChunks.push(event.data);
    });
    mediaRecorder.addEventListener("stop", () => {
      recordedBlob = new Blob(recordedChunks, { type: mediaRecorder.mimeType });
      audioFileInput.value = "";
      recordingStatus.textContent = "Recording ready";
      recordButton.textContent = "Record again";
      stream.getTracks().forEach((track) => track.stop());
    });
    mediaRecorder.start();
    recordButton.textContent = "Stop recording";
    recordingStatus.textContent = "Recording…";
  } catch (error) {
    recordingStatus.textContent = "Microphone access is unavailable.";
  }
});

audioFileInput.addEventListener("change", () => {
  recordedBlob = null;
  recordingStatus.textContent = audioFileInput.files.length
    ? audioFileInput.files[0].name
    : "No recording selected";
});

scribeForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const template = templateInput.value.trim();
  const uploadedFile = audioFileInput.files[0];

  if (!uploadedFile && !recordedBlob) {
    recordingStatus.textContent = "Upload or record audio before generating.";
    return;
  }
  if (!template) {
    templateInput.focus();
    return;
  }

  scribeButton.disabled = true;
  scribeButton.textContent = "Generating note…";
  scribeResult.hidden = true;

  const formData = new FormData();
  formData.set("template", template);
  if (uploadedFile) {
    formData.set("audio", uploadedFile);
  } else {
    const extension = recordedBlob.type.includes("mp4") ? "m4a" : "webm";
    formData.set("audio", recordedBlob, `physician-recording.${extension}`);
  }

  try {
    const response = await fetch("/api/scribe", {
      method: "POST",
      body: formData,
    });
    const result = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(result.error || "Scribing failed.");
    }
    scribeNote.textContent = result.note;
    scribeTranscript.textContent = result.transcript;
    scribeResult.hidden = false;
  } catch (error) {
    scribeTranscript.textContent = "";
    scribeNote.textContent = error.message || "Scribing failed.";
    scribeResult.hidden = false;
  } finally {
    scribeButton.disabled = false;
    scribeButton.textContent = "Generate scribe note";
  }
});

copyNoteButton.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(scribeNote.textContent);
    copyNoteButton.textContent = "Copied";
    window.setTimeout(() => {
      copyNoteButton.textContent = "Copy note";
    }, 1400);
  } catch {
    copyNoteButton.textContent = "Copy failed";
  }
});
