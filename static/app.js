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
    questionInput.focus();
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
