const conversation = document.querySelector("#conversation");
const welcome = document.querySelector("#welcome");
const messagesElement = document.querySelector("#messages");
const promptInput = document.querySelector("#prompt");
const sendButton = document.querySelector("#send");
const deviceLabel = document.querySelector("#device-label");
const sidebarDot = document.querySelector("#sidebar-dot");
const pillDot = document.querySelector(".pill-dot");

let messages = [];
let isSending = false;
let modelReady = false;

function updateSendButton() {
  sendButton.disabled = isSending || !modelReady || !promptInput.value.trim();
}

function addMessage(role, content) {
  const row = document.createElement("div");
  row.className = `message ${role}`;

  if (role === "assistant") {
    const avatar = document.createElement("div");
    avatar.className = "message-avatar";
    avatar.textContent = "q";
    row.append(avatar);
  }

  const text = document.createElement("div");
  text.className = "message-content";
  text.textContent = content;
  row.append(text);
  messagesElement.append(row);
  conversation.scrollTop = conversation.scrollHeight;
  return row;
}

function setModelStatus(status, device, error) {
  modelReady = status === "ready";
  document.querySelectorAll(".suggestion").forEach((button) => {
    button.disabled = !modelReady;
  });
  const labels = {
    loading: "Loading model…",
    ready: device === "cuda" ? "GPU ready" : "CPU ready",
    error: "Model unavailable",
  };
  deviceLabel.textContent = labels[status] || "Checking model…";
  sidebarDot.className = `connection-dot ${status}`;
  pillDot.className = `pill-dot ${status}`;
  if (status === "error") {
    deviceLabel.title = error || "Check the server terminal for details.";
  }
}

async function checkModelStatus() {
  try {
    const response = await fetch("/api/status");
    if (!response.ok) throw new Error("Status request failed");
    const data = await response.json();
    setModelStatus(data.status, data.device, data.error);
    if (data.status === "loading") window.setTimeout(checkModelStatus, 2500);
  } catch {
    setModelStatus("error", "cpu", "Could not reach the local model server.");
  }
}

function getRequestMessages() {
  const context = messages.slice(-20);
  while (context.length > 1 && context.reduce((size, item) => size + item.content.length, 0) > 12000) {
    context.shift();
  }
  if (context[0] && context[0].role === "assistant") context.shift();
  return context;
}

async function sendMessage(text = promptInput.value.trim()) {
  const content = text.trim();
  if (!content || isSending || !modelReady) return;

  welcome.hidden = true;
  messages.push({ role: "user", content });
  addMessage("user", content);
  promptInput.value = "";
  promptInput.style.height = "auto";
  isSending = true;
  updateSendButton();

  const typing = document.createElement("div");
  typing.className = "message assistant";
  typing.innerHTML = '<div class="message-avatar">q</div><div class="typing" aria-label="Qwen is responding"><span></span><span></span><span></span></div>';
  messagesElement.append(typing);
  conversation.scrollTop = conversation.scrollHeight;

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        messages: getRequestMessages(),
        max_new_tokens: 256,
      }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || `Request failed (${response.status})`);
    messages.push({ role: "assistant", content: data.reply });
    addMessage("assistant", data.reply || "(No text was returned.)");
  } catch (error) {
    addMessage("assistant", `I couldn't complete that request: ${error.message}`);
  } finally {
    typing.remove();
    isSending = false;
    updateSendButton();
    promptInput.focus();
  }
}

function clearConversation() {
  if (isSending) return;
  messages = [];
  messagesElement.replaceChildren();
  welcome.hidden = false;
  promptInput.value = "";
  promptInput.style.height = "auto";
  updateSendButton();
  promptInput.focus();
}

sendButton.addEventListener("click", () => sendMessage());
promptInput.addEventListener("input", () => {
  promptInput.style.height = "auto";
  promptInput.style.height = `${Math.min(promptInput.scrollHeight, 150)}px`;
  updateSendButton();
});
promptInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    sendMessage();
  }
});
document.querySelector("#new-chat").addEventListener("click", clearConversation);
document.querySelector("#clear-chat").addEventListener("click", clearConversation);
document.querySelectorAll(".suggestion").forEach((button) => {
  button.addEventListener("click", () => sendMessage(button.dataset.prompt));
});

updateSendButton();
checkModelStatus();
