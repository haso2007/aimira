let sessionId = null;
let ws = null;
let mediaRecorder = null;
let chunks = [];
let stream = null;

const stateChip = document.getElementById("state-chip");
const networkChip = document.getElementById("network-chip");
const cloudChip = document.getElementById("cloud-chip");

const lightingScore = document.getElementById("lighting-score");
const poseScore = document.getElementById("pose-score");
const confidenceScore = document.getElementById("confidence-score");

const baseBar = document.getElementById("base-bar");
const browBar = document.getElementById("brow-bar");
const lipBar = document.getElementById("lip-bar");

const adviceList = document.getElementById("advice-list");
const holdToTalk = document.getElementById("hold-to-talk");
const textInput = document.getElementById("text-input");
const textSend = document.getElementById("text-send");

const transcriptLine = document.getElementById("transcript-line");
const replyLine = document.getElementById("reply-line");
const latencyLine = document.getElementById("latency-line");
const disclaimerLine = document.getElementById("disclaimer");

async function init() {
  await startSession();
  connectWebSocket();
  bindVoiceButton();
  bindDebugText();
  window.addEventListener("beforeunload", endSession);
}

async function startSession() {
  const res = await fetch("/session/start", { method: "POST" });
  const data = await res.json();
  sessionId = data.session_id;
}

async function endSession() {
  if (!sessionId) {
    return;
  }
  await fetch("/session/end", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId }),
    keepalive: true,
  });
}

function connectWebSocket() {
  const protocol = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${protocol}://${location.host}/ws/mirror`);
  ws.onmessage = (event) => {
    const message = JSON.parse(event.data);
    if (message.event === "vision_update") {
      updateVision(message.payload);
    }
    if (message.event === "advice_update") {
      renderAdvice(message.payload || []);
    }
    if (message.event === "system_state") {
      updateState(message.payload);
    }
  };
}

function updateVision(payload) {
  lightingScore.innerText = (payload.lighting_score ?? 0).toFixed(2);
  poseScore.innerText = (payload.pose_score ?? 0).toFixed(2);
  confidenceScore.innerText = (payload.confidence ?? 0).toFixed(2);
  baseBar.value = payload.base_evenness_score ?? 0;
  browBar.value = payload.brow_symmetry_score ?? 0;
  lipBar.value = payload.lip_overflow_score ?? 0;
}

function renderAdvice(cards) {
  adviceList.innerHTML = "";
  cards.forEach((card) => {
    const div = document.createElement("article");
    div.className = `advice-card ${card.level}`;
    div.innerHTML = `
      <p><strong>[${card.category}] ${card.level === "warn" ? "纠偏" : "提示"}</strong></p>
      <p>${card.message || ""}</p>
      <p>动作：${card.action_step || ""}</p>
    `;
    adviceList.appendChild(div);
  });
}

function updateState(payload) {
  stateChip.innerText = `state: ${payload.state}`;
  networkChip.innerText = `network: ${payload.network_ok ? "ok" : "down"}`;
  cloudChip.innerText = `cloud: ${payload.cloud_ok ? "ok" : "down"}`;
}

function bindVoiceButton() {
  holdToTalk.addEventListener("pointerdown", startRecording);
  holdToTalk.addEventListener("pointerup", stopRecording);
  holdToTalk.addEventListener("pointerleave", stopRecording);
}

async function startRecording() {
  if (!navigator.mediaDevices?.getUserMedia) {
    replyLine.innerText = "镜子：当前浏览器不支持录音。";
    return;
  }
  if (mediaRecorder?.state === "recording") {
    return;
  }
  stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  mediaRecorder = new MediaRecorder(stream);
  chunks = [];
  mediaRecorder.ondataavailable = (e) => chunks.push(e.data);
  mediaRecorder.start();
  holdToTalk.classList.add("listening");
  holdToTalk.innerText = "松开发送";
}

function stopRecording() {
  if (!mediaRecorder || mediaRecorder.state !== "recording") {
    return;
  }
  mediaRecorder.onstop = async () => {
    holdToTalk.classList.remove("listening");
    holdToTalk.innerText = "按住说话";
    const blob = new Blob(chunks, { type: "audio/webm" });
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
      stream = null;
    }
    await sendVoiceQuery({ audioBlob: blob });
  };
  mediaRecorder.stop();
}

function bindDebugText() {
  textSend.addEventListener("click", async () => {
    const text = textInput.value.trim();
    if (!text) {
      return;
    }
    await sendVoiceQuery({ transcript: text });
    textInput.value = "";
  });
}

async function sendVoiceQuery({ audioBlob = null, transcript = "" }) {
  if (!sessionId) {
    return;
  }
  const formData = new FormData();
  formData.append("session_id", sessionId);
  if (transcript) {
    formData.append("transcript", transcript);
  }
  if (audioBlob) {
    formData.append("audio_file", audioBlob, "query.webm");
  }

  try {
    const res = await fetch("/voice/query", {
      method: "POST",
      body: formData,
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "voice query failed");
    }
    const turn = data.chat_turn;
    transcriptLine.innerText = `你：${turn.transcript || "-"}`;
    replyLine.innerText = `镜子：${turn.reply_text || "-"}`;
    latencyLine.innerText = `延迟：${turn.latency_ms} ms`;
    disclaimerLine.innerText = data.disclaimer || disclaimerLine.innerText;
    playTts(data.tts_task || {});
  } catch (error) {
    replyLine.innerText = `镜子：${error.message}`;
  }
}

function playTts(ttsTask) {
  if (ttsTask.audio_base64 && ttsTask.mime_type) {
    const src = `data:${ttsTask.mime_type};base64,${ttsTask.audio_base64}`;
    const audio = new Audio(src);
    audio.play().catch(() => {});
    return;
  }
  if ("speechSynthesis" in window && ttsTask.text) {
    const utterance = new SpeechSynthesisUtterance(ttsTask.text);
    utterance.lang = "zh-CN";
    window.speechSynthesis.cancel();
    window.speechSynthesis.speak(utterance);
  }
}

init();

