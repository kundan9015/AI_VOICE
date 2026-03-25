const statusEl = document.getElementById("status");
const messagesEl = document.getElementById("messages");
const intentEl = document.getElementById("intent");
const confidenceEl = document.getElementById("confidence");

const textQuery = document.getElementById("textQuery");

const textAskBtn = document.getElementById("textAskBtn");
const voiceAskBtn = document.getElementById("voiceAskBtn");
const recordMicBtn = document.getElementById("recordMicBtn");

let micStream = null;
let audioContext = null;
let mediaSource = null;
let processorNode = null;
let recordedChunks = [];
let recordingSampleRate = 16000;
let recordedBlob = null;
let recordingTimerId = null;
let recordingCountdownId = null;
let isTimedRecording = false;
const AUTO_RECORD_SECONDS = 6;
let lastOrderId = null;

function extractOrderId(text) {
  const match = String(text || "").toUpperCase().match(/\bORD-\d{5}\b/);
  return match ? match[0] : null;
}

function withOrderContext(text) {
  const trimmed = String(text || "").trim();
  const found = extractOrderId(trimmed);
  if (found) {
    lastOrderId = found;
    return trimmed;
  }
  if (!lastOrderId) return trimmed;
  return `${trimmed} for order ${lastOrderId}`;
}

function setStatus(message, isError = false) {
  statusEl.textContent = message;
  statusEl.style.color = isError ? "#b91c1c" : "#0f766e";
}

function speakText(text) {
  if (!text || !("speechSynthesis" in window)) return;
  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.lang = "en-US";
  utterance.rate = 1;
  utterance.pitch = 1;
  window.speechSynthesis.speak(utterance);
}

function addMessage(text, type) {
  const bubble = document.createElement("div");
  bubble.className = `bubble ${type}`;
  bubble.textContent = text;
  messagesEl.appendChild(bubble);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function resetOutput() {
  messagesEl.innerHTML = "";
  intentEl.textContent = "-";
  confidenceEl.textContent = "-";
  addMessage("Hello, send your question as text or voice.", "bot");
  setStatus("Ready.");
}

function floatTo16BitPCM(float32Array) {
  const buffer = new ArrayBuffer(float32Array.length * 2);
  const view = new DataView(buffer);
  let offset = 0;
  for (let i = 0; i < float32Array.length; i += 1) {
    const s = Math.max(-1, Math.min(1, float32Array[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }
  return view;
}

function encodeWav(samples, sampleRate) {
  const pcmView = floatTo16BitPCM(samples);
  const wavBuffer = new ArrayBuffer(44 + pcmView.byteLength);
  const view = new DataView(wavBuffer);

  const writeString = (offset, str) => {
    for (let i = 0; i < str.length; i += 1) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeString(0, "RIFF");
  view.setUint32(4, 36 + pcmView.byteLength, true);
  writeString(8, "WAVE");
  writeString(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeString(36, "data");
  view.setUint32(40, pcmView.byteLength, true);

  for (let i = 0; i < pcmView.byteLength; i += 1) {
    view.setUint8(44 + i, pcmView.getUint8(i));
  }
  return new Blob([view], { type: "audio/wav" });
}

function mergeChunks(chunks) {
  const totalLength = chunks.reduce((acc, item) => acc + item.length, 0);
  const merged = new Float32Array(totalLength);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.length;
  }
  return merged;
}

function cleanupRecordingSession() {
  if (processorNode) {
    processorNode.disconnect();
  }
  if (mediaSource) {
    mediaSource.disconnect();
  }
  if (micStream) {
    micStream.getTracks().forEach((track) => track.stop());
  }
  if (audioContext) {
    audioContext.close();
  }
  processorNode = null;
  mediaSource = null;
  micStream = null;
  audioContext = null;
}

async function startTimedRecording() {
  if (isTimedRecording) {
    return;
  }
  try {
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, sampleRate: 16000, echoCancellation: true, noiseSuppression: true },
    });
    audioContext = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 16000 });
    recordingSampleRate = audioContext.sampleRate;
    mediaSource = audioContext.createMediaStreamSource(micStream);
    processorNode = audioContext.createScriptProcessor(4096, 1, 1);

    recordedChunks = [];
    recordedBlob = null;
    processorNode.onaudioprocess = (event) => {
      const input = event.inputBuffer.getChannelData(0);
      recordedChunks.push(new Float32Array(input));
    };

    mediaSource.connect(processorNode);
    processorNode.connect(audioContext.destination);

    isTimedRecording = true;
    recordMicBtn.disabled = true;
    let secondsLeft = AUTO_RECORD_SECONDS;
    setStatus(`Recording... ${secondsLeft}s left`);

    recordingCountdownId = setInterval(() => {
      secondsLeft -= 1;
      if (secondsLeft > 0) {
        setStatus(`Recording... ${secondsLeft}s left`);
      }
    }, 1000);

    recordingTimerId = setTimeout(() => {
      stopTimedRecording();
    }, AUTO_RECORD_SECONDS * 1000);
  } catch (error) {
    setStatus("Microphone access failed. Please allow browser permission.", true);
    cleanupRecordingSession();
    isTimedRecording = false;
    recordMicBtn.disabled = false;
  }
}

async function stopTimedRecording() {
  if (!processorNode || !audioContext || !micStream) {
    setStatus("Microphone recording is not active.", true);
    return;
  }

  if (recordingTimerId) {
    clearTimeout(recordingTimerId);
    recordingTimerId = null;
  }
  if (recordingCountdownId) {
    clearInterval(recordingCountdownId);
    recordingCountdownId = null;
  }
  cleanupRecordingSession();

  const merged = mergeChunks(recordedChunks);
  isTimedRecording = false;
  recordMicBtn.disabled = false;
  if (merged.length === 0) {
    setStatus("No audio captured. Please try again.", true);
    return;
  }

  recordedBlob = encodeWav(merged, recordingSampleRate);
  setStatus("Voice clip captured. Sending...");
  await askFromVoice();
}

async function askFromText(rawText) {
  const text = (rawText || "").trim();
  if (!text) {
    setStatus("Please enter query first.", true);
    return;
  }
  const contextualText = withOrderContext(text);
  addMessage(text, "user");
  textQuery.value = "";

  setStatus("Thinking and generating response...");
  try {
    const intentRes = await fetch("/predict-intent", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: contextualText }),
    });
    if (!intentRes.ok) {
      throw new Error("Failed to detect intent");
    }
    const intentData = await intentRes.json();

    const responseRes = await fetch("/generate-response", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: contextualText, intent: intentData.intent }),
    });
    if (!responseRes.ok) {
      throw new Error("Failed to generate response");
    }
    const responseData = await responseRes.json();

    intentEl.textContent = intentData.intent || "unknown";
    confidenceEl.textContent = String(intentData.confidence ?? "-");
    const reply = responseData.response_text || "No response";
    addMessage(reply, "bot");
    speakText(reply);
    setStatus("Response ready.");
  } catch (error) {
    setStatus(error.message || "Request failed", true);
  }
}

async function askFromVoice() {
  const fileInput = document.getElementById("audioFile");
  const selectedFile = fileInput.files && fileInput.files.length > 0 ? fileInput.files[0] : null;
  if (!selectedFile && !recordedBlob) {
    setStatus("Please choose an audio file.", true);
    return;
  }

  const form = new FormData();
  if (selectedFile) {
    form.append("file", selectedFile);
  } else {
    form.append("file", new File([recordedBlob], "mic_recording.wav", { type: "audio/wav" }));
  }

  setStatus("Uploading voice query...");
  try {
    const transcribeRes = await fetch("/transcribe", { method: "POST", body: form });
    if (!transcribeRes.ok) {
      throw new Error("Transcription failed");
    }
    const transcribeData = await transcribeRes.json();
    const transcript = (transcribeData.transcript || "").trim();
    if (!transcript) {
      throw new Error("Could not capture a clear voice query");
    }
    const contextualTranscript = withOrderContext(transcript);
    addMessage(`You (voice): ${transcript}`, "user");

    const intentRes = await fetch("/predict-intent", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: contextualTranscript }),
    });
    if (!intentRes.ok) {
      throw new Error("Intent detection failed");
    }
    const intentData = await intentRes.json();

    const responseRes = await fetch("/generate-response", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: contextualTranscript, intent: intentData.intent }),
    });
    if (!responseRes.ok) {
      throw new Error("Response generation failed");
    }
    const responseData = await responseRes.json();

    intentEl.textContent = intentData.intent || "unknown";
    confidenceEl.textContent = String(intentData.confidence ?? "-");
    const reply = responseData.response_text || "No response";
    addMessage(reply, "bot");
    speakText(reply);
    setStatus("Voice response ready.");
  } catch (error) {
    setStatus(error.message || "Voice request failed", true);
  }
}

textAskBtn.addEventListener("click", () => askFromText(textQuery.value));
textQuery.addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    event.preventDefault();
    askFromText(textQuery.value);
  }
});
voiceAskBtn.addEventListener("click", askFromVoice);
recordMicBtn.addEventListener("click", startTimedRecording);

resetOutput();
