
const API_URL = "http://127.0.0.1:8000";

// DOM elements
const inputText = document.getElementById("input-text");
const modelSelect = document.getElementById("model-select");
const topKSelect = document.getElementById("top-k");
const predictBtn = document.getElementById("predict-btn");

const predictionResults = document.getElementById("prediction-results");
const predictionPlaceholder = document.getElementById("prediction-placeholder");
const predictionError = document.getElementById("prediction-error");

const generationPrompt = document.getElementById("generation-prompt");
const generationModel = document.getElementById("generation-model");
const wordCount = document.getElementById("word-count");
const wordCountValue = document.getElementById("word-count-value");
const generateBtn = document.getElementById("generate-btn");
const generatedText = document.getElementById("generated-text");
const generationError = document.getElementById("generation-error");

const toast = document.getElementById("toast");

// Helpers
function showToast(message) {
    toast.textContent = message;
    toast.classList.add("show");

    setTimeout(() => {
        toast.classList.remove("show");
    }, 2500);
}

function setLoading(button, loading, originalText) {
    button.disabled = loading;
    button.innerHTML = loading
        ? "⏳ Processing..."
        : originalText;
}

async function apiRequest(endpoint, options = {}) {
    const response = await fetch(`${API_URL}${endpoint}`, {
        ...options,
        headers: {
            "Content-Type": "application/json",
            ...(options.headers || {})
        }
    });

    const data = await response.json().catch(() => ({}));

    if (!response.ok) {
        throw new Error(data.detail || data.message || `API error: ${response.status}`);
    }

    return data;
}

// Backend connection
async function checkBackend() {
    const statusText = document.getElementById("connection-status");
    const sidebarStatus = document.getElementById("sidebar-status");
    const backendStat = document.getElementById("backend-stat");

    try {
        const data = await apiRequest("/api/status");

        const isReady =
            data.status === "ok" ||
            data.status === "success" ||
            data.status === "ready";

        statusText.textContent = isReady ? "API Connected" : "API Available";
        sidebarStatus.textContent = isReady ? "Connected" : "Check models";
        backendStat.textContent = isReady ? "Online" : "Available";

    } catch (error) {
        statusText.textContent = "API Offline";
        sidebarStatus.textContent = "Disconnected";
        backendStat.textContent = "Offline";
    }
}

// Character counter
inputText.addEventListener("input", () => {
    document.getElementById("char-count").textContent =
        `${inputText.value.length} characters`;
});

// Clear input
document.getElementById("clear-input").addEventListener("click", () => {
    inputText.value = "";
    document.getElementById("char-count").textContent = "0 characters";
    predictionResults.innerHTML = "";
    predictionPlaceholder.style.display = "flex";
    predictionError.textContent = "";
});

// Normalize prediction response
function normalizePredictions(data) {
    let predictions = data.predictions ?? data.results ?? data;

    if (!Array.isArray(predictions)) {
        throw new Error("Unexpected prediction response from backend.");
    }

    return predictions.map(item => {
        if (typeof item === "string") {
            return { word: item, confidence: 0 };
        }

        return {
            word: item.word ?? item.token ?? item.text ?? "",
            confidence: Number(
                item.confidence ?? item.probability ?? item.score ?? 0
            )
        };
    }).filter(item => item.word);
}

// Display prediction results
function displayPredictions(predictions) {
    predictionResults.innerHTML = "";
    predictionPlaceholder.style.display = "none";

    if (!predictions.length) {
        predictionPlaceholder.style.display = "flex";
        predictionPlaceholder.querySelector("h3").textContent = "No predictions found";
        predictionPlaceholder.querySelector("p").textContent = "Try entering a different sentence.";
        return;
    }

    predictions.forEach((item, index) => {
        let percentage = item.confidence;

        // Support either probability (0-1) or percentage (0-100)
        if (percentage <= 1) {
            percentage *= 100;
        }

        percentage = Math.max(0, Math.min(100, percentage));

        const row = document.createElement("div");
        row.className = "prediction-item";
        row.style.animationDelay = `${index * 70}ms`;

        const top = document.createElement("div");
        top.className = "prediction-top";

        const word = document.createElement("span");
        word.className = "prediction-word";
        word.textContent = `${index + 1}. ${item.word}`;

        const confidence = document.createElement("span");
        confidence.className = "prediction-confidence";
        confidence.textContent = `${percentage.toFixed(2)}%`;

        top.append(word, confidence);

        const track = document.createElement("div");
        track.className = "progress-track";

        const fill = document.createElement("div");
        fill.className = "progress-fill";
        fill.style.width = `${percentage}%`;

        track.appendChild(fill);
        row.append(top, track);
        predictionResults.appendChild(row);
    });
}

// Predict next word
predictBtn.addEventListener("click", async () => {
    const text = inputText.value.trim();

    predictionError.textContent = "";

    if (!text) {
        predictionError.textContent = "Please enter some text first.";
        inputText.focus();
        return;
    }

    const originalText = '<span>✦</span> Predict Next Words <span class="button-arrow">→</span>';
    setLoading(predictBtn, true, originalText);

    try {
        const data = await apiRequest("/api/predict", {
            method: "POST",
            body: JSON.stringify({
                text: text,
                model: modelSelect.value,
                top_k: Number(topKSelect.value)
            })
        });

        const predictions = normalizePredictions(data);
        displayPredictions(predictions);
        showToast("Predictions generated successfully!");

    } catch (error) {
        predictionError.textContent = error.message;
    } finally {
        setLoading(predictBtn, false, originalText);
    }
});

// Word count slider
wordCount.addEventListener("input", () => {
    wordCountValue.textContent = wordCount.value;
});

// Generate text
generateBtn.addEventListener("click", async () => {
    const prompt = generationPrompt.value.trim();

    generationError.textContent = "";

    if (!prompt) {
        generationError.textContent = "Please enter a starting prompt.";
        generationPrompt.focus();
        return;
    }

    const originalText = '✨ Generate Text <span class="button-arrow">→</span>';
    setLoading(generateBtn, true, originalText);

    generatedText.textContent = "Generating text... Please wait.";

    try {
        const data = await apiRequest("/api/generate", {
            method: "POST",
            body: JSON.stringify({
                prompt: prompt,
                model: generationModel.value,
                max_new_words: Number(wordCount.value)
            })
        });

        const result =
            data.generated_text ??
            data.text ??
            data.result;

        if (typeof result !== "string") {
            throw new Error("Unexpected text generation response from backend.");
        }

        generatedText.textContent = result;
        showToast("Text generated successfully!");

    } catch (error) {
        generatedText.textContent = "Unable to generate text.";
        generationError.textContent = error.message;
    } finally {
        setLoading(generateBtn, false, originalText);
    }
});

// Copy generated text
document.getElementById("copy-output").addEventListener("click", async () => {
    const text = generatedText.textContent.trim();

    if (!text || text.includes("Your generated text will appear here")) {
        showToast("There is no generated text to copy.");
        return;
    }

    try {
        await navigator.clipboard.writeText(text);
        showToast("Text copied to clipboard!");
    } catch {
        showToast("Clipboard access failed.");
    }
});

// Initial setup
checkBackend();
setInterval(checkBackend, 15000);