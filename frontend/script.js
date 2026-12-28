// Same origin when FastAPI serves the page, otherwise the local backend
const API_URL = location.port === "8000" ? "" : "http://127.0.0.1:8000";

// ==========================================
// DOM ELEMENTS
// ==========================================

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
const compareBtn = document.getElementById("compare-btn");
const comparePanel = document.getElementById("compare");
const compareGrid = document.getElementById("compare-grid");
const resultBadge = document.getElementById("result-badge");

// ==========================================
// TOAST NOTIFICATION
// ==========================================

let toastTimer;

function showToast(message) {

    toast.textContent = message;

    toast.classList.add("show");

    clearTimeout(toastTimer);

    toastTimer = setTimeout(() => {
        toast.classList.remove("show");
    }, 2500);
}

// ==========================================
// LOADING BUTTON
// ==========================================

function setLoading(button, loading, originalText) {

    button.disabled = loading;

    button.innerHTML = loading
        ? "⏳ Processing..."
        : originalText;
}

// ==========================================
// API REQUEST HANDLER
// ==========================================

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

        throw new Error(
            data.detail ||
            data.message ||
            `API Error: ${response.status}`
        );

    }

    return data;
}

// ==========================================
// BACKEND CONNECTION STATUS
// ==========================================

let modelsLoaded = false;

async function checkBackend() {

    const statusText = document.getElementById("connection-status");

    const sidebarStatus = document.getElementById("sidebar-status");

    const backendStat = document.getElementById("backend-stat");

    try {

        const data = await apiRequest("/api/status");

        // Correctly matches your main.py response
        const isReady =
            data.status === "running" &&
            Array.isArray(data.loaded_models) &&
            data.loaded_models.length > 0;

        if (isReady) {

            statusText.textContent = "API Connected";

            sidebarStatus.textContent =
                `${data.loaded_models.length}/5 Models Loaded`;

            backendStat.textContent = "Online";

            if (!modelsLoaded) loadModels();

        } else {

            statusText.textContent = "Models Not Ready";

            sidebarStatus.textContent = "Check backend";

            backendStat.textContent = "Not Ready";

        }

    } catch (error) {

        statusText.textContent = "API Offline";

        sidebarStatus.textContent = "Disconnected";

        backendStat.textContent = "Offline";

    }

}

// ==========================================
// LOAD AVAILABLE MODELS
// ==========================================

async function loadModels() {

    try {

        const data = await apiRequest("/api/models");

        const models = data.models;

        if (!Array.isArray(models)) {
            throw new Error("Invalid model response.");
        }

        const selects = [
            modelSelect,
            generationModel
        ];

        selects.forEach(select => {

            const previousValue = select.value;

            select.innerHTML = "";

            models.forEach(model => {

                if (!model.available) return;

                const option = document.createElement("option");

                option.value = model.id;

                option.textContent = model.name;

                select.appendChild(option);

            });

            if (
                [...select.options].some(
                    option => option.value === previousValue
                )
            ) {
                select.value = previousValue;
            } else if (
                [...select.options].some(
                    option => option.value === "transformer"
                )
            ) {
                select.value = "transformer";
            }

        });

        modelsLoaded = true;

    } catch (error) {

        console.error("Model loading failed:", error);

    }

}

// ==========================================
// CHARACTER COUNTER
// ==========================================

inputText.addEventListener("input", () => {

    document.getElementById("char-count").textContent =
        `${inputText.value.length} characters`;

});

// ==========================================
// CLEAR INPUT
// ==========================================

document.getElementById("clear-input").addEventListener("click", () => {

    inputText.value = "";

    document.getElementById("char-count").textContent =
        "0 characters";

    predictionResults.innerHTML = "";

    predictionPlaceholder.style.display = "flex";

    predictionPlaceholder.querySelector("h3").textContent =
        "Waiting for your input";

    predictionPlaceholder.querySelector("p").textContent =
        "Your AI predictions will appear here.";

    predictionError.textContent = "";

    comparePanel.hidden = true;

    resultBadge.textContent = "LIVE OUTPUT";

});

// ==========================================
// NORMALIZE PREDICTIONS
// ==========================================

function normalizePredictions(data) {

    const predictions =
        data.predictions ??
        data.results;

    if (!Array.isArray(predictions)) {

        throw new Error(
            "Unexpected prediction response from backend."
        );

    }

    return predictions.map(item => {

        return {

            word: item.word ?? item.token ?? item.text ?? "",

            confidence: Number(
                item.confidence ??
                item.probability ??
                item.score ??
                0
            )

        };

    }).filter(item => item.word);

}

// ==========================================
// HELPERS
// ==========================================

function toPercent(value) {

    const percentage = value <= 1 ? value * 100 : value;

    return Math.max(0, Math.min(100, percentage));
}

function addWord(word) {

    inputText.value = `${inputText.value.trimEnd()} ${word}`.slice(0, 5000);

    inputText.dispatchEvent(new Event("input"));

    predictBtn.click();
}

// ==========================================
// DISPLAY PREDICTIONS
// ==========================================

function displayPredictions(predictions) {

    predictionResults.innerHTML = "";

    predictionPlaceholder.style.display = "none";

    if (!predictions.length) {

        predictionPlaceholder.style.display = "flex";

        predictionPlaceholder.querySelector("h3").textContent =
            "No predictions found";

        predictionPlaceholder.querySelector("p").textContent =
            "Try entering a different sentence.";

        return;

    }

    predictions.forEach((item, index) => {

        const percentage = toPercent(item.confidence);

        // Main prediction card
        const row = document.createElement("button");

        row.type = "button";

        // Special tokens such as <unk> cannot be appended
        const special = /^<.*>$/.test(item.word);

        row.disabled = special;

        row.title = special ? "Special token" : "Add this word to your text";

        row.addEventListener("click", () => addWord(item.word));

        row.className = "prediction-item";

        row.style.animationDelay = `${index * 70}ms`;

        // Prediction header
        const top = document.createElement("div");

        top.className = "prediction-top";

        const word = document.createElement("span");

        word.className = "prediction-word";

        word.textContent = `${index + 1}. ${item.word}`;

        const confidence = document.createElement("span");

        confidence.className = "prediction-confidence";

        confidence.textContent =
            `${percentage.toFixed(2)}%`;

        top.append(word, confidence);

        // Progress bar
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

// ==========================================
// NEXT WORD PREDICTION
// ==========================================

predictBtn.addEventListener("click", async () => {

    const text = inputText.value.trim();

    predictionError.textContent = "";

    if (predictBtn.disabled) return;

    if (!text) {

        predictionError.textContent =
            "Please enter some text first.";

        inputText.focus();

        return;

    }

    const originalText =
        '<span>✦</span> Predict Next Words <span class="button-arrow">→</span>';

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

        resultBadge.textContent =
            data.latency_ms != null ? `${data.latency_ms} ms` : "LIVE OUTPUT";


    } catch (error) {

        predictionError.textContent = error.message;

        console.error("Prediction error:", error);

    } finally {

        setLoading(predictBtn, false, originalText);

    }

});

inputText.addEventListener("keydown", event => {

    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {

        event.preventDefault();

        predictBtn.click();

    }

});

// ==========================================
// COMPARE ALL MODELS
// ==========================================

function element(tag, text, className = "") {

    const node = document.createElement(tag);

    node.textContent = text;

    node.className = className;

    return node;
}

function displayComparison(results) {

    compareGrid.innerHTML = "";

    const firstWords = {};

    results.forEach(result => {

        const card = element("div", "", "compare-card");

        card.append(element("h3", result.name));

        if (result.error) {

            card.append(element("small", result.error));

        } else {

            const predictions = normalizePredictions(result);

            card.append(element("small", `${result.latency_ms} ms`));

            predictions.forEach(item => {

                const row = element("div", "", "compare-row");

                row.append(
                    element("span", item.word),
                    element("strong", `${toPercent(item.confidence).toFixed(1)}%`)
                );

                card.append(row);

            });

            const first = predictions[0]?.word;

            if (first) firstWords[first] = (firstWords[first] || 0) + 1;

        }

        compareGrid.append(card);

    });

    const best = Object.entries(firstWords).sort((a, b) => b[1] - a[1])[0];

    document.getElementById("compare-summary").textContent =
        best && best[1] > 1
            ? `${best[1]} of ${results.length} models ranked "${best[0]}" first.`
            : "The models disagree on the top word.";

    comparePanel.hidden = false;

    comparePanel.scrollIntoView({ block: "nearest" });
}

compareBtn.addEventListener("click", async () => {

    const text = inputText.value.trim();

    predictionError.textContent = "";

    if (!text) {

        predictionError.textContent = "Please enter some text first.";

        inputText.focus();

        return;

    }

    const originalText = "⚖ Compare All Models";

    setLoading(compareBtn, true, originalText);

    try {

        const data = await apiRequest("/api/compare", {

            method: "POST",

            body: JSON.stringify({ text, top_k: Number(topKSelect.value) })

        });

        displayComparison(data.results);

    } catch (error) {

        predictionError.textContent = error.message;

    } finally {

        setLoading(compareBtn, false, originalText);

    }

});

// ==========================================
// WORD COUNT SLIDER
// ==========================================

wordCount.addEventListener("input", () => {

    wordCountValue.textContent = wordCount.value;

});

// ==========================================
// AI TEXT GENERATION
// ==========================================

generateBtn.addEventListener("click", async () => {

    const prompt = generationPrompt.value.trim();

    generationError.textContent = "";

    if (!prompt) {

        generationError.textContent =
            "Please enter a starting prompt.";

        generationPrompt.focus();

        return;

    }

    const originalText =
        '✨ Generate Text <span class="button-arrow">→</span>';

    setLoading(generateBtn, true, originalText);

    generatedText.textContent =
        "Generating text... Please wait.";

    try {

        const data = await apiRequest("/api/generate", {

            method: "POST",

            body: JSON.stringify({

                prompt: prompt,

                model: generationModel.value,

                max_new_words: Number(wordCount.value)

            })

        });

        const result = data.generated_text;

        if (typeof result !== "string") {

            throw new Error(
                "Unexpected text generation response from backend."
            );

        }

        generatedText.textContent = result;

        showToast("Text generated successfully!");

    } catch (error) {

        generatedText.textContent =
            "Unable to generate text.";

        generationError.textContent = error.message;

        console.error("Generation error:", error);

    } finally {

        setLoading(generateBtn, false, originalText);

    }

});

// ==========================================
// COPY GENERATED TEXT
// ==========================================

document.getElementById("copy-output").addEventListener(
    "click",
    async () => {

        const text = generatedText.textContent.trim();

        if (
            !text ||
            text.includes("Your generated text will appear here")
        ) {

            showToast("There is no generated text to copy.");

            return;

        }

        try {

            await navigator.clipboard.writeText(text);

            showToast("Text copied to clipboard!");

        } catch (error) {

            showToast("Clipboard access failed.");

        }

    }
);

// ==========================================
// DOWNLOAD, THEME, SIDEBAR
// ==========================================

document.getElementById("download-output").addEventListener("click", () => {

    const text = generatedText.textContent.trim();

    if (!text || generatedText.querySelector(".output-placeholder")) {

        showToast("There is no generated text to save.");

        return;

    }

    const link = document.createElement("a");

    link.href = URL.createObjectURL(new Blob([text], { type: "text/plain" }));

    link.download = "generated-text.txt";

    link.click();

    URL.revokeObjectURL(link.href);

});

function setTheme(theme) {

    document.documentElement.dataset.theme = theme;

    localStorage.setItem("theme", theme);
}

setTheme(
    localStorage.getItem("theme") ||
    (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light")
);

document.getElementById("theme-toggle").addEventListener("click", () => {

    setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");

});

document.querySelectorAll(".nav-item").forEach(item => {

    item.addEventListener("click", () => {

        document.querySelector(".nav-item.active")?.classList.remove("active");

        item.classList.add("active");

    });

});

// ==========================================
// INITIALIZE APPLICATION
// ==========================================

async function initializeApp() {

    await checkBackend();

}

// Initialize
initializeApp();

// Refresh backend status every 15 seconds
setInterval(checkBackend, 15000);