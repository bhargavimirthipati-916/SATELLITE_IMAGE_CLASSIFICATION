/**
 * Client-side logic for Satellite Image Classification UI.
 * Connects image preview, validation, and live Flask POST /predict requests.
 */

const ALLOWED_EXTENSIONS = new Set(["jpg", "jpeg", "png"]);
const MAX_FILE_SIZE_BYTES = 16 * 1024 * 1024;

function formatFileSize(bytes) {
    if (bytes < 1024) {
        return `${bytes} B`;
    }
    if (bytes < 1024 * 1024) {
        return `${(bytes / 1024).toFixed(1)} KB`;
    }
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function getFileExtension(filename) {
    const parts = filename.split(".");
    return parts.length > 1 ? parts.pop().toLowerCase() : "";
}

document.addEventListener("DOMContentLoaded", () => {
    const uploadForm = document.getElementById("upload-form");
    const dropZone = document.getElementById("drop-zone");
    const imageInput = document.getElementById("image-input");
    const fileMeta = document.getElementById("file-meta");
    const fileNameEl = document.getElementById("file-name");
    const fileSizeEl = document.getElementById("file-size");
    const previewContainer = document.getElementById("preview-container");
    const imagePreview = document.getElementById("image-preview");
    const errorAlert = document.getElementById("error-alert");
    const predictBtn = document.getElementById("predict-btn");
    const clearBtn = document.getElementById("clear-btn");

    const modelStatusBadge = document.getElementById("model-status-badge");
    const predictionModelTag = document.getElementById("prediction-model-tag");
    const resultEmpty = document.getElementById("result-empty");
    const loadingIndicator = document.getElementById("loading-indicator");
    const resultContent = document.getElementById("result-content");
    const predictedClassEl = document.getElementById("predicted-class");
    const predictedConfidenceEl = document.getElementById("predicted-confidence");
    const primaryConfidenceBar = document.getElementById("primary-confidence-bar");
    const topPredictionsList = document.getElementById("top-predictions-list");
    const predictionMetaEl = document.getElementById("prediction-meta");

    if (!uploadForm || !imageInput || !predictBtn) {
        return;
    }

    let selectedFile = null;
    let isPredicting = false;

    function showError(message) {
        if (!errorAlert) {
            return;
        }
        errorAlert.textContent = message;
        errorAlert.classList.remove("hidden");
    }

    function clearError() {
        if (!errorAlert) {
            return;
        }
        errorAlert.textContent = "";
        errorAlert.classList.add("hidden");
    }

    function resetResultView() {
        resultContent?.classList.add("hidden");
        loadingIndicator?.classList.add("hidden");
        predictionModelTag?.classList.add("hidden");
        resultEmpty?.classList.remove("hidden");
        if (topPredictionsList) {
            topPredictionsList.innerHTML = "";
        }
    }

    function setLoadingState(loading) {
        isPredicting = loading;
        predictBtn.disabled = loading || !selectedFile;
        if (clearBtn) {
            clearBtn.disabled = loading || (!selectedFile && errorAlert?.classList.contains("hidden"));
        }
        predictBtn.textContent = loading ? "Predicting..." : "Predict";

        if (loading) {
            resultEmpty?.classList.add("hidden");
            resultContent?.classList.add("hidden");
            loadingIndicator?.classList.remove("hidden");
        } else {
            loadingIndicator?.classList.add("hidden");
        }
    }

    function handleSelectedFile(file) {
        clearError();
        resetResultView();

        if (!file) {
            selectedFile = null;
            fileMeta?.classList.add("hidden");
            previewContainer?.classList.add("hidden");
            predictBtn.disabled = true;
            if (clearBtn) {
                clearBtn.disabled = true;
            }
            return;
        }

        const ext = getFileExtension(file.name);
        if (!ALLOWED_EXTENSIONS.has(ext)) {
            selectedFile = null;
            imageInput.value = "";
            fileMeta?.classList.add("hidden");
            previewContainer?.classList.add("hidden");
            predictBtn.disabled = true;
            if (clearBtn) {
                clearBtn.disabled = false;
            }
            showError("Unsupported file format. Please upload a JPG, JPEG, or PNG image.");
            return;
        }

        if (file.size === 0) {
            selectedFile = null;
            imageInput.value = "";
            fileMeta?.classList.add("hidden");
            previewContainer?.classList.add("hidden");
            predictBtn.disabled = true;
            if (clearBtn) {
                clearBtn.disabled = false;
            }
            showError("The selected image file is empty.");
            return;
        }

        if (file.size > MAX_FILE_SIZE_BYTES) {
            selectedFile = null;
            imageInput.value = "";
            fileMeta?.classList.add("hidden");
            previewContainer?.classList.add("hidden");
            predictBtn.disabled = true;
            if (clearBtn) {
                clearBtn.disabled = false;
            }
            showError("File exceeds the 16 MB upload limit.");
            return;
        }

        selectedFile = file;
        if (fileNameEl) {
            fileNameEl.textContent = file.name;
        }
        if (fileSizeEl) {
            fileSizeEl.textContent = formatFileSize(file.size);
        }
        fileMeta?.classList.remove("hidden");

        const reader = new FileReader();
        reader.onload = (event) => {
            if (imagePreview && typeof event.target?.result === "string") {
                imagePreview.onload = () => {
                    previewContainer?.classList.remove("hidden");
                    predictBtn.disabled = false;
                    if (clearBtn) {
                        clearBtn.disabled = false;
                    }
                };
                imagePreview.onerror = () => {
                    selectedFile = null;
                    previewContainer?.classList.add("hidden");
                    predictBtn.disabled = true;
                    showError("Could not preview this file. It may be corrupted or not a valid image.");
                };
                imagePreview.src = event.target.result;
            }
        };
        reader.onerror = () => {
            selectedFile = null;
            predictBtn.disabled = true;
            showError("Failed to read the selected file.");
        };
        reader.readAsDataURL(file);
    }

    function renderPrediction(payload) {
        if (!payload || typeof payload.predicted_class !== "string") {
            showError("Unexpected response format from the server.");
            resultEmpty?.classList.remove("hidden");
            return;
        }

        const confidencePercent = Number(payload.confidence_percent ?? (Number(payload.confidence || 0) * 100));
        const clampedPercent = Math.max(0, Math.min(100, confidencePercent));

        if (predictedClassEl) {
            predictedClassEl.textContent = payload.predicted_class;
        }
        if (predictedConfidenceEl) {
            predictedConfidenceEl.textContent = `${clampedPercent.toFixed(2)}% confidence`;
        }
        if (primaryConfidenceBar) {
            primaryConfidenceBar.style.width = `${clampedPercent.toFixed(2)}%`;
        }

        if (predictionModelTag && payload.model) {
            predictionModelTag.textContent = payload.model;
            predictionModelTag.classList.remove("hidden");
        }

        if (topPredictionsList) {
            topPredictionsList.innerHTML = "";
            const topThree = Array.isArray(payload.top_predictions) ? payload.top_predictions.slice(0, 3) : [];

            topThree.forEach((entry, index) => {
                const li = document.createElement("li");
                li.className = "top-prediction-item";

                const header = document.createElement("div");
                header.className = "top-prediction-header";

                const nameSpan = document.createElement("span");
                nameSpan.className = "top-prediction-name";
                nameSpan.textContent = `#${index + 1} ${entry.class_name}`;

                const pctValue = Number(entry.confidence_percent ?? (Number(entry.confidence || 0) * 100));
                const scoreSpan = document.createElement("span");
                scoreSpan.className = "top-prediction-score";
                scoreSpan.textContent = `${pctValue.toFixed(2)}%`;

                header.appendChild(nameSpan);
                header.appendChild(scoreSpan);

                const track = document.createElement("div");
                track.className = "mini-track";

                const fill = document.createElement("div");
                fill.className = "mini-fill";
                fill.style.width = `${Math.max(0, Math.min(100, pctValue)).toFixed(2)}%`;
                track.appendChild(fill);

                li.appendChild(header);
                li.appendChild(track);
                topPredictionsList.appendChild(li);
            });
        }

        if (predictionMetaEl) {
            const filenameText = payload.filename ? `Image: ${payload.filename}` : "";
            const modelText = payload.model ? `Model: ${payload.model}` : "";
            predictionMetaEl.textContent = [filenameText, modelText].filter(Boolean).join(" • ");
        }

        resultEmpty?.classList.add("hidden");
        resultContent?.classList.remove("hidden");
    }

    async function checkModelHealth() {
        if (!modelStatusBadge) {
            return;
        }
        try {
            const response = await fetch("/health");
            const data = await response.json();
            modelStatusBadge.classList.remove("status-checking", "status-ready", "status-degraded");
            if (response.ok && data.model_ready) {
                modelStatusBadge.classList.add("status-ready");
                modelStatusBadge.textContent = `Model Ready • ${data.architecture || "mobilenet_v2"}`;
            } else {
                modelStatusBadge.classList.add("status-degraded");
                modelStatusBadge.textContent = "Model Unavailable";
            }
        } catch (_error) {
            modelStatusBadge.classList.remove("status-checking", "status-ready");
            modelStatusBadge.classList.add("status-degraded");
            modelStatusBadge.textContent = "Server Status Unknown";
        }
    }

    imageInput.addEventListener("change", () => {
        handleSelectedFile(imageInput.files?.[0] || null);
    });

    if (dropZone) {
        ["dragenter", "dragover"].forEach((eventName) => {
            dropZone.addEventListener(eventName, (event) => {
                event.preventDefault();
                event.stopPropagation();
                dropZone.classList.add("drag-active");
            });
        });

        ["dragleave", "drop"].forEach((eventName) => {
            dropZone.addEventListener(eventName, (event) => {
                event.preventDefault();
                event.stopPropagation();
                dropZone.classList.remove("drag-active");
            });
        });

        dropZone.addEventListener("drop", (event) => {
            const droppedFile = event.dataTransfer?.files?.[0] || null;
            if (droppedFile) {
                handleSelectedFile(droppedFile);
            }
        });
    }

    clearBtn?.addEventListener("click", () => {
        if (isPredicting) {
            return;
        }
        imageInput.value = "";
        if (imagePreview) {
            imagePreview.removeAttribute("src");
        }
        clearError();
        handleSelectedFile(null);
    });

    uploadForm.addEventListener("submit", async (event) => {
        event.preventDefault();
        if (isPredicting) {
            return;
        }

        if (!selectedFile) {
            showError("Please select a JPG, JPEG, or PNG satellite image first.");
            return;
        }

        clearError();
        setLoadingState(true);

        const formData = new FormData();
        formData.append("file", selectedFile);

        try {
            const response = await fetch("/predict", {
                method: "POST",
                body: formData,
            });

            let payload = null;
            try {
                payload = await response.json();
            } catch (_parseError) {
                payload = null;
            }

            if (!response.ok) {
                const message =
                    (payload && payload.error) ||
                    `Prediction failed with server status ${response.status}.`;
                showError(message);
                resultEmpty?.classList.remove("hidden");
                return;
            }

            renderPrediction(payload);
        } catch (_networkError) {
            showError("Unable to reach the Flask classification server. Please try again.");
            resultEmpty?.classList.remove("hidden");
        } finally {
            setLoadingState(false);
        }
    });

    checkModelHealth();
});
