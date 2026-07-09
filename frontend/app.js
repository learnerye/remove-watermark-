const API_BASE = window.location.origin.startsWith("http")
    ? window.location.origin
    : "http://127.0.0.1:8000";

const fileInput = document.getElementById("fileInput");
const dropZone = document.getElementById("dropZone");
const emptyState = document.getElementById("emptyState");
const singlePreview = document.getElementById("singlePreview");
const originalPreview = document.getElementById("originalPreview");
const resultPreview = document.getElementById("resultPreview");
const resultArea = document.getElementById("resultArea");
const downloadBtn = document.getElementById("downloadBtn");
const loadingOverlay = document.getElementById("loadingOverlay");
const statusText = document.getElementById("statusText");
const toast = document.getElementById("toast");

let resultBlob = null;
let originalUrl = null;
let resultUrl = null;
let currentFileName = "去水印结果.png";

fileInput.addEventListener("change", (event) => {
    const file = event.target.files[0];
    if (file) handleImage(file);
});

dropZone.addEventListener("dragover", (event) => {
    event.preventDefault();
    dropZone.classList.add("dragging");
});

dropZone.addEventListener("dragleave", () => {
    dropZone.classList.remove("dragging");
});

dropZone.addEventListener("drop", (event) => {
    event.preventDefault();
    dropZone.classList.remove("dragging");

    const file = [...event.dataTransfer.files].find((item) => item.type.startsWith("image/"));
    if (!file) {
        showToast("请拖入图片文件。");
        return;
    }
    handleImage(file);
});

downloadBtn.addEventListener("click", () => {
    if (!resultBlob) return;

    const link = document.createElement("a");
    link.href = URL.createObjectURL(resultBlob);
    link.download = currentFileName.replace(/\.[^.]+$/, "") + "-去水印.png";
    link.click();
    URL.revokeObjectURL(link.href);
});

async function handleImage(file) {
    if (!file.type.startsWith("image/")) {
        showToast("请选择图片文件。");
        return;
    }

    cleanupUrls();
    currentFileName = file.name || "去水印结果.png";
    originalUrl = URL.createObjectURL(file);

    singlePreview.src = originalUrl;
    singlePreview.hidden = false;
    emptyState.hidden = true;
    resultArea.hidden = true;
    downloadBtn.hidden = true;
    resultBlob = null;
    statusText.textContent = "已上传，正在自动识别水印...";

    await autoRemove(file);
}

async function autoRemove(file) {
    loadingOverlay.classList.add("active");
    loadingOverlay.querySelector("p").textContent = "正在自动去水印...";

    try {
        const formData = new FormData();
        formData.append("image", file, file.name || "image.png");

        const controller = new AbortController();
        const timeout = setTimeout(() => controller.abort(), 120000);

        const response = await fetch(`${API_BASE}/api/auto-remove`, {
            method: "POST",
            body: formData,
            signal: controller.signal,
        });

        clearTimeout(timeout);

        if (!response.ok) {
            const error = await response.json().catch(() => ({ detail: "处理失败。" }));
            throw new Error(error.detail || "处理失败。");
        }

        resultBlob = await response.blob();
        resultUrl = URL.createObjectURL(resultBlob);

        originalPreview.src = originalUrl;
        resultPreview.src = resultUrl;
        resultArea.hidden = false;
        downloadBtn.hidden = false;
        statusText.textContent = "处理完成，可以下载结果。";
        resultArea.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (error) {
        if (error.name === "AbortError") {
            showToast("处理超时，请换一张较小的图片再试。");
        } else {
            showToast(error.message || "处理失败，请确认服务已启动。");
        }
        statusText.textContent = "没有处理成功，请重新上传一张图片。";
    } finally {
        loadingOverlay.classList.remove("active");
    }
}

function cleanupUrls() {
    if (originalUrl) URL.revokeObjectURL(originalUrl);
    if (resultUrl) URL.revokeObjectURL(resultUrl);
    originalUrl = null;
    resultUrl = null;
}

function showToast(message) {
    toast.textContent = message;
    toast.classList.add("show");
    clearTimeout(showToast.timer);
    showToast.timer = setTimeout(() => toast.classList.remove("show"), 3200);
}
