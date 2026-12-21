(() => {
  "use strict";

  const fileInput = document.getElementById("file-input");
  const dropZone = document.getElementById("drop-zone");
  const browseButton = document.getElementById("browse-button");
  const removeButton = document.getElementById("remove-button");
  const analyzeButton = document.getElementById("analyze-button");
  const thresholdInput = document.getElementById("confidence-threshold");
  const selectedFile = document.getElementById("selected-file");
  const previewImage = document.getElementById("preview-image");
  const formMessage = document.getElementById("form-message");
  const historyBody = document.getElementById("history-body");
  const API_BASE_URL = String(globalThis.CATSCAN_CONFIG?.apiBaseUrl || "").replace(/\/+$/, "");
  const apiUrl = (path) => `${API_BASE_URL}${path.startsWith("/") ? path : `/${path}`}`;
  let currentFile = null;
  let previewUrl = null;
  let displayedOriginalUrl = null;

  function setMessage(message = "") {
    formMessage.textContent = message;
  }

  function setFile(file) {
    setMessage("");
    if (!file) return;
    const extension = file.name.split(".").pop().toLowerCase();
    if (!["jpg", "jpeg", "png"].includes(extension) ||
        (file.type && !["image/jpeg", "image/png"].includes(file.type))) {
      setMessage("Please choose a valid JPG, JPEG, or PNG image.");
      return;
    }
    if (file.size === 0) {
      setMessage("That file is empty. Choose another image.");
      return;
    }
    if (file.size > 10 * 1024 * 1024) {
      setMessage("Images must be 10 MB or smaller.");
      return;
    }
    if (previewUrl && previewUrl !== displayedOriginalUrl) URL.revokeObjectURL(previewUrl);
    currentFile = file;
    previewUrl = URL.createObjectURL(file);
    previewImage.src = previewUrl;
    document.getElementById("file-name").textContent = file.name;
    document.getElementById("file-size").textContent = `${(file.size / (1024 * 1024)).toFixed(2)} MB`;
    dropZone.classList.add("hidden");
    selectedFile.classList.remove("hidden");
    analyzeButton.disabled = false;
  }

  function clearFile() {
    if (previewUrl && previewUrl !== displayedOriginalUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = null;
    currentFile = null;
    fileInput.value = "";
    previewImage.removeAttribute("src");
    selectedFile.classList.add("hidden");
    dropZone.classList.remove("hidden");
    analyzeButton.disabled = true;
    setMessage("");
  }

  function setLoading(loading) {
    analyzeButton.disabled = loading || !currentFile;
    analyzeButton.classList.toggle("loading", loading);
    analyzeButton.querySelector(".button-label").textContent = loading ? "Analyzing..." : "Analyze image";
  }

  function setPill(present) {
    const pill = document.getElementById("result-pill");
    pill.className = `result-pill ${present ? "found" : "not-found"}`;
    pill.innerHTML = `<span></span>${present ? "CAT DETECTED" : "NO CAT DETECTED"}`;
  }

  function showResult(result, originalUrl, imageName) {
    if (displayedOriginalUrl && displayedOriginalUrl !== originalUrl) {
      URL.revokeObjectURL(displayedOriginalUrl);
    }
    displayedOriginalUrl = originalUrl;
    document.getElementById("empty-result").classList.add("hidden");
    document.getElementById("result-content").classList.remove("hidden");
    document.getElementById("comparison-panel").classList.remove("hidden");

    const summary = document.querySelector(".result-summary");
    summary.classList.toggle("no-cat", !result.cat_present);
    document.getElementById("result-icon").textContent = result.cat_present ? "✓" : "·";
    document.getElementById("result-status").textContent = result.cat_present
      ? `${result.total_cats} ${result.total_cats === 1 ? "cat" : "cats"} detected`
      : "No cat detected";
    document.getElementById("result-message").textContent = result.message;
    document.getElementById("cat-count").textContent = result.total_cats;
    document.getElementById("top-confidence").textContent = result.cat_present
      ? `${(result.max_confidence * 100).toFixed(1)}%`
      : "—";
    document.getElementById("analysis-time").textContent = `${result.inference_time_ms} ms`;
    document.getElementById("limitation-note").classList.toggle("hidden", result.cat_present);
    document.getElementById("confidence-list").innerHTML = result.detections
      .map((item, index) => `<span class="confidence-chip">Cat #${index + 1} · ${(item.confidence * 100).toFixed(1)}%</span>`)
      .join("");

    const originalImage = document.getElementById("original-result-image");
    const processedImage = document.getElementById("processed-result-image");
    if (originalUrl) {
      originalImage.src = originalUrl;
      originalImage.alt = "Original uploaded image";
      originalImage.closest("figure").querySelector("figcaption").textContent = "ORIGINAL IMAGE";
    } else {
      originalImage.removeAttribute("src");
      originalImage.alt = "Original image is not stored for history entries";
      originalImage.closest("figure").querySelector("figcaption").textContent = "ORIGINAL IMAGE · NOT RETAINED";
    }
    processedImage.src = `${apiUrl(`/results/${encodeURIComponent(result.processed_image)}`)}?t=${Date.now()}`;
    setPill(result.cat_present);
    document.getElementById("comparison-title").textContent = imageName
      ? `Image comparison · ${imageName}`
      : "Image comparison";
  }

  async function analyzeImage() {
    if (!currentFile) return;
    setLoading(true);
    setMessage("");
    const originalUrl = previewUrl;
    const name = currentFile.name;
    const formData = new FormData();
    formData.append("file", currentFile);
    formData.append("confidence", (Number(thresholdInput.value) / 100).toString());

    try {
      const response = await fetch(apiUrl("/detect"), { method: "POST", body: formData });
      const result = await response.json();
      if (!response.ok || !result.success) {
        throw new Error(result.detail || result.error || "The image could not be analyzed. Please try again.");
      }
      showResult(result, originalUrl, name);
      const scoreList = result.detections.map((detection) => detection.confidence);
      try {
        const historyResponse = await fetch(apiUrl("/history"), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            image_name: name,
            cat_present: result.cat_present,
            total_cats: result.total_cats,
            confidence_scores: scoreList,
            processed_image: result.processed_image,
            confidence_threshold: result.confidence_threshold,
            detection_result: result.status,
          }),
        });
        if (!historyResponse.ok) throw new Error("Could not save this result to detection history.");
        await loadHistory();
      } catch (error) {
        document.getElementById("history-error").textContent =
          `${error.message} Your detection result is still available above.`;
        document.getElementById("history-error").classList.remove("hidden");
      }
    } catch (error) {
      setMessage(error.message || "Unable to connect to the detection service. Check that the backend is running.");
    } finally {
      setLoading(false);
    }
  }

  function formatDate(value) {
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return value;
    return new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" }).format(date);
  }

  function renderHistory(entries) {
    if (!entries.length) {
      historyBody.innerHTML = '<tr class="history-empty"><td colspan="5"><span class="history-empty-icon">◷</span><strong>No detections yet</strong><span>Images you analyze will show up here.</span></td></tr>';
      return;
    }
    historyBody.innerHTML = entries.map((entry) => {
      const status = entry.cat_present
        ? `<span class="history-status yes">● CAT DETECTED</span>`
        : `<span class="history-status no">● NO CAT</span>`;
      const thumb = entry.processed_image
        ? `<img class="history-thumb" src="${apiUrl(`/results/${encodeURIComponent(entry.processed_image)}`)}" alt="" loading="lazy">`
        : '<span class="history-thumb"></span>';
      return `<tr>
        <td><span class="history-name">${thumb}<span>${escapeHtml(entry.image_name)}</span></span></td>
        <td>${status}</td><td>${entry.total_cats}</td><td>${escapeHtml(formatDate(entry.timestamp))}</td>
        <td><button class="history-view" type="button" data-history-id="${entry.id}">View result</button></td>
      </tr>`;
    }).join("");
  }

  function escapeHtml(value) {
    return String(value).replace(/[&<>"']/g, (char) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    })[char]);
  }

  async function loadHistory() {
    const errorElement = document.getElementById("history-error");
    errorElement.classList.add("hidden");
    try {
      const response = await fetch(apiUrl("/history?limit=20"));
      if (!response.ok) throw new Error("Unable to load detection history.");
      const data = await response.json();
      renderHistory(data.history || []);
    } catch (error) {
      errorElement.textContent = error.message;
      errorElement.classList.remove("hidden");
    }
  }

  async function showHistoryResult(id) {
    try {
      const response = await fetch(apiUrl(`/history/${encodeURIComponent(id)}`));
      if (!response.ok) throw new Error("This history entry is no longer available.");
      const { entry } = await response.json();
      if (!entry.processed_image) throw new Error("The processed image is no longer available.");
      const scores = entry.confidence_scores || [];
      const result = {
        cat_present: entry.cat_present,
        total_cats: entry.total_cats,
        max_confidence: entry.max_confidence,
        inference_time_ms: 0,
        message: entry.cat_present
          ? `${entry.total_cats} ${entry.total_cats === 1 ? "cat" : "cats"} detected in this saved result.`
          : "No cat was detected in this saved result. This does not guarantee that no cat is present.",
        detections: scores.map((confidence) => ({ confidence })),
        processed_image: entry.processed_image,
      };
      showResult(result, null, entry.image_name);
      document.getElementById("analysis-time").textContent = "Saved";
      document.getElementById("analyze").scrollIntoView({ behavior: "smooth" });
    } catch (error) {
      const errorElement = document.getElementById("history-error");
      errorElement.textContent = error.message;
      errorElement.classList.remove("hidden");
    }
  }

  browseButton.addEventListener("click", (event) => {
    event.stopPropagation();
    fileInput.click();
  });
  dropZone.addEventListener("click", () => fileInput.click());
  dropZone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener("change", () => setFile(fileInput.files[0]));
  removeButton.addEventListener("click", clearFile);
  analyzeButton.addEventListener("click", analyzeImage);
  thresholdInput.addEventListener("input", () => {
    document.getElementById("threshold-value").textContent = `${thresholdInput.value}%`;
  });
  document.getElementById("refresh-history").addEventListener("click", loadHistory);
  historyBody.addEventListener("click", (event) => {
    const button = event.target.closest("[data-history-id]");
    if (button) showHistoryResult(button.dataset.historyId);
  });
  ["dragenter", "dragover"].forEach((eventName) => dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.add("drag-over");
  }));
  ["dragleave", "drop"].forEach((eventName) => dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.remove("drag-over");
  }));
  dropZone.addEventListener("drop", (event) => setFile(event.dataTransfer.files[0]));

  loadHistory();
})();
