"use strict";

(() => {
    const MAX_EMAIL_LENGTH = 100000;

    const SAMPLES = Object.freeze({
        ham: [
            "Subject: Project review meeting",
            "",
            "Hello Minh,",
            "",
            "Can we meet tomorrow at 10 AM to review the project progress?",
            "Please confirm whether that time works for you.",
            "",
            "Thank you."
        ].join("\n"),
        spam: [
            "Subject: Congratulations! Claim your exclusive prize now",
            "",
            "You have been selected for an exclusive reward.",
            "Click the link below immediately to claim your FREE gift and 80% discount.",
            "This limited offer expires today!"
        ].join("\n"),
        raw: [
            "From: support@example.com",
            "To: student@example.edu",
            "Subject: Weekly account report",
            "Date: Thu, 13 Aug 2026 09:30:00 +0700",
            "MIME-Version: 1.0",
            "Content-Type: text/plain; charset=UTF-8",
            "",
            "Hello,",
            "Your weekly account report is ready. Please review the attached summary.",
            "Regards,",
            "Support team"
        ].join("\n")
    });

    const byId = (id) => document.getElementById(id);
    const elements = {
        form: byId("emailForm"),
        input: byId("emailInput"),
        charCount: byId("charCount"),
        clearButton: byId("clearButton"),
        analyzeButton: byId("analyzeButton"),
        buttonLabel: byId("buttonLabel"),
        buttonSpinner: byId("buttonSpinner"),
        error: byId("errorMsg"),
        panel: byId("analysisPanel"),
        status: byId("analysisStatus"),
        empty: byId("emptyState"),
        loading: byId("loadingState"),
        results: byId("results"),
        legacy: byId("legacyResults"),
        legacyAgreement: byId("legacyAgreement"),
        lrResult: byId("lrResult"),
        lrBadge: byId("lrBadge"),
        lrTrack: byId("lrTrack"),
        lrBar: byId("lrBar"),
        lrProb: byId("lrProb"),
        nbResult: byId("nbResult"),
        nbBadge: byId("nbBadge"),
        nbTrack: byId("nbTrack"),
        nbBar: byId("nbBar"),
        nbProb: byId("nbProb")
    };

    if (!elements.form || !elements.input || !elements.panel) {
        return;
    }

    const permanentlyUnavailable = Boolean(elements.analyzeButton?.disabled);
    let requestNumber = 0;
    let activeController = null;
    let loading = false;

    function formatNumber(value) {
        return new Intl.NumberFormat("vi-VN").format(value);
    }

    function normalizeProbability(value) {
        const numeric = Number(value);
        if (!Number.isFinite(numeric) || numeric < 0 || numeric > 1) {
            throw new TypeError("Invalid probability in prediction response");
        }
        return numeric;
    }

    function percentage(probability) {
        return (probability * 100).toLocaleString("vi-VN", {
            minimumFractionDigits: 1,
            maximumFractionDigits: 1
        });
    }

    function setProgress(track, bar, probability) {
        const numericPercent = probability * 100;
        if (bar) {
            bar.style.width = `${numericPercent}%`;
        }
        if (track) {
            track.setAttribute("aria-valuenow", numericPercent.toFixed(1));
            track.setAttribute("aria-valuetext", `${percentage(probability)} phần trăm`);
        }
    }

    function hideError() {
        if (!elements.error) return;
        elements.error.hidden = true;
        elements.error.textContent = "";
        elements.input.removeAttribute("aria-invalid");
    }

    function showError(message, { focus = true } = {}) {
        if (!elements.error) return;
        elements.error.textContent = message;
        elements.error.hidden = false;
        elements.error.tabIndex = -1;
        if (focus) {
            elements.error.focus({ preventScroll: false });
        }
    }

    function setLoading(isLoading) {
        loading = isLoading;
        elements.form.classList.toggle("is-loading", isLoading);
        elements.form.setAttribute("aria-busy", String(isLoading));
        elements.panel.setAttribute("aria-busy", String(isLoading));

        if (elements.analyzeButton) {
            elements.analyzeButton.disabled = permanentlyUnavailable || isLoading;
        }
        if (elements.buttonLabel) {
            elements.buttonLabel.textContent = isLoading ? "Đang phân tích..." : "Phân tích email";
        }
        if (elements.buttonSpinner) {
            elements.buttonSpinner.hidden = !isLoading;
        }
        document.querySelectorAll("[data-sample]").forEach((button) => {
            button.disabled = isLoading;
        });
    }

    function setPanelState(state, statusText) {
        elements.panel.dataset.state = state;
        if (elements.status) {
            elements.status.textContent = statusText;
        }
    }

    function showEmptyState() {
        if (elements.empty) elements.empty.hidden = false;
        if (elements.loading) elements.loading.hidden = true;
        if (elements.results) elements.results.hidden = true;
        if (elements.legacy) elements.legacy.hidden = true;
        setPanelState("empty", "Sẵn sàng");
    }

    function showLoadingState() {
        if (elements.empty) elements.empty.hidden = true;
        if (elements.loading) elements.loading.hidden = false;
        if (elements.results) elements.results.hidden = true;
        if (elements.legacy) elements.legacy.hidden = true;
        setPanelState("loading", "Đang xử lý");
    }

    function showResults() {
        if (elements.empty) elements.empty.hidden = true;
        if (elements.loading) elements.loading.hidden = true;
        if (elements.results) elements.results.hidden = false;
        if (elements.legacy) elements.legacy.hidden = false;
    }

    function updateInputUi() {
        const length = elements.input.value.length;
        if (elements.charCount) {
            elements.charCount.textContent = `${formatNumber(length)} / ${formatNumber(MAX_EMAIL_LENGTH)} ký tự`;
        }
        if (elements.clearButton) {
            elements.clearButton.hidden = length === 0;
        }
    }

    function cancelActiveRequest() {
        requestNumber += 1;
        if (activeController) {
            activeController.abort();
            activeController = null;
        }
        if (loading) {
            setLoading(false);
        }
    }

    function resetAfterEdit() {
        cancelActiveRequest();
        hideError();
        showEmptyState();
        updateInputUi();
    }

    function setBadge(element, label, baseClass) {
        if (!element) return;
        const state = label.toLowerCase();
        element.textContent = label;
        element.className = `${baseClass} ${state} is-${state}`;
    }

    function renderLegacyModel(prefix, result) {
        if (!result || typeof result !== "object") {
            throw new TypeError("Missing legacy prediction");
        }
        const label = typeof result.label === "string" ? result.label.toUpperCase() : "";
        if (label !== "HAM" && label !== "SPAM") {
            throw new TypeError("Invalid legacy label");
        }
        const probability = normalizeProbability(result.probability);
        const percentText = `${percentage(probability)}%`;
        const isLr = prefix === "lr";
        const badge = isLr ? elements.lrBadge : elements.nbBadge;
        const track = isLr ? elements.lrTrack : elements.nbTrack;
        const bar = isLr ? elements.lrBar : elements.nbBar;
        const probabilityText = isLr ? elements.lrProb : elements.nbProb;
        const card = isLr ? elements.lrResult : elements.nbResult;

        setBadge(badge, label, "compact-badge");
        setProgress(track, bar, probability);
        if (probabilityText) probabilityText.textContent = `Xác suất spam: ${percentText}`;
        if (card) card.dataset.label = label.toLowerCase();
        if (card) {
            card.classList.remove("is-ham", "is-spam");
            card.classList.add(`is-${label.toLowerCase()}`);
        }
        if (bar) {
            bar.classList.remove("ham", "spam", "quarantine");
            bar.classList.add(label.toLowerCase());
        }
        return label;
    }

    function renderLegacyResults(logisticRegression, naiveBayes) {
        const lrLabel = renderLegacyModel("lr", logisticRegression);
        const nbLabel = renderLegacyModel("nb", naiveBayes);
        const agrees = lrLabel === nbLabel;

        if (elements.legacyAgreement) {
            elements.legacyAgreement.classList.remove("is-agreement", "is-mixed");
            elements.legacyAgreement.classList.add(agrees ? "is-agreement" : "is-mixed");
            elements.legacyAgreement.textContent = agrees
                ? `Logistic Regression kết luận ${lrLabel}; Naive Bayes đồng thuận.`
                : `Logistic Regression kết luận ${lrLabel}; Naive Bayes dự đoán ${nbLabel}. Kết quả chính vẫn theo Logistic Regression.`;
        }

        showResults();
        setPanelState(lrLabel.toLowerCase(), `Kết luận chính: ${lrLabel}`);
    }

    function renderResponse(data) {
        if (!data || typeof data !== "object") {
            throw new TypeError("Invalid response body");
        }
        if (data.logistic_regression && data.naive_bayes) {
            renderLegacyResults(data.logistic_regression, data.naive_bayes);
            return;
        }
        throw new TypeError("Unsupported prediction response");
    }

    async function parseJson(response) {
        try {
            return await response.json();
        } catch {
            throw new TypeError("Invalid JSON response");
        }
    }

    async function analyzeEmail(event) {
        event?.preventDefault();
        if (permanentlyUnavailable || loading) return;

        const text = elements.input.value.trim();
        hideError();
        if (!text) {
            elements.input.setAttribute("aria-invalid", "true");
            showError("Vui lòng nhập nội dung email trước khi phân tích.");
            elements.input.focus();
            return;
        }

        const thisRequest = ++requestNumber;
        const controller = new AbortController();
        activeController = controller;
        setLoading(true);
        showLoadingState();

        try {
            const response = await fetch("/predict", {
                method: "POST",
                headers: {
                    "Content-Type": "application/json",
                    "Accept": "application/json"
                },
                body: JSON.stringify({ text }),
                signal: controller.signal
            });
            const data = await parseJson(response);

            if (thisRequest !== requestNumber) return;
            if (!response.ok) {
                const message = response.status >= 500
                    ? "Máy chủ chưa thể xử lý email lúc này. Vui lòng thử lại sau."
                    : "Nội dung email không hợp lệ. Vui lòng kiểm tra và thử lại.";
                throw new Error(message);
            }

            renderResponse(data);
            elements.panel.tabIndex = -1;
            elements.panel.focus({ preventScroll: false });
        } catch (error) {
            if (error instanceof DOMException && error.name === "AbortError") return;
            if (thisRequest !== requestNumber) return;

            showEmptyState();
            setPanelState("error", "Chưa thể phân tích");
            const responseFormatErrors = new Set([
                "Invalid JSON response",
                "Invalid response body",
                "Unsupported prediction response",
                "Missing legacy prediction",
                "Invalid legacy label",
                "Invalid probability in prediction response"
            ]);
            const message = error instanceof Error && error.message.startsWith("Máy chủ")
                ? error.message
                : error instanceof Error && error.message.startsWith("Nội dung")
                    ? error.message
                    : error instanceof Error && responseFormatErrors.has(error.message)
                        ? "Phản hồi từ model không đúng định dạng. Vui lòng tải lại trang và thử lại."
                        : "Không thể kết nối tới máy chủ. Vui lòng kiểm tra kết nối và thử lại.";
            showError(message);
        } finally {
            if (thisRequest === requestNumber) {
                activeController = null;
                setLoading(false);
            }
        }
    }

    elements.form.addEventListener("submit", analyzeEmail);
    elements.input.addEventListener("input", resetAfterEdit);
    elements.input.addEventListener("keydown", (event) => {
        if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
            event.preventDefault();
            elements.form.requestSubmit();
        }
    });

    elements.clearButton?.addEventListener("click", () => {
        elements.input.value = "";
        resetAfterEdit();
        elements.input.focus();
    });

    document.querySelectorAll("[data-sample]").forEach((button) => {
        button.addEventListener("click", () => {
            const sampleName = button.dataset.sample;
            if (!sampleName || !Object.hasOwn(SAMPLES, sampleName)) return;
            elements.input.value = SAMPLES[sampleName];
            resetAfterEdit();
            elements.input.focus();
        });
    });

    if (elements.buttonSpinner) elements.buttonSpinner.hidden = true;
    elements.panel.tabIndex = -1;
    updateInputUi();
    showEmptyState();
})();
