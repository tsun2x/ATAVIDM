/**
 * TAVIDM - Review Queue (manual violation validation)
 */

// --- Experimental local plate OCR: pure presentation helpers -------------
// Kept outside the DOM guard so the escaping and authorization rules can be
// unit-tested without a browser.
//
// These states are MACHINE outcomes. None of them is a human plate status, and
// none of them may ever be phrased as "no plate exists" or as a human
// "not visible" judgement.
const PLATE_MACHINE_STATE_COPY = {
    disabled: { label: "Disabled", css: "text-bg-secondary", text: "Experimental local OCR is disabled in this build. No machine processing is running." },
    none: { label: "No attempt", css: "text-bg-secondary", text: "No machine plate attempt is recorded for this observation." },
    queued: { label: "Queued", css: "text-bg-info", text: "Machine plate attempt is queued on the bounded local inference worker." },
    processing: { label: "Processing", css: "text-bg-info", text: "Machine plate attempt is running on the bounded local inference worker." },
    unavailable: { label: "Unavailable", css: "text-bg-warning", text: "Local plate OCR artifacts or the requested execution provider are unavailable. Nothing was downloaded and no fallback provider was used." },
    failed: { label: "Failed", css: "text-bg-danger", text: "Local plate OCR failed while running. No machine candidate is available." },
    no_candidate_detected: { label: "No candidate detected", css: "text-bg-secondary", text: "No plate candidate was detected in the selected evidence. This does not mean no plate exists and is not a human 'not visible' judgement." },
    detected_unreadable: { label: "Plate detected; text unreadable", css: "text-bg-warning", text: "A plate region was detected and passed the quality gate, but no text could be read." },
    quality_rejected: { label: "Quality rejected", css: "text-bg-warning", text: "A plate region was detected but rejected by the quality gate before recognition." },
    association_uncertain: { label: "Association uncertain", css: "text-bg-danger", text: "Vehicle-to-plate association is uncertain for this observation. Any candidate is not eligible for confirmation." },
    cancelled: { label: "Cancelled", css: "text-bg-secondary", text: "Collection ended before the machine attempt could complete." },
    budget_exhausted: { label: "Budget exhausted", css: "text-bg-warning", text: "The configured scheduling/work budget was exhausted. Partial results, if any, are shown below." },
    candidate_found: { label: "Machine candidate", css: "text-bg-warning", text: "Machine candidate text below. It is unverified until an administrator explicitly confirms it." },
};

function plateMachineStateLabel(state) {
    const copy = PLATE_MACHINE_STATE_COPY[state];
    if (copy) return copy.label;
    return "Unknown";
}

function plateMachineStateCopy(state) {
    return PLATE_MACHINE_STATE_COPY[state] || {
        label: "Unknown",
        css: "text-bg-secondary",
        text: "Unrecognized machine state; no conclusion can be drawn.",
    };
}

/**
 * Decide whether machine-candidate confirmation controls may be rendered.
 *
 * Requires BOTH an administrator viewer AND a machine-eligible outcome. This is
 * presentation only; the server enforces the same rule independently.
 */
function plateConfirmControlsAllowed(machine, isAdmin) {
    if (!isAdmin) return false;
    if (!machine) return false;
    if (machine.association_uncertain === true) return false;
    if (machine.eligible_for_confirmation !== true) return false;
    return Array.isArray(machine.candidates) && machine.candidates.length > 0;
}

function escapePlateText(value) {
    return String(value ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

function plateCropUrl(item, candidate) {
    if (!candidate?.plate_crop_available || !candidate.plate_crop_name || !item.plate_machine?.attempt_id) {
        return null;
    }
    return "/api/review-queue/" + encodeURIComponent(item.id) + "/plate-crop/" +
        encodeURIComponent(item.plate_machine.attempt_id) + "/" + encodeURIComponent(candidate.plate_crop_name);
}

function renderPreferredPlateCrop(item) {
    const machine = item.plate_machine;
    if (!machine?.primary_candidate_id || machine.association_uncertain) return "";
    const primary = (machine.candidates || []).find(candidate => candidate.candidate_id === machine.primary_candidate_id);
    const url = plateCropUrl(item, primary);
    if (!url) return "";
    return '<section class="mt-3"><h6>Plate crop</h6><img src="' + escapePlateText(url) +
        '" alt="Primary machine plate crop" class="evidence-preview img-fluid rounded">' +
        '<p class="small text-muted mt-1">Frame ' + escapePlateText(primary.frame_number ?? "unavailable") +
        ' · Machine candidate, pending human verification</p></section>';
}

function matchesReviewFilter(item, filterName) {
    const score = item && item.violation_confidence !== undefined
        ? item.violation_confidence : (item && item.confidence);
    if (score === null || score === undefined || !Number.isFinite(Number(score))) return filterName === "all";
    const confidence = Number(score);
    if (filterName === "low") return confidence < 0.80;
    if (filterName === "careful") return confidence >= 0.80 && confidence < 0.95;
    return true;
}

const REVIEW_DECISION_LABELS = {
    confirm_proposed: "Confirmed proposed violation",
    correct_canonical: "Corrected canonical violation",
    no_violation: "No violation",
    insufficient_evidence: "Insufficient evidence",
};

function reviewDecisionLabel(decision) {
    return REVIEW_DECISION_LABELS[decision] || "";
}

function planReviewQueueAction(action) {
    if (action === "confirm") {
        return { urlAction: "confirm", decision: "confirm_proposed" };
    }
    if (action === "dismiss") {
        return { urlAction: "dismiss", decision: "no_violation" };
    }
    if (action === "decide") {
        return { urlAction: "decision", decision: null };
    }
    return null;
}

function reviewActionClosesRow(payload) {
    if (!payload || payload.success !== true) return false;
    if (payload.decision === "insufficient_evidence"
        && payload.disposition_label === "No violation") {
        return false;
    }
    return true;
}

if (typeof module !== "undefined" && module.exports) {
    module.exports = {
        matchesReviewFilter: matchesReviewFilter,
        reviewDecisionLabel: reviewDecisionLabel,
        REVIEW_DECISION_LABELS: REVIEW_DECISION_LABELS,
        planReviewQueueAction: planReviewQueueAction,
        reviewActionClosesRow: reviewActionClosesRow,
        PLATE_MACHINE_STATE_COPY: PLATE_MACHINE_STATE_COPY,
        plateMachineStateLabel: plateMachineStateLabel,
        plateMachineStateCopy: plateMachineStateCopy,
        plateConfirmControlsAllowed: plateConfirmControlsAllowed,
        escapePlateText: escapePlateText,
        renderPreferredPlateCrop: renderPreferredPlateCrop,
    };
}

if (typeof document !== "undefined") {
(function () {
    "use strict";

    const tbody = document.getElementById("reviewBody");
    const evidenceModalElement = document.getElementById("evidenceModal");
    const evidenceModal = new bootstrap.Modal(evidenceModalElement);
    const plateRescanButton = document.getElementById("plateOcrRescan");
    plateRescanButton?.addEventListener("click", function () {
        const item = window.__tavidmEvidenceItem;
        if (!item?.plate_ocr_can_rescan) return;
        plateDetailsCache.delete(String(item.id));
        renderPlateOcrLoading();
        loadPlateDetails(item, 20, { rescan_from: item.plate_machine?.attempt_id || null });
    });
    evidenceModalElement?.addEventListener("hidden.bs.modal", function () {
        window.__tavidmEvidenceItem = null;
    });
    const decisionModalEl = document.getElementById("decisionModal");
    const decisionModal = decisionModalEl ? new bootstrap.Modal(decisionModalEl) : null;
    const pendingCount = document.getElementById("pendingCount");
    const filterStatus = document.getElementById("reviewFilterStatus");
    const filterButtons = Array.from(document.querySelectorAll?.("[data-review-filter]") || []);
    const plateDetailsCache = new Map();
    const escapeHtml = window.TAVIDMMainUI?.escapeHtml || function (value) {
        return String(value ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
    };

    function showEvidence(item) {
        window.__tavidmEvidenceItem = item;
        const body = document.getElementById("evidenceModalBody");
        if (!body) return;
        const pickup = item.pickup_provenance;
        let pickupDetails = "";
        if (pickup) {
            const association = pickup.association || {};
            const observations = Array.isArray(association.observations) ? association.observations : [];
            const frame = pickup.frame || {};
            const duration = association.motion?.duration_sec;
            const videoUrl = item.source_video_url
                ? item.source_video_url + "#t=" + Number(pickup.episode_start_sec ?? pickup.timestamp_sec)
                : null;
            pickupDetails = '<section class="mt-3 text-start"><h6>Pickup Review evidence</h6>' +
                '<p class="small mb-1">PU-' + escapeHtml(String(pickup.candidate_id).padStart(5, "0")) +
                ' · Run ' + escapeHtml(pickup.processing_run_id) + ' · Frame ' + escapeHtml(pickup.frame_number) +
                ' at ' + escapeHtml(pickup.timestamp_sec) + ' s</p>' +
                '<p class="small mb-1">Pickup track #' + escapeHtml(pickup.pickup_track_id) +
                ' (identity ' + escapeHtml(pickup.pickup_identity_epoch) + ') · Person track #' +
                escapeHtml(pickup.person_track_id) + ' (identity ' + escapeHtml(pickup.person_identity_epoch) + ')</p>' +
                '<p class="small mb-1">Association: ' + escapeHtml(association.state === "moving_with_pickup_bed_uncertain"
                    ? "Person moving with pickup · bed location uncertain"
                    : String(association.state || "unknown").replaceAll("_", " ")) +
                ' · ' + escapeHtml(String(association.evidence_source || "unknown").replaceAll("_", " ")) +
                ' · ' + escapeHtml(pickup.frame_count ?? observations.length) + ' tracked observations' +
                (typeof duration === "number" && Number.isFinite(duration) && duration >= 0
                    ? ' over ' + duration.toFixed(2) + ' s' : '') + '</p>' +
                '<p class="small mb-1">Vehicle detector' +
                (frame.pickup_detector_class ? ' (' + escapeHtml(frame.pickup_detector_class.replaceAll("_", " ")) + ')' : '') +
                ' score: ' + escapeHtml(fmtConfidence(frame.pickup_detector_score)) +
                ' · Person detector score: ' + escapeHtml(fmtConfidence(frame.person_detector_score)) + '</p>' +
                (pickup.reviewer_notes ? '<p class="small mb-1">Pickup reviewer notes: ' + escapeHtml(pickup.reviewer_notes) + '</p>' : '') +
                (videoUrl ? '<p class="small mb-1"><a href="' + escapeHtml(videoUrl) +
                    '" target="_blank" rel="noopener">Open source video at the pickup interval</a></p>' : '') +
                '</section>';
        }
        const sceneImg = item.evidence_url
            ? '<img src="' + escapeHtml(item.evidence_url) + '" alt="' +
                (pickup ? 'Pickup source scene evidence' : 'Annotated scene evidence') + '" class="evidence-preview img-fluid rounded">'
            : '<div class="text-muted py-5"><i class="bi bi-image fs-1 d-block mb-2"></i>No evidence snapshot available.</div>';
        const rawSceneImg = item.raw_evidence_url
            ? '<img src="' + escapeHtml(item.raw_evidence_url) + '" alt="Raw scene evidence" class="evidence-preview img-fluid rounded">'
            : '<div class="text-muted py-5">Raw scene unavailable for this older or incomplete evidence record.</div>';
        const preferredScene = item.preferred_evidence_url
            ? '<section class="mt-3"><h6>Suggested clearer event frame</h6><img src="' +
                escapeHtml(item.preferred_evidence_url) + '" alt="Suggested event frame" class="evidence-preview img-fluid rounded">' +
                '<p class="small text-muted mt-1">' + escapeHtml(item.preferred_evidence_reason || "Selected from this event’s bounded temporal window.") +
                ' The trigger snapshot and event clip remain the primary evidence record.</p></section>' : "";
        const vehicleImg = item.vehicle_evidence_url
            ? '<img src="' + escapeHtml(item.vehicle_evidence_url) + '" alt="' +
                (pickup ? 'Pickup and person context crop' : 'Vehicle') + '" class="evidence-preview img-fluid rounded">'
            : '<div class="text-muted py-4"><i class="bi bi-car-front fs-1 d-block mb-2"></i>No vehicle crop captured.</div>';
        const clipPane = item.evidence_clip_url
            ? (item.annotated_evidence_clip_url
                ? '<div class="btn-group btn-group-sm mb-2" role="group" aria-label="Evidence clip view">' +
                    '<button type="button" class="btn btn-secondary" data-evidence-clip-mode="raw" aria-pressed="true">Raw</button>' +
                    '<button type="button" class="btn btn-outline-secondary" data-evidence-clip-mode="annotated" aria-pressed="false">Annotated</button>' +
                  '</div>'
                : '') +
                '<video controls preload="metadata" class="evidence-preview w-100 rounded" data-evidence-clip-player data-raw-src="' + escapeHtml(item.evidence_clip_url) + '"' +
                (item.annotated_evidence_clip_url ? ' data-annotated-src="' + escapeHtml(item.annotated_evidence_clip_url) + '"' : '') +
                ' src="' + escapeHtml(item.evidence_clip_url) + '">Your browser does not support evidence video playback.</video>'
            : '<div class="text-muted py-5"><i class="bi bi-film fs-1 d-block mb-2"></i>No finalized evidence clip available.</div>';
        const clipTab = '<li class="nav-item" role="presentation"><button class="nav-link" data-bs-toggle="tab" data-bs-target="#rqClip" type="button" role="tab">Clip (3s before / 3s after)</button></li>';
        const plateStatus = item.plate_status || "not_attempted";
        const plateLine = plateStatus === "recognized" && item.plate_text
            ? "Plate (human-verified): " + item.plate_text
            : (plateStatus === "unreadable" ? "Plate: unreadable" : "Plate: no human-verified plate");
        body.innerHTML =
            '<div class="d-flex align-items-center gap-2 mb-3"><label class="small mb-0" for="reviewEvidenceScale">Evidence size</label>' +
            '<input id="reviewEvidenceScale" class="form-control form-control-sm" type="number" min="50" max="100" step="5" value="100" style="width:90px"><span class="small">%</span></div>' +
            '<ul class="nav nav-tabs mb-3" role="tablist">' +
            '<li class="nav-item" role="presentation"><button class="nav-link active" data-bs-toggle="tab" data-bs-target="#rqScene" type="button" role="tab">' +
            (pickup ? 'Source scene' : 'Annotated scene') + '</button></li>' +
            (pickup ? '' : '<li class="nav-item" role="presentation"><button class="nav-link" data-bs-toggle="tab" data-bs-target="#rqRawScene" type="button" role="tab">Raw scene</button></li>') +
            '<li class="nav-item" role="presentation"><button class="nav-link" data-bs-toggle="tab" data-bs-target="#rqVehicle" type="button" role="tab">' +
            (pickup ? 'Context crop' : 'Vehicle') + '</button></li>' +
            (pickup && !item.evidence_clip_url ? '' : clipTab) +
            "</ul>" +
            '<div class="tab-content">' +
            '<div class="tab-pane fade show active" id="rqScene" role="tabpanel"><div class="row g-3 align-items-start"><div class="col-lg-8">' + sceneImg +
            '</div><div class="col-lg-4"><h6>' + (pickup ? 'Pickup and person context crop' : 'Enlarged vehicle/object crop') + '</h6>' + vehicleImg +
            '<p class="small text-muted mt-2">Original crop pixels are shown at a larger screen size; no missing detail is reconstructed.</p>' +
            '<div id="reviewPreferredPlateCrop"></div>' + preferredScene + '</div></div></div>' +
            (pickup ? '' : '<div class="tab-pane fade" id="rqRawScene" role="tabpanel">' + rawSceneImg + '<p class="small text-muted mt-2">Browser zoom does not recover missing image detail.</p></div>') +
            '<div class="tab-pane fade" id="rqVehicle" role="tabpanel">' + vehicleImg + "</div>" +
            (pickup && !item.evidence_clip_url ? '' : '<div class="tab-pane fade" id="rqClip" role="tabpanel">' + clipPane + "</div>") +
            "</div>" +
            pickupDetails +
            "<p class=\"mt-3 text-muted\">" + escapeHtml(item.display_id) + " · " + escapeHtml(item.violation_type) + " · Track #" + escapeHtml(item.track_id) + "</p>" +
            "<p class=\"small text-muted\">" + escapeHtml(item.reason_log) + "</p>" +
            "<p class=\"small text-muted\">Rule evidence score: " + escapeHtml(fmtConfidence(item.violation_confidence !== undefined ? item.violation_confidence : item.confidence)) +
            (pickup ? "" : " (not a probability of guilt) · Detector model score: " + escapeHtml(fmtConfidence(item.detection_confidence))) + "</p>" +
            "<p class=\"small text-muted\">" + escapeHtml(plateLine) + "</p>" +
            "<p class=\"small\">Legal status: <strong>" + escapeHtml(item.legal_status || "—") + "</strong>" +
            (item.flag_only ? " · <span class=\"badge bg-warning text-dark\">flag_only review material</span>" : "") + "</p>" +
            "<p class=\"small text-muted\">Proposed official: " + escapeHtml(item.proposed_official_category || "—") +
            (item.verified_official_category ? " · Verified: " + escapeHtml(item.verified_official_category) : " · Verified: none") + "</p>" +
            "<p class=\"small text-muted\">Timestamp OCR: unavailable — confirm event time after case materialization.</p>";
        const resizeEvidence = function (value) {
            const percent = Math.max(50, Math.min(100, Number(value) || 100));
            body.querySelectorAll(".evidence-preview").forEach(function (media) {
                media.style.width = percent + "%";
                media.style.maxWidth = "none";
                media.style.height = "auto";
            });
        };
        const evidenceScale = body.querySelector("#reviewEvidenceScale");
        evidenceScale?.addEventListener("input", function () { resizeEvidence(this.value); });
        resizeEvidence(100);
        body.querySelectorAll("[data-evidence-clip-mode]").forEach(function (button) {
            button.addEventListener("click", function () {
                const player = body.querySelector("[data-evidence-clip-player]");
                const mode = button.getAttribute("data-evidence-clip-mode");
                if (!player) return;
                const position = player.currentTime || 0;
                const wasPlaying = !player.paused;
                player.src = mode === "annotated" ? player.dataset.annotatedSrc : player.dataset.rawSrc;
                player.load();
                player.addEventListener("loadedmetadata", function restorePosition() {
                    player.removeEventListener("loadedmetadata", restorePosition);
                    if (Number.isFinite(position) && position < player.duration) player.currentTime = position;
                    if (wasPlaying) player.play().catch(function () {});
                });
                body.querySelectorAll("[data-evidence-clip-mode]").forEach(function (choice) {
                    const active = choice === button;
                    choice.classList.toggle("btn-secondary", active);
                    choice.classList.toggle("btn-outline-secondary", !active);
                    choice.setAttribute("aria-pressed", String(active));
                });
            });
        });
        renderPlateOcrLoading();
        loadPlateDetails(item);
        evidenceModal.show();
    }

    function renderPlateOcrLoading() {
        if (plateRescanButton) plateRescanButton.hidden = true;
        const preview = document.getElementById("reviewPreferredPlateCrop");
        if (preview) preview.replaceChildren();
        const panel = document.getElementById("plateOcrPanel");
        const body = document.getElementById("plateOcrBody");
        const badge = document.getElementById("plateOcrStateBadge");
        if (!panel || !body || !badge) return;
        panel.hidden = false;
        badge.className = "badge text-bg-secondary";
        badge.textContent = "Loading";
        body.textContent = "Loading optional plate evidence…";
    }

    function loadPlateDetails(item, pollsRemaining = 20, rescanRequest = null) {
        const cached = plateDetailsCache.get(String(item.id));
        if (cached) {
            Object.assign(item, cached);
            renderPlateOcr(item);
            return;
        }
        const url = "/api/review-queue/" + encodeURIComponent(item.id) + "/plate-details";
        const options = {
            credentials: "same-origin",
            cache: "no-store",
            headers: { "Accept": "application/json" },
        };
        function readResponse(response) {
            if (!response.ok) throw new Error("Optional plate evidence is unavailable.");
            return response.json();
        }
        const request = rescanRequest ? {
            ...options,
            method: "POST",
            headers: { ...options.headers, "Content-Type": "application/json" },
            body: JSON.stringify(rescanRequest),
        } : options;
        fetch(url, request).then(readResponse).then(function (payload) {
            if (!rescanRequest && payload.success === true && payload.plate_ocr_can_queue === true &&
                window.__tavidmEvidenceItem === item) {
                return fetch(url, { ...options, method: "POST" }).then(readResponse);
            }
            return payload;
        }).then(function (payload) {
            if (!payload || payload.success !== true) throw new Error("Optional plate evidence is unavailable.");
            const details = {
                plate_machine: payload.plate_machine || null,
                plate_ocr_can_rescan: payload.plate_ocr_can_rescan === true,
                plate_ocr_rescan_note: payload.plate_ocr_rescan_note || null,
                review_plate_choice: payload.review_plate_choice || null,
            };
            const running = ["queued", "processing"].includes(details.plate_machine?.state);
            if (!running && details.plate_machine?.state !== "none") {
                plateDetailsCache.set(String(item.id), details);
            }
            Object.assign(item, details);
            if (window.__tavidmEvidenceItem !== item) return;
            renderPlateOcr(item);
            if (running && pollsRemaining > 0) {
                window.setTimeout(function () {
                    if (window.__tavidmEvidenceItem === item) loadPlateDetails(item, pollsRemaining - 1);
                }, 1500);
            }
        }).catch(function () {
            if (String(window.__tavidmEvidenceItem?.id) !== String(item.id)) return;
            if (plateRescanButton) plateRescanButton.hidden = !item.plate_ocr_can_rescan;
            const badge = document.getElementById("plateOcrStateBadge");
            const body = document.getElementById("plateOcrBody");
            if (badge) {
                badge.className = "badge text-bg-secondary";
                badge.textContent = "Unavailable";
            }
            if (body) body.textContent = "Optional plate evidence could not be loaded. The review evidence above is still available.";
        });
    }

    // -- Experimental local plate OCR (machine candidates only) --------
    // Every string coming from OCR is escaped before it reaches innerHTML.
    // Confirmation controls are rendered only for an active System
    // Administrator; the server enforces the same rule independently.

    function plateState(state) {
        return plateMachineStateCopy(state);
    }

    function isAdminViewer() {
        const body = document.body;
        return !!body && body.dataset && body.dataset.tavidmRole === "admin";
    }

    function fmtScore(value) {
        return (value === null || value === undefined) ? "—" : Number(value).toFixed(2);
    }

    function fmtConfidence(value) {
        if (value === null || value === undefined) return "Unavailable";
        const n = Number(value) * 100;
        return Number.isFinite(n) ? n.toFixed(1) + "%" : "—";
    }

    function renderCandidate(item, candidate, isPrimary, canConfirm) {
        const cropUrl = plateCropUrl(item, candidate);
        const rawText = candidate.ocr_raw === null || candidate.ocr_raw === undefined || candidate.ocr_raw === ""
            ? '<span class="text-muted">no text returned</span>'
            : '<code class="fs-6">' + escapeHtml(candidate.ocr_raw) + "</code>";
        const conflicting = (item.plate_machine.candidates || []).filter(function (c) {
            return (c.ocr_display_normalized || "") !== (candidate.ocr_display_normalized || "");
        }).length;
        const plateInputId = "reviewPlate-" + String(item.id) + "-" + String(candidate.candidate_id || "candidate");
        const confirmControls = canConfirm
            ? '<label class="form-label small mt-2 mb-1" for="' + escapeHtml(plateInputId) + '">Verify the full plate you can read</label>' +
              '<div class="input-group input-group-sm"><input class="form-control review-plate-text" id="' + escapeHtml(plateInputId) + '" maxlength="32" value="' + escapeHtml((item.review_plate_choice && item.review_plate_choice.accepted_plate_text) || candidate.ocr_display_normalized || "") + '" aria-label="Human-verified plate text">' +
              '<button type="button" class="btn btn-outline-primary btn-save-review-plate" data-candidate-id="' + escapeHtml(String(candidate.candidate_id || "")) + '">Verify plate (admin)</button></div>' +
              '<p class="small text-muted mt-1 mb-0">This records your plate review only. Confirm the violation separately; the verified plate will then appear on the case and report.</p>'
            : '<p class="small text-muted mb-0"><i class="bi bi-lock me-1"></i>Plate verification is administrator-only.</p>';

        return '<div class="border rounded p-2' + (isPrimary ? " border-warning" : "") + '">' +
            '<div class="d-flex flex-wrap justify-content-between gap-2">' +
              "<div>" + rawText +
                (isPrimary ? ' <span class="badge bg-warning text-dark">primary candidate</span>' : "") +
                (conflicting ? ' <span class="badge bg-secondary">' + conflicting + " conflicting read(s)</span>" : "") +
              "</div>" +
              '<span class="small text-muted">det ' + fmtConfidence(candidate.detection_confidence) +
              " · score " + fmtScore(candidate.ocr_scalar_score) + "</span>" +
            "</div>" +
            '<p class="small text-muted mb-1">Frame ' + escapeHtml(String(candidate.frame_number)) +
              " · t=" + fmtScore(candidate.timestamp_sec) + "s · track #" + escapeHtml(String(candidate.track_id)) +
              " · identity epoch " + escapeHtml(String(candidate.track_identity_epoch)) +
              " · vehicle box " + escapeHtml(JSON.stringify(candidate.vehicle_box_in_frame || [])) +
              " · plate box " + escapeHtml(JSON.stringify(candidate.plate_box_in_frame || [])) + "</p>" +
            '<p class="small text-muted mb-1"><i class="bi bi-info-circle me-1"></i>Scores are raw uncalibrated model values, not probabilities and not an accuracy estimate.</p>' +
            (cropUrl
                ? '<img src="' + escapeHtml(cropUrl) + '" alt="Machine plate candidate crop" class="img-fluid rounded border" style="max-height:120px;">'
                : '<p class="small text-muted mb-1"><i class="bi bi-image me-1"></i>Candidate crop is not available on disk.</p>') +
            confirmControls +
            "</div>";
    }

    function renderPlateOcr(item) {
        const preview = document.getElementById("reviewPreferredPlateCrop");
        if (preview) preview.innerHTML = renderPreferredPlateCrop(item);
        const panel = document.getElementById("plateOcrPanel");
        const body = document.getElementById("plateOcrBody");
        const badge = document.getElementById("plateOcrStateBadge");
        if (!panel || !body || !badge) return;

        const machine = item.plate_machine || {};
        const state = machine.state || "none";
        const noUsableFrame = state === "no_candidate_detected" &&
            machine.quality_rejections?.some(reason => [
                "collection_ended:detail_evidence_unavailable", "collection_ended:review_evidence_unavailable",
            ].includes(reason));
        const copy = noUsableFrame ? {
            label: "No usable frame",
            css: "text-bg-secondary",
            text: "No saved evidence frame could be matched to the reviewed vehicle for OCR.",
        } : plateState(state);
        panel.hidden = false;
        badge.className = "badge " + copy.css;
        badge.textContent = copy.label;
        if (plateRescanButton) plateRescanButton.hidden = !item.plate_ocr_can_rescan;

        let html = '<p class="small mb-2">' + escapeHtml(copy.text) + "</p>";
        if (item.plate_ocr_rescan_note) {
            html += '<p class="small text-muted mb-2">' + escapeHtml(item.plate_ocr_rescan_note) + '</p>';
        }
        if (item.review_plate_choice && item.review_plate_choice.accepted_plate_text) {
            html += '<p class="small mb-2"><span class="badge bg-success">Admin verified in Review Queue</span> ' +
                '<strong>' + escapeHtml(item.review_plate_choice.accepted_plate_text) + '</strong> — will transfer to the case if confirmed.</p>';
        }

        const humanStatus = item.plate_status || "not_attempted";
        if (humanStatus === "verified_readable" || (humanStatus === "recognized" && item.plate_text)) {
            html += '<p class="small mb-2"><span class="badge bg-success-subtle text-success">Human-verified plate (separate state)</span> ' +
                '<strong>' + escapeHtml(item.plate_text || "") + "</strong></p>";
        }

        if (machine.association_uncertain) {
            html += '<p class="small text-danger mb-2"><i class="bi bi-exclamation-triangle me-1"></i>Association uncertain; candidate is not eligible for confirmation.</p>';
        }
        if (machine.quality_rejections && machine.quality_rejections.length) {
            html += '<p class="small text-muted mb-2">Quality rejections: ' +
                escapeHtml(machine.quality_rejections.join(", ")) + "</p>";
        }

        const candidates = machine.candidates || [];
        if (candidates.length) {
            const canConfirm = plateConfirmControlsAllowed(machine, isAdminViewer());
            html += '<p class="small text-muted">Machine candidates (unverified):</p><div class="d-flex flex-column gap-2">';
            candidates.forEach(function (candidate) {
                html += renderCandidate(item, candidate, candidate.candidate_id === machine.primary_candidate_id, canConfirm);
            });
            html += "</div>";
        } else if (machine.outcome_is_ambiguous) {
            html += '<p class="small text-muted mb-0">No candidate text is available for this observation. This is an explicit machine outcome, not a statement that no plate exists.</p>';
        }

        if (!candidates.length && isAdminViewer()) {
            html += '<div class="border rounded p-2 mt-2"><label class="form-label small mb-1" for="reviewPlate-' + escapeHtml(String(item.id)) + '">Enter the complete plate you can read</label>' +
                '<div class="input-group input-group-sm"><input class="form-control review-plate-text" id="reviewPlate-' + escapeHtml(String(item.id)) + '" maxlength="32" value="' + escapeHtml((item.review_plate_choice && item.review_plate_choice.accepted_plate_text) || "") + '" aria-label="Human-verified plate text">' +
                '<button type="button" class="btn btn-outline-primary btn-save-review-plate" data-candidate-id="">Verify plate (admin)</button></div>' +
                '<p class="small text-muted mt-1 mb-0">Your plate review is saved separately. Confirm the violation to attach it to the case and report.</p></div>';
        }

        if (machine.artifact) {
            html += '<p class="small text-muted mb-0 mt-2">Detector ' + escapeHtml(String(machine.artifact.detector_sha256 || "").slice(0, 12)) +
                " · OCR " + escapeHtml(String(machine.artifact.ocr_sha256 || "").slice(0, 12)) +
                " · provider " + escapeHtml(String(machine.artifact.provider_active || "")) + "</p>";
        }

        body.innerHTML = html;
    }

    document.getElementById("plateOcrBody")?.addEventListener("click", function (event) {
        const button = event.target.closest(".btn-save-review-plate");
        if (!button) return;
        const item = window.__tavidmEvidenceItem;
        if (!item || !isAdminViewer()) return;
        const input = button.closest(".border")?.querySelector(".review-plate-text");
        const accepted = input?.value.trim() || "";
        if (!accepted) {
            showToast("Plate not saved", "Enter the complete plate text you can read.", "warning");
            return;
        }
        button.disabled = true;
        fetch("/api/review-queue/" + encodeURIComponent(item.id) + "/plate", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                plate_status: "verified_readable",
                accepted_plate_text: accepted,
                candidate_id: button.dataset.candidateId || null,
            }),
        }).then(function (response) { return response.json(); }).then(function (payload) {
            if (!payload.success) {
                showToast("Plate not saved", payload.error || "Verification failed.", "danger");
                return;
            }
            showToast("Plate verified", "The admin-verified plate will be attached to the case when you confirm this review.", "success");
            item.review_plate_choice = { accepted_plate_text: accepted };
            plateDetailsCache.set(String(item.id), {
                plate_machine: item.plate_machine || null,
                plate_ocr_can_rescan: item.plate_ocr_can_rescan,
                review_plate_choice: item.review_plate_choice,
            });
            const confirmation = button.closest(".border")?.querySelector(".small.text-muted.mt-1");
            if (confirmation) confirmation.textContent = "Admin-verified plate saved. It will be attached to the case and report if this review is confirmed.";
            button.textContent = "Plate saved";
        }).catch(function () {
            showToast("Plate not saved", "Request failed. Please try again.", "danger");
        }).finally(function () { button.disabled = false; });
    });

    function updateCount() {
        if (!pendingCount || !tbody) return;
        const total = Math.max(0, Number(pendingCount.dataset.total || 0) - 1);
        pendingCount.dataset.total = String(total);
        pendingCount.textContent = total + " Pending";
        updateVisibleCount();
    }

    function setRowBusy(row, busy, loadingLabel) {
        row.setAttribute("aria-busy", String(busy));
        row.querySelectorAll("button").forEach(function (button) {
            button.disabled = busy;
            if (busy && button.dataset.loadingLabel) {
                button.dataset.previousAriaLabel = button.getAttribute("aria-label") || "";
                button.setAttribute("aria-label", button.dataset.loadingLabel);
            } else if (!busy && button.dataset.previousAriaLabel) {
                button.setAttribute("aria-label", button.dataset.previousAriaLabel);
                delete button.dataset.previousAriaLabel;
            }
        });
        if (busy && loadingLabel && filterStatus) filterStatus.textContent = loadingLabel;
    }

    function postAction(item, action, row, trigger) {
        const plan = planReviewQueueAction(action);
        if (!plan) return;
        setRowBusy(row, true, trigger?.dataset.loadingLabel);
        fetch("/api/review-queue/" + item.id + "/" + plan.urlAction, { method: "POST" })
            .then(function (r) { return r.json(); })
            .then(function (payload) {
                if (reviewActionClosesRow(payload)) {
                    row.remove();
                    updateCount();
                    window.TAVIDMRefreshNavCounts?.(true);
                    if (plan.decision === "confirm_proposed") {
                        showToast("Confirmed", item.violation_type + " recorded as a violation.", "success");
                    } else {
                        showToast("Dismissed", item.violation_type + " detection dismissed.", "info");
                    }
                } else {
                    setRowBusy(row, false);
                    showToast("Error", payload.error || "Action failed.", "danger");
                }
            })
            .catch(function () {
                setRowBusy(row, false);
                showToast("Error", "Request failed. Please try again.", "danger");
            });
    }

    tbody?.addEventListener("click", function (e) {
        const row = e.target.closest("tr");
        if (!row || !row.dataset.item) return;
        let item;
        try { item = JSON.parse(row.dataset.item); } catch (err) { return; }

        const evidenceButton = e.target.closest(".btn-view-evidence");
        const approveButton = e.target.closest(".btn-approve");
        const dismissButton = e.target.closest(".btn-dismiss");
        const decideButton = e.target.closest(".btn-decide");
        if (evidenceButton) showEvidence(item);
        if (approveButton) {
            if (!window.confirm(approveButton.dataset.confirmMessage)) return;
            postAction(item, "confirm", row, approveButton);
        }
        if (dismissButton) postAction(item, "dismiss", row, dismissButton);
        if (decideButton) openDecisionModal(item, row);
    });

    let decisionTarget = null;

    function selectedDecision() {
        const checked = document.querySelector("input[name='reviewDecision']:checked");
        return checked ? checked.value : "confirm_proposed";
    }

    function syncRuleSelect() {
        const rule = document.getElementById("decisionRule");
        if (!rule) return;
        const correcting = selectedDecision() === "correct_canonical";
        rule.disabled = !correcting;
        if (decisionTarget && !correcting) {
            rule.value = decisionTarget.violation_type;
        }
    }

    function openDecisionModal(item, row) {
        decisionTarget = { item: item, row: row };
        const original = document.getElementById("decisionOriginal");
        if (original) {
            original.textContent = "Original system suggestion: " + (item.violation_type || "—")
                + " · " + (item.display_id || "");
        }
        const confirmRadio = document.getElementById("decisionConfirm");
        if (confirmRadio) confirmRadio.checked = true;
        const reason = document.getElementById("decisionReason");
        if (reason) reason.value = "";
        syncRuleSelect();
        decisionModal?.show();
    }

    document.querySelectorAll("input[name='reviewDecision']").forEach(function (input) {
        input.addEventListener("change", syncRuleSelect);
    });

    document.getElementById("decisionForm")?.addEventListener("submit", function (event) {
        event.preventDefault();
        if (!decisionTarget) return;
        const item = decisionTarget.item;
        const row = decisionTarget.row;
        const decision = selectedDecision();
        const reason = document.getElementById("decisionReason")?.value || "";
        const rule = document.getElementById("decisionRule")?.value || "";
        const submit = document.getElementById("decisionSubmit");
        if (submit) submit.disabled = true;
        setRowBusy(row, true, "Saving decision…");
        fetch("/api/review-queue/" + item.id + "/decision", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                decision: decision,
                reason: reason,
                selected_canonical_rule: decision === "correct_canonical" ? rule : null,
                idempotency_key: "ui-" + item.id + "-" + decision,
            }),
        })
            .then(function (response) { return response.json(); })
            .then(function (payload) {
                if (!payload.success) {
                    setRowBusy(row, false);
                    if (submit) submit.disabled = false;
                    showToast("Error", payload.error || "Decision failed.", "danger");
                    return;
                }
                const label = payload.disposition_label || reviewDecisionLabel(payload.decision);
                if (!reviewActionClosesRow(payload)) {
                    setRowBusy(row, false);
                    if (submit) submit.disabled = false;
                    const message = payload.decision === "insufficient_evidence" && label === "No violation"
                        ? "Insufficient evidence was mislabeled."
                        : (payload.error || "Decision failed.");
                    showToast("Error", message, "danger");
                    return;
                }
                row.remove();
                updateCount();
                window.TAVIDMRefreshNavCounts?.(true);
                decisionModal?.hide();
                if (submit) submit.disabled = false;
                showToast(label, (item.violation_type || "Suggestion") + " remains the original suggestion.", "success");
            })
            .catch(function () {
                setRowBusy(row, false);
                if (submit) submit.disabled = false;
                showToast("Error", "Request failed. Please try again.", "danger");
            });
    });

    function updateVisibleCount() {
        if (!tbody || !filterStatus) return;
        const rows = Array.from(tbody.querySelectorAll("tr[data-item]"));
        const visible = rows.filter(function (row) { return row.style.display !== "none"; }).length;
        const total = Number(pendingCount?.dataset.total || 0);
        filterStatus.textContent = "Showing " + visible + " of " + rows.length + " on this page · " + total + " pending total.";
    }

    function filterRows(filterName) {
        tbody.querySelectorAll("tr[data-item]").forEach(function (row) {
            try {
                const item = JSON.parse(row.dataset.item);
                row.style.display = matchesReviewFilter(item, filterName) ? "" : "none";
            } catch (err) { row.style.display = "none"; }
        });
        filterButtons.forEach(function (button) {
            const active = button.dataset.reviewFilter === filterName;
            button.setAttribute("aria-pressed", String(active));
            button.classList.toggle("active", active);
        });
        updateVisibleCount();
    }

    filterButtons.forEach(function (button) {
        button.addEventListener("click", function () { filterRows(button.dataset.reviewFilter); });
    });

    updateVisibleCount();
})();
}
