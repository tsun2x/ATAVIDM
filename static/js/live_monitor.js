/**
 * TAVIDM - Live Monitor: RTSP cameras + uploaded video processing UX
 */

(function () {
    "use strict";

    const feedImage = document.getElementById("feedImage");
    const sourceVideo = document.getElementById("sourceVideo");
    const annotatedVideo = document.getElementById("annotatedVideo");
    const feedPlaceholder = document.getElementById("feedPlaceholder");
    const feedStatus = document.getElementById("feedStatus");
    const liveIndicator = document.getElementById("liveIndicator");
    const activeSourceName = document.getElementById("activeSourceName");
    const sourceMeta = document.getElementById("sourceMeta");
    const btnProcess = document.getElementById("btnProcessVideo");
    const btnEditAnnotation = document.getElementById("btnEditAnnotation");
    const btnStopStream = document.getElementById("btnStopStream");
    const cameraList = document.getElementById("cameraList");
    const videoList = document.getElementById("videoList");
    const alertFeed = document.getElementById("alertFeed");
    const alertCount = document.getElementById("alertCount");
    const mediaModeBar = document.getElementById("mediaModeBar");
    const processProgressPanel = document.getElementById("processProgressPanel");
    const videoActionsDropdown = document.getElementById("videoActionsDropdown");
    const btnProcessSelected = document.getElementById("btnProcessSelected");
    const btnCancelProcessing = document.getElementById("btnCancelProcessing");
    const deleteModal = document.getElementById("deleteVideoModal");
    const deleteInput = document.getElementById("deleteVideoConfirmInput");
    const deleteConfirmedDependents = document.getElementById("deleteConfirmedDependents");
    const confirmDeleteButton = document.getElementById("btnConfirmDeleteVideo");
    const deleteError = document.getElementById("deleteVideoError");

    const CrossingSummary = window.TavidmCrossingSummary;
    const crossingPanel = document.getElementById("crossingSummaryPanel");
    const crossingBody = document.getElementById("crossingSummaryBody");
    const vehicleCrossingClasses = window.TAVIDM_VEHICLE_CROSSING_CLASSES || CrossingSummary.DEFAULT_VEHICLE_CLASSES;
    // Responses for a video that is no longer selected are discarded.
    const selectionGuard = CrossingSummary.createSelectionGuard();
    // Completed-result breakdowns seen this page session, keyed by video id.
    const completedCrossings = {};

    let activeCamera = null;
    let activeVideo = null;
    let statusPoll = null;
    let mediaMode = "reference";
    let watchingLive = false;
    let pendingDeleteVideo = null;
    let deleteTrigger = null;
    let deletingVideo = false;
    const MAX_CAMERA_RECONNECT_ATTEMPTS = 24;
    const cameraReconnect = window.TAVIDMCameraReconnect.create(MAX_CAMERA_RECONNECT_ATTEMPTS);
    const cameraReconnectUI = window.TAVIDMLiveCameraReconnectUI.create(cameraReconnect, {
        showImage: showImage,
        setStatus: function (message) { if (feedStatus) feedStatus.textContent = message; },
    });
    feedImage?.addEventListener("load", function () {
        cameraReconnectUI.imageLoaded(feedImage.getAttribute("src"));
    });
    feedImage?.addEventListener("error", function () {
        const result = cameraReconnectUI.imageFailed(feedImage.getAttribute("src"));
        if (activeCamera && result === "idle" && !cameraReconnect.isPending()) cameraReconnect.begin();
    });

    function esc(value) {
        return String(value == null ? "" : value)
            .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
    }

    function hideAllMedia() {
        feedImage?.classList.add("d-none");
        sourceVideo?.classList.add("d-none");
        annotatedVideo?.classList.add("d-none");
        if (sourceVideo) { sourceVideo.pause(); sourceVideo.removeAttribute("src"); sourceVideo.load(); }
        if (annotatedVideo) { annotatedVideo.pause(); annotatedVideo.removeAttribute("src"); annotatedVideo.load(); }
        feedPlaceholder?.classList.remove("d-none");
    }

    function rememberCamera(cameraId) {
        return window.TAVIDMLiveCameraReconnectUI.rememberedCamera(() => window.sessionStorage, cameraId);
    }

    function clearActive() {
        if (activeCamera) feedImage?.removeAttribute("src");
        rememberCamera(null);
        document.querySelectorAll(".camera-item.active").forEach(function (el) {
            el.classList.remove("active");
        });
        if (statusPoll) { clearInterval(statusPoll); statusPoll = null; }
        selectionGuard.clear();
        hideCrossingSummary();
        activeCamera = null;
        activeVideo = null;
        cameraReconnectUI.reset();
        watchingLive = false;
        btnProcess?.classList.add("d-none");
        btnEditAnnotation?.classList.add("d-none");
        btnCancelProcessing?.classList.add("d-none");
        btnStopStream?.classList.add("d-none");
        liveIndicator?.classList.add("d-none");
        mediaModeBar?.classList.add("d-none");
        processProgressPanel?.classList.add("d-none");
        videoActionsDropdown?.classList.add("d-none");
        hideAllMedia();
    }

    function showImage(src) {
        if (!feedImage) return;
        sourceVideo?.classList.add("d-none");
        annotatedVideo?.classList.add("d-none");
        feedImage.src = src;
        feedImage.classList.remove("d-none");
        feedPlaceholder?.classList.add("d-none");
    }

    function showSourceVideo(url) {
        if (!sourceVideo) return;
        feedImage?.classList.add("d-none");
        annotatedVideo?.classList.add("d-none");
        sourceVideo.src = url;
        sourceVideo.classList.remove("d-none");
        feedPlaceholder?.classList.add("d-none");
    }

    function showAnnotatedVideo(url) {
        if (!annotatedVideo) return;
        feedImage?.classList.add("d-none");
        sourceVideo?.classList.add("d-none");
        annotatedVideo.src = url;
        annotatedVideo.classList.remove("d-none");
        feedPlaceholder?.classList.add("d-none");
    }

    function setMediaMode(mode) {
        mediaMode = mode;
        document.querySelectorAll(".media-mode-btn").forEach(function (btn) {
            btn.classList.toggle("active", btn.dataset.mode === mode);
        });
        if (!activeVideo) return;
        if (mode === "source") {
            showSourceVideo(activeVideo.source_video_url || ("/api/videos/" + activeVideo.db_id + "/media"));
            feedStatus.textContent = "Source Video";
        } else if (mode === "reference") {
            showImage(activeVideo.frame_url);
            feedStatus.textContent = "Reference Frame (zone annotation)";
        } else if (mode === "live_preview") {
            watchingLive = true;
            showImage("/api/videos/" + activeVideo.db_id + "/process-preview?t=" + Date.now());
            feedStatus.textContent = "Live Processing Preview (sampled annotated frames)";
        } else if (mode === "annotated" && activeVideo.annotated_video_url) {
            showAnnotatedVideo(activeVideo.annotated_video_url);
            feedStatus.textContent = "Annotated Result";
        }
    }

    mediaModeBar?.addEventListener("click", function (e) {
        const btn = e.target.closest(".media-mode-btn");
        if (!btn || btn.classList.contains("d-none")) return;
        setMediaMode(btn.dataset.mode);
    });

    // --- Live cameras ----------------------------------------------------------

    function selectCamera(camera, btn) {
        clearActive();
        activeCamera = camera;
        rememberCamera(camera.id);
        cameraReconnectUI.reset();
        btn.classList.add("active");
        activeSourceName.textContent = camera.name;
        sourceMeta.textContent = camera.location || "RTSP stream";
        feedStatus.textContent = "Connecting to stream…";
        liveIndicator?.classList.add("d-none");
        btnStopStream?.classList.remove("d-none");
        if (window.TAVIDM_USER_ROLE === "admin") {
            btnEditAnnotation?.classList.remove("d-none");
            const label = btnEditAnnotation?.querySelector("span");
            if (label) label.textContent = "Edit Camera Annotation";
        }
        showImage(camera.stream_url + "?t=" + Date.now());

        statusPoll = setInterval(function () {
            fetch("/api/cameras/" + camera.id + "/stream-status")
                .then(function (r) { return r.json(); })
                .then(function (payload) {
                    if (activeCamera !== camera) return;
                    liveIndicator?.classList.toggle("d-none", payload.status !== "live" || !payload.running);
                    feedStatus.textContent = "Stream: " + payload.status +
                        (payload.error ? " — " + payload.error : "") +
                        ((payload.diagnostics || []).length
                            ? " — " + payload.diagnostics.join("; ")
                            : "");
                    cameraReconnectUI.observe(camera, payload.status, payload.running);
                })
                .catch(function () {
                    if (activeCamera !== camera) return;
                    liveIndicator?.classList.add("d-none");
                    feedStatus.textContent = "Could not check camera status. Retrying…";
                });
        }, 5000);
    }

    function restoreCamera() {
        const id = rememberCamera();
        if (id === null || !cameraList) return false;
        for (const button of cameraList.querySelectorAll(".camera-item[data-camera]")) {
            const camera = JSON.parse(button.dataset.camera);
            if (String(camera.id) === id) {
                selectCamera(camera, button);
                return true;
            }
        }
        rememberCamera(null);
        return false;
    }

    cameraList?.addEventListener("click", function (e) {
        const btn = e.target.closest(".camera-item");
        if (!btn || !btn.dataset.camera) return;
        let camera;
        try { camera = JSON.parse(btn.dataset.camera); } catch (err) { return; }
        selectCamera(camera, btn);
    });

    btnStopStream?.addEventListener("click", function () {
        if (!activeCamera) return;
        const camera = activeCamera;
        clearActive();
        feedStatus.textContent = "Stopping the camera…";
        fetch("/api/cameras/" + camera.id + "/stop", { method: "POST" })
            .then(function (response) {
                if (!response.ok) throw new Error("Camera stop failed");
                if (!activeCamera && !activeVideo) feedStatus.textContent = "Stream stopped.";
            })
            .catch(function () {
                if (!activeCamera && !activeVideo) feedStatus.textContent = "Could not stop the camera. Select it to check its status.";
            });
    });

    // --- Uploaded videos --------------------------------------------------------

    function describeVideo(video) {
        if (video.processing) return "Processing — see Live Processing Preview / progress.";
        switch (video.status) {
            case "processed": return "Processed — review candidates separately from raw detections.";
            case "ready": return "Annotated and ready for processing.";
            case "annotating": return "Awaiting zone annotation.";
            default: return "Uploaded.";
        }
    }

    function updateActionMenu(video) {
        if (!videoActionsDropdown) return;
        videoActionsDropdown.classList.remove("d-none");
        const menu = document.getElementById("videoActionsMenu");
        if (!menu) return;
        menu.querySelectorAll("[data-action]").forEach(function (item) {
            const action = item.dataset.action;
            let show = true;
            if (action === "watch_live") show = !!video.processing;
            if (action === "preview_annotated" || action === "download_annotated") {
                show = !!video.annotated_video_ready;
            }
            if (action === "edit_annotation") {
                show = !!video.has_annotation && !video.processing;
            }
            item.classList.toggle("d-none", !show);
        });
        document.getElementById("btnModeLivePreview")?.classList.toggle("d-none", !video.processing);
        document.getElementById("btnModeAnnotated")?.classList.toggle("d-none", !video.annotated_video_ready);
        if (btnEditAnnotation) {
            btnEditAnnotation.classList.toggle("d-none", !!video.processing);
            const label = btnEditAnnotation.querySelector("span");
            if (label) label.textContent = video.has_annotation ? "View / Edit Annotation" : "Start / Resume Annotation";
        }
    }

    function openAnnotationEditor(video) {
        if (!video || video.processing || !window.TAVIDM_upload) return;
        const videoId = video.db_id;
        Promise.all([
            fetch("/api/videos/" + videoId + "/annotation").then(function (response) {
                if (!response.ok) throw new Error("Could not load this video's annotation.");
                return response.json();
            }),
            fetch("/api/zone-templates").then(function (response) {
                if (!response.ok) throw new Error("Could not load zone templates.");
                return response.json();
            }),
        ]).then(async function (results) {
            if (!activeVideo || Number(activeVideo.db_id) !== Number(videoId)) return;
            const annotation = results[0].annotation;
            const templates = results[1].templates || [];
            if (!annotation) {
                const response = await fetch("/api/videos/" + videoId + "/frame-status", { cache: "no-store" });
                if (!response.ok) throw new Error("Could not check this video's reference frame.");
                const status = await response.json();
                if (!activeVideo || Number(activeVideo.db_id) !== Number(videoId)) return;
                if (status.state !== "ready") {
                    showToast("Reference Frame", status.error || "The reference frame is still preparing. Try again shortly.", "warning");
                    return;
                }
                video = status.video || video;
            }
            const existingScene = annotation
                ? window.TAVIDMZoneEditor.parseSceneDocument(annotation.zones_json, window.TAVIDM_ZONE_TYPES || [])
                : null;
            window.TAVIDM_upload.openAnnotationWizard({
                video: video,
                frame_url: video.frame_url || ("/api/videos/" + videoId + "/frame"),
                templates: templates,
                frame_ready: true,
                existing_scene: existingScene,
                start_at_editor: !!annotation,
            });
        }).catch(function (error) {
            showToast("Annotation", error.message || "Could not reopen the annotation editor.", "danger");
        });
    }

    function syncVideoRow(videoId, changes) {
        const checkbox = videoList?.querySelector('.bulk-video-check[value="' + videoId + '"]');
        const row = checkbox?.closest(".camera-item-row");
        const button = row?.querySelector(".camera-item");
        if (!button) return;
        let video;
        try { video = JSON.parse(button.dataset.video || "{}"); } catch (err) { video = {}; }
        Object.assign(video, changes || {});
        button.dataset.video = JSON.stringify(video);

        const status = video.processing ? "processing" : (video.status || "uploaded");
        const label = row.querySelector(".video-status-label");
        if (label) {
            const condition = video.condition || "peak";
            label.textContent = condition.charAt(0).toUpperCase() + condition.slice(1) +
                " · " + status.charAt(0).toUpperCase() + status.slice(1);
        }
        row.querySelector(".cam-status-dot")?.classList.toggle("online", !!video.processed);
        row.querySelector(".cam-status-dot")?.classList.toggle("offline", !video.processed);

        if (checkbox) {
            const ready = !!(video.has_annotation && !video.processing &&
                (video.status === "ready" || video.status === "processed"));
            checkbox.disabled = !ready;
            checkbox.setAttribute("data-ready", ready ? "1" : "0");
            if (!ready) checkbox.checked = false;
        }
        if (activeVideo && activeVideo.db_id === Number(videoId)) {
            Object.assign(activeVideo, video);
            sourceMeta.textContent = (video.condition || "peak") + " · " + status;
        }
        refreshBulkButton();
    }

    function selectVideo(video, btn) {
        clearActive();
        activeVideo = video;
        selectionGuard.next(video.db_id);
        btn.classList.add("active");
        activeSourceName.textContent = video.filename;
        sourceMeta.textContent = (video.condition || "peak").charAt(0).toUpperCase() + (video.condition || "peak").slice(1) +
            " · " + video.status;
        feedStatus.textContent = describeVideo(video);
        mediaModeBar?.classList.remove("d-none");
        updateActionMenu(video);
        setMediaMode(video.processing ? "live_preview" : (video.annotated_video_ready ? "annotated" : "source"));

        const canProcess = video.has_annotation && (video.status === "ready" || video.status === "processed") && !video.processing;
        if (canProcess) btnProcess?.classList.remove("d-none");
        if (video.processing) {
            btnCancelProcessing?.classList.remove("d-none");
            processProgressPanel?.classList.remove("d-none");
            pollProcessing(video.db_id);
        } else {
            loadCompletedSummary(video.db_id);
        }
    }

    function hideCrossingSummary() {
        if (crossingBody) crossingBody.textContent = "";
        crossingPanel?.classList.add("d-none");
    }

    function renderCrossingSummary(videoId, payload, extra) {
        if (!crossingPanel || !crossingBody) return;
        const options = extra || {};
        const key = String(videoId);
        const model = CrossingSummary.buildModel(payload, {
            vehicleClasses: vehicleCrossingClasses,
            cached: completedCrossings[key],
            history: options.history || null,
            historyFailed: !!options.historyFailed,
        });
        if (model.result && (model.kind === "current" || model.kind === "earlier")) {
            completedCrossings[key] = model.result;
        }
        if (model.kind === "none") {
            hideCrossingSummary();
            return;
        }
        CrossingSummary.render(crossingBody, model, document);
        crossingPanel.classList.remove("d-none");
    }

    // Process-status stays the live-progress path. When its run is not the
    // current completed result, the earlier crossings come from video history.
    // The loader drops a history response when a newer status snapshot for this
    // page has already been applied, including a newer snapshot for the same video.
    const crossingLoader = CrossingSummary.createCrossingLoader({
        guard: selectionGuard,
        cache: completedCrossings,
        fetchHistory: function (videoId) {
            return fetch("/api/videos/" + videoId + "/history")
                .then(function (r) {
                    if (!r.ok) throw new Error("history failed");
                    return r.json();
                });
        },
        render: function (videoId, payload, extra) {
            renderCrossingSummary(videoId, payload, extra);
        },
    });

    function showCrossingForStatus(videoId, token, payload) {
        crossingLoader.showStatus(videoId, token, payload);
    }

    function loadCompletedSummary(videoId) {
        const token = selectionGuard.current();
        fetch("/api/videos/" + videoId + "/process-status")
            .then(function (r) { return r.json(); })
            .then(function (payload) {
                showCrossingForStatus(videoId, token, payload);
            })
            .catch(function () {
                if (selectionGuard.isCurrent(token, videoId)) hideCrossingSummary();
            });
    }

    videoList?.addEventListener("click", function (e) {
        if (e.target.closest(".bulk-check-wrap")) return;
        const deleteButton = e.target.closest(".video-delete-button");
        const btn = deleteButton
            ? deleteButton.closest(".camera-item-row").querySelector(".camera-item")
            : e.target.closest(".camera-item");
        if (!btn || !btn.dataset.video) return;
        let video;
        try { video = JSON.parse(btn.dataset.video); } catch (err) { return; }
        if (deleteButton) {
            openDeleteVideo(video, deleteButton);
            return;
        }
        selectVideo(video, btn);
    });

    btnEditAnnotation?.addEventListener("click", function () {
        if (!activeCamera) { openAnnotationEditor(activeVideo); return; }
        const camera = activeCamera;
        fetch("/api/cameras/" + camera.id + "/annotation-frame", { cache: "no-store" })
            .then(function (response) {
                if (!response.ok) throw new Error("Start the camera and wait for a frame before editing.");
                return response.blob();
            }).then(function (blob) {
                if (!activeCamera || activeCamera.id !== camera.id) return;
                window.TAVIDM_upload.openAnnotationWizard({
                    camera: camera,
                    frame_url: URL.createObjectURL(blob),
                    frame_ready: true,
                    existing_scene: camera.zones_json,
                    start_at_editor: true,
                    on_camera_saved: function (updated) {
                        Object.assign(camera, updated);
                        const row = cameraList?.querySelector('.camera-item.active');
                        if (row) row.dataset.camera = JSON.stringify(camera);
                        if (activeCamera && activeCamera.id === camera.id) {
                            const stream = updated.stream_status || {};
                            const attach = cameraReconnectUI.begin(camera, stream.status, stream.running);
                            if (attach === "stopped") {
                                feedStatus.textContent = "Annotation saved; camera stream remains stopped." + (stream.error ? " — " + stream.error : "");
                            } else if (attach === "error" && stream.error) {
                                feedStatus.textContent = "Annotation saved, but camera restart failed: " + stream.error;
                            } else if (attach === "waiting") {
                                feedStatus.textContent = "Saved. Waiting for the updated camera worker to restart…";
                            }
                        }
                    },
                });
            }).catch(function (error) { showToast("Camera Annotation", error.message, "danger"); });
    });

    function formatSec(sec) {
        if (sec == null || sec === "") return "—";
        const n = Number(sec);
        if (!isFinite(n)) return "—";
        if (n < 60) return n.toFixed(1) + "s";
        const m = Math.floor(n / 60);
        const s = Math.round(n % 60);
        return m + "m " + s + "s";
    }

    function updateProgressUI(payload) {
        if (!processProgressPanel) return;
        processProgressPanel.classList.remove("d-none");
        const stage = payload.stage || payload.job_state || "—";
        const pct = Math.max(0, Math.min(100, Number(payload.progress_percent || 0)));
        document.getElementById("ppStage").textContent = String(stage).replace(/_/g, " ");
        document.getElementById("ppPercent").textContent = pct.toFixed(1) + "%";
        const bar = document.getElementById("ppBar");
        if (bar) {
            bar.style.width = pct + "%";
            bar.setAttribute("aria-valuenow", String(Math.round(pct)));
        }
        const frames = (payload.frames_processed != null ? payload.frames_processed : "—") +
            " / " + (payload.total_frames != null ? payload.total_frames : "—");
        document.getElementById("ppFrames").textContent = frames;
        document.getElementById("ppElapsed").textContent = formatSec(payload.elapsed_sec);
        document.getElementById("ppFps").textContent = payload.processing_fps != null ? Number(payload.processing_fps).toFixed(2) : "—";
        document.getElementById("ppEta").textContent = payload.eta_sec != null ? formatSec(payload.eta_sec) : "—";
        document.getElementById("ppDetections").textContent = payload.detection_records != null ? payload.detection_records : "—";
        document.getElementById("ppCandidates").textContent = payload.violation_candidates != null ? payload.violation_candidates : "—";
        const classes = payload.class_counts || {};
        const classText = Object.keys(classes).length
            ? Object.keys(classes).map(function (k) { return k + ": " + classes[k]; }).join(", ")
            : "—";
        document.getElementById("ppClasses").textContent = classText;
        const crossings = CrossingSummary.readCounts(payload.crossing_counts, vehicleCrossingClasses);
        document.getElementById("ppCrossings").textContent = payload.vehicles_crossed == null
            ? "Requires a configured counting line"
            : payload.vehicles_crossed + (crossings.rows.length
                ? " (" + crossings.rows.map(function (row) { return row.label + ": " + row.count; }).join(", ") + ")"
                : "");
        if (payload.queue_position != null && payload.queue_position > 0) {
            document.getElementById("ppStage").textContent = "queued (position " + payload.queue_position + ")";
        }
    }

    function showCompletionSummary(payload) {
        const box = document.getElementById("ppCompletionSummary");
        if (!box) return;
        const classes = payload.class_counts || {};
        const classLines = Object.keys(classes).map(function (k) {
            return "<li>" + esc(k) + ": " + esc(classes[k]) + " frame-level detection records</li>";
        }).join("");
        box.classList.remove("d-none");
        box.innerHTML =
            "<div class='small'>" +
            "<div><strong>Model:</strong> " + esc(payload.model_identifier || "YOLOv8m") + "</div>" +
            "<div><strong>Duration:</strong> " + esc(formatSec(payload.elapsed_sec)) +
            " · Source: " + esc(formatSec(payload.source_duration_sec)) + "</div>" +
            "<div><strong>Frame-level detection records:</strong> " + esc(payload.detection_records || 0) +
            (payload.unique_tracks != null ? " · ByteTrack IDs observed (diagnostic): " + esc(payload.unique_tracks) : "") + "</div>" +
            "<div><strong>Vehicle line crossings:</strong> see “Vehicle line crossings by class” below.</div>" +
            "<div><strong>Violation candidates (rule hits, not confirmed violations):</strong> " + esc(payload.violation_candidates || 0) +
            ' · <a href="/review-queue">Open Review Queue</a></div>' +
            (classLines ? "<div class='mt-1'>Frame-level detection records by class (not vehicle counts):</div><ul class='mb-1'>" + classLines + "</ul>" : "") +
            (payload.annotated_video_url
                ? '<div class="mt-1"><button type="button" class="btn btn-sm btn-outline-secondary me-1" id="btnPreviewAnnotatedDone">Preview Annotated</button>' +
                  '<a class="btn btn-sm btn-outline-danger" href="' + esc(payload.annotated_video_url) + '?download=1">Download Annotated</a></div>'
                : "") +
            "</div>";
        document.getElementById("btnPreviewAnnotatedDone")?.addEventListener("click", function () {
            if (activeVideo) {
                activeVideo.annotated_video_ready = true;
                activeVideo.annotated_video_url = payload.annotated_video_url;
                updateActionMenu(activeVideo);
                setMediaMode("annotated");
            }
        });
    }

    function pollProcessing(videoId) {
        const token = selectionGuard.current();
        if (!selectionGuard.isCurrent(token, videoId)) return;
        if (statusPoll) clearInterval(statusPoll);
        const tick = function () {
            fetch("/api/videos/" + videoId + "/process-status")
                .then(function (r) { return r.json(); })
                .then(function (payload) {
                    if (!selectionGuard.isCurrent(token, videoId)) return;
                    if (!payload.success) return;
                    updateProgressUI(payload);
                    showCrossingForStatus(videoId, token, payload);
                    if (watchingLive && mediaMode === "live_preview" && feedImage && !feedImage.src.includes("process-preview")) {
                        showImage("/api/videos/" + videoId + "/process-preview?t=" + Date.now());
                    }
                    // An earlier completed result never marks this attempt complete.
                    if (CrossingSummary.attemptCompleted(payload)) {
                        clearInterval(statusPoll);
                        statusPoll = null;
                        feedStatus.textContent = "Processing complete.";
                        if (activeVideo && activeVideo.db_id === videoId) {
                            activeVideo.processing = false;
                            activeVideo.processed = true;
                            activeVideo.status = "processed";
                            activeVideo.annotated_video_ready = !!payload.annotated_video_ready;
                            activeVideo.annotated_video_url = payload.annotated_video_url;
                            updateActionMenu(activeVideo);
                            btnProcess?.classList.remove("d-none");
                            btnCancelProcessing?.classList.add("d-none");
                        }
                        syncVideoRow(videoId, {
                            processing: false,
                            processed: true,
                            status: "processed",
                            annotated_video_ready: !!payload.annotated_video_ready,
                            annotated_video_url: payload.annotated_video_url,
                        });
                        showCompletionSummary(payload);
                        showToast("Processing Complete", "Detection records persisted; candidates sent to review when rules fired.", "success");
                        refreshAlerts();
                    } else if (payload.job_state === "error" || payload.stage === "failed") {
                        clearInterval(statusPoll);
                        statusPoll = null;
                        feedStatus.textContent = "Processing failed: " + (payload.error || payload.job_error || "unknown error");
                        showToast("Processing Failed", payload.error || payload.job_error || "Unknown error.", "danger");
                        if (activeVideo && activeVideo.db_id === videoId) {
                            activeVideo.processing = false;
                            btnProcess?.classList.remove("d-none");
                            btnCancelProcessing?.classList.add("d-none");
                        }
                        syncVideoRow(videoId, {
                            processing: false,
                            status: payload.video_status || (activeVideo?.processed ? "processed" : "ready"),
                        });
                    } else if (payload.job_state === "cancelled" || payload.stage === "cancelled") {
                        clearInterval(statusPoll); statusPoll = null;
                        feedStatus.textContent = "Processing cancelled.";
                        btnCancelProcessing?.classList.add("d-none");
                        btnCancelProcessing.disabled = false;
                        btnCancelProcessing.innerHTML = '<i class="bi bi-stop-circle me-1"></i> Stop Processing';
                        btnProcess?.classList.remove("d-none");
                        if (activeVideo) activeVideo.processing = false;
                        syncVideoRow(videoId, {
                            processing: false,
                            status: payload.video_status || (activeVideo?.processed ? "processed" : "ready"),
                        });
                        showToast("Processing Cancelled", "Partial results from this attempt are not current.", "info");
                    }
                });
        };
        tick();
        statusPoll = setInterval(tick, 1500);
    }

    const processConfirmModal = document.getElementById("processConfirmModal");
    const pcViolationList = document.getElementById("pcViolationList");
    let pendingProcessVideo = null;

    function templateNameFor(video) {
        if (!video || !video.template_id) return "—";
        const tpls = window.TAVIDM_ZONE_TEMPLATES || [];
        const tpl = tpls.find(function (t) { return t.id === video.template_id; });
        return tpl ? tpl.template_name : "—";
    }

    function humanFileSize(bytes) {
        if (!bytes) return "—";
        if (bytes < 1024) return bytes + " B";
        if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
        return (bytes / (1024 * 1024)).toFixed(1) + " MB";
    }

    function buildProcessChecklist() {
        const catalog = window.TAVIDM_VIOLATION_CATALOG || [];
        const enabled = new Set(window.TAVIDM_ENABLED_VIOLATIONS || []);
        const Sw = window.TavidmViolationSwitch;
        if (!pcViolationList) return;
        if (!catalog.length) {
            pcViolationList.innerHTML = '<div class="text-muted small">No violation types available.</div>';
            return;
        }
        pcViolationList.innerHTML = catalog.map(function (v) {
            const checked = enabled.has(v.name);
            const badge = !v.toggleable
                ? '<span class="badge bg-secondary-subtle text-secondary ms-2">planned</span>'
                : (v.implemented
                    ? '<span class="badge bg-success-subtle text-success ms-2">implemented</span>'
                    : '<span class="badge bg-warning-subtle text-warning ms-2">partial</span>');
            let reason = "";
            if (!v.toggleable) reason = "Planned — cannot be enabled yet.";
            else if (!v.implemented) reason = "Partial / model-dependent capability.";
            return Sw.render({
                name: v.name,
                id: "pcv-" + v.name.replace(/[^a-z0-9]/gi, "_"),
                checked: checked && v.toggleable,
                disabled: !v.toggleable,
                reason: reason,
                badgeHtml: badge,
                inputClass: "pc-violation-toggle",
            });
        }).join("");
        pcViolationList.querySelectorAll("input[role='switch']").forEach(Sw.sync);
    }

    function openProcessConfirm(video) {
        if (!video) return;
        pendingProcessVideo = video;
        const fn = document.getElementById("pcFilename");
        const cond = document.getElementById("pcCondition");
        const fs = document.getElementById("pcFilesize");
        const tpl = document.getElementById("pcTemplate");
        if (fn) fn.textContent = video.filename || "—";
        if (cond) cond.textContent = (video.condition || "peak").charAt(0).toUpperCase() + (video.condition || "peak").slice(1);
        if (fs) fs.textContent = humanFileSize(video.file_size_bytes);
        if (tpl) tpl.textContent = templateNameFor(video);
        buildProcessChecklist();
        const modal = processConfirmModal ? bootstrap.Modal.getOrCreateInstance(processConfirmModal) : null;
        if (modal) modal.show();
    }

    function collectEnabledViolations() {
        return Array.from(document.querySelectorAll(".pc-violation-toggle:checked"))
            .map(function (el) { return el.value; });
    }

    function selectedViewerMode() {
        const el = document.querySelector('input[name="pcViewerMode"]:checked');
        return el ? el.value : "background";
    }

    document.getElementById("btnConfirmProcess")?.addEventListener("click", function () {
        if (!pendingProcessVideo) return;
        const videoId = pendingProcessVideo.db_id;
        const enabled = collectEnabledViolations();
        const viewerMode = selectedViewerMode();
        const modal = processConfirmModal ? bootstrap.Modal.getOrCreateInstance(processConfirmModal) : null;
        if (modal) modal.hide();
        btnProcess?.classList.add("d-none");
        fetch("/api/videos/" + videoId + "/process", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ enabled_violations: enabled, viewer_mode: viewerMode }),
        })
            .then(function (r) { return r.json(); })
            .then(function (payload) {
                if (payload.success) {
                    if (activeVideo) {
                        activeVideo.processing = true;
                        activeVideo.status = "processing";
                        updateActionMenu(activeVideo);
                    }
                    syncVideoRow(videoId, { processing: true, status: "processing" });
                    btnCancelProcessing?.classList.remove("d-none");
                    watchingLive = viewerMode === "watch_live";
                    if (watchingLive) setMediaMode("live_preview");
                    processProgressPanel?.classList.remove("d-none");
                    feedStatus.textContent = payload.queued
                        ? (payload.message || "Processing queued.")
                        : "Processing with YOLOv8m + ByteTrack…";
                    showToast("Processing Started", (activeVideo && activeVideo.filename) + (payload.queued ? " (queued)" : ""), "info");
                    pollProcessing(videoId);
                } else {
                    showToast("Error", payload.error || "Could not start processing.", "danger");
                    btnProcess?.classList.remove("d-none");
                }
            });
    });

    btnProcess?.addEventListener("click", function () {
        if (!activeVideo) return;
        openProcessConfirm(activeVideo);
    });

    btnCancelProcessing?.addEventListener("click", function () {
        if (!activeVideo || !confirm("Stop processing this video? Partial results from this attempt will not be used.")) return;
        btnCancelProcessing.disabled = true;
        btnCancelProcessing.textContent = "Stopping…";
        fetch("/api/videos/" + activeVideo.db_id + "/process-status").then(function (r) { return r.json(); })
            .then(function (status) {
                return fetch("/api/videos/" + activeVideo.db_id + "/process-cancel", {
                    method: "POST", headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ run_id: status.run_id })
                });
            }).then(function (r) { return r.json(); }).then(function (payload) {
                if (!payload.success) throw new Error(payload.error || "Could not stop processing.");
                feedStatus.textContent = payload.state === "cancelled" ? "Processing cancelled." : "Stopping…";
            }).catch(function (err) {
                showToast("Stop Failed", err.message, "danger");
                btnCancelProcessing.disabled = false;
            });
    });

    // Actions menu
    document.getElementById("videoActionsMenu")?.addEventListener("click", function (e) {
        const item = e.target.closest("[data-action]");
        if (!item || !activeVideo) return;
        const action = item.dataset.action;
        if (action === "preview_source") setMediaMode("source");
        else if (action === "watch_live") { watchingLive = true; setMediaMode("live_preview"); }
        else if (action === "preview_annotated") setMediaMode("annotated");
        else if (action === "download_annotated" && activeVideo.annotated_video_url) {
            window.location.href = activeVideo.annotated_video_url + "?download=1";
        } else if (action === "history") openHistory(activeVideo.db_id);
        else if (action === "edit_annotation") {
            openAnnotationEditor(activeVideo);
        }
        else if (action === "reprocess") openProcessConfirm(activeVideo);
        else if (action === "remove_results") {
            if (!confirm("Remove processing results for " + activeVideo.filename + "? Source and annotation are kept.")) return;
            fetch("/api/videos/" + activeVideo.db_id + "/remove-results", { method: "POST" })
                .then(function (r) { return r.json().then(function (j) { return { ok: r.ok, j: j }; }); })
                .then(function (res) {
                    if (!res.ok) {
                        showToast("Blocked", res.j.error || "Could not remove results.", "warning");
                        return;
                    }
                    activeVideo.processed = false;
                    activeVideo.status = "ready";
                    activeVideo.annotated_video_ready = false;
                    activeVideo.annotated_video_url = null;
                    updateActionMenu(activeVideo);
                    processProgressPanel?.classList.add("d-none");
                    setMediaMode("source");
                    showToast("Results Removed", "Video is ready to process again.", "success");
                });
        } else if (action === "delete_video") {
            openDeleteVideo(activeVideo, videoActionsDropdown.querySelector(".dropdown-toggle"));
        }
    });

    function openDeleteVideo(video, trigger) {
        if (!deleteModal || pendingDeleteVideo) return;
        pendingDeleteVideo = { dbId: video.db_id, filename: video.filename };
        deleteTrigger = trigger;
        document.getElementById("deleteVideoFilename").textContent = video.filename;
        deleteInput.value = "";
        deleteConfirmedDependents.checked = false;
        deleteError.classList.add("d-none");
        updateDeleteConfirmation();
        bootstrap.Modal.getOrCreateInstance(deleteModal).show();
    }

    function updateDeleteConfirmation() {
        confirmDeleteButton.disabled = deletingVideo || !pendingDeleteVideo ||
            deleteInput.value !== pendingDeleteVideo.filename;
    }

    deleteInput?.addEventListener("input", updateDeleteConfirmation);
    deleteModal?.addEventListener("shown.bs.modal", function () { deleteInput.focus(); });
    deleteModal?.addEventListener("hide.bs.modal", function (event) {
        if (deletingVideo) event.preventDefault();
    });
    deleteModal?.addEventListener("hidden.bs.modal", function () {
        pendingDeleteVideo = null;
        updateDeleteConfirmation();
        if (deleteTrigger?.isConnected) deleteTrigger.focus();
        deleteTrigger = null;
    });

    confirmDeleteButton?.addEventListener("click", async function () {
        updateDeleteConfirmation();
        if (confirmDeleteButton.disabled) return;
        const { dbId, filename } = pendingDeleteVideo;
        deletingVideo = true;
        updateDeleteConfirmation();
        deleteError.classList.add("d-none");
        deleteInput.disabled = true;
        deleteConfirmedDependents.disabled = true;
        confirmDeleteButton.textContent = "Deleting…";
        let result;
        try {
            const response = await fetch("/api/videos/" + dbId, {
                method: "DELETE",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    confirm_filename: filename,
                    delete_confirmed_dependents: deleteConfirmedDependents.checked,
                }),
            });
            const payload = await response.json();
            if (response.ok && payload.success) result = payload;
            else deleteError.textContent = payload.error || "Could not delete this video.";
        } catch (error) {
            deleteError.textContent = "Could not verify the deletion. Refresh Uploaded Videos to check before retrying.";
        } finally {
            deletingVideo = false;
            deleteInput.disabled = false;
            deleteConfirmedDependents.disabled = false;
            confirmDeleteButton.textContent = "Delete Permanently";
            updateDeleteConfirmation();
        }
        if (!result) {
            deleteError.classList.remove("d-none");
            return;
        }

        if (activeVideo?.db_id === dbId) {
            clearActive();
            activeSourceName.textContent = "Select a camera or video";
            sourceMeta.textContent = "—";
            feedStatus.textContent = "No source selected";
        }
        const row = findVideoButton(dbId)?.closest(".camera-item-row");
        const nextRow = row?.nextElementSibling?.classList.contains("camera-item-row")
            ? row.nextElementSibling : row?.previousElementSibling;
        deleteTrigger = nextRow?.querySelector(".camera-item") || document.getElementById("uploadedVideosHeading");
        row?.remove();
        document.getElementById("uploadedVideosEmpty").classList.toggle("d-none", !!videoList.querySelector(".camera-item-row"));
        refreshBulkButton();
        bootstrap.Modal.getOrCreateInstance(deleteModal).hide();
        const message = filename + " removed.";
        showToast("Video Deleted",
            result.cleanup_warning ? message + " " + result.cleanup_warning : message,
            result.cleanup_warning ? "warning" : "success");
    });

    function openHistory(videoId) {
        fetch("/api/videos/" + videoId + "/history")
            .then(function (r) { return r.json(); })
            .then(function (payload) {
                if (!payload.success) {
                    showToast("Error", payload.error || "Could not load history.", "danger");
                    return;
                }
                const v = payload.video || {};
                const runs = payload.processing_runs || [];
                const events = payload.history_events || [];
                const body = document.getElementById("videoHistoryBody");
                const esc = function (s) {
                    const d = document.createElement("div");
                    d.textContent = s == null ? "" : String(s);
                    return d.innerHTML;
                };
                const recorded = payload.recording_time_known ? esc(payload.recorded_at) : "Unknown";
                const dur = (v.duration != null ? esc(v.duration) : null)
                    || (payload.source_duration_sec != null ? esc(payload.source_duration_sec) + "s" : "—");
                body.innerHTML =
                    "<dl class='row small mb-3'>" +
                    "<dt class='col-sm-4'>Filename</dt><dd class='col-sm-8'>" + esc(v.filename || "—") + "</dd>" +
                    "<dt class='col-sm-4'>Uploaded by</dt><dd class='col-sm-8'>" + esc((payload.uploader && payload.uploader.username) || "—") + "</dd>" +
                    "<dt class='col-sm-4'>Upload time</dt><dd class='col-sm-8'>" + esc(v.created_at || "—") + "</dd>" +
                    "<dt class='col-sm-4'>Recording time</dt><dd class='col-sm-8'>" + recorded + "</dd>" +
                    "<dt class='col-sm-4'>File size</dt><dd class='col-sm-8'>" + esc(humanFileSize(v.file_size_bytes)) + "</dd>" +
                    "<dt class='col-sm-4'>Duration</dt><dd class='col-sm-8'>" + dur + "</dd>" +
                    "<dt class='col-sm-4'>Status</dt><dd class='col-sm-8'>" + esc(v.status || "—") + "</dd>" +
                    "<dt class='col-sm-4'>Condition</dt><dd class='col-sm-8'>" + esc(v.condition || "—") + "</dd>" +
                    "<dt class='col-sm-4'>Template</dt><dd class='col-sm-8'>" + esc((payload.template && payload.template.template_name) || "—") + "</dd>" +
                    "<dt class='col-sm-4'>Current detections</dt><dd class='col-sm-8'>" +
                    esc((payload.detection_summary && payload.detection_summary.detection_records) || 0) +
                    " · candidates " + esc((payload.detection_summary && payload.detection_summary.violation_candidates) || 0) +
                    "</dd>" +
                    "</dl>" +
                    "<h6>Processing runs</h6>" +
                    (runs.length ? "<ul class='small'>" + runs.map(function (r) {
                        const rules = Array.isArray(r.enabled_violations)
                            ? r.enabled_violations.join(", ")
                            : "—";
                        let annotationSummary = "annotation snapshot unavailable";
                        try {
                            const geometry = typeof r.geometry_snapshot_json === "string"
                                ? JSON.parse(r.geometry_snapshot_json) : (r.geometry_snapshot_json || {});
                            const scene = geometry.scene_annotation || {};
                            const objectCount = ["zones", "lanes", "flow_arrows", "threshold_lines", "markings", "signs", "activity_regions"]
                                .reduce(function (sum, key) {
                                    return sum + (Array.isArray(scene[key]) ? scene[key].length : 0);
                                }, 0);
                            annotationSummary = "annotation #" + (geometry.annotation_id || "—") +
                                " · scene objects=" + objectCount;
                        } catch (err) { /* retain unavailable summary */ }
                        return "<li>Run #" + esc(r.id) +
                            (r.is_current_result ? " <strong>(current result)</strong>" : "") +
                            (r.is_latest_attempt && !r.is_current_result
                                ? " <em>(latest attempt)</em>"
                                : "") +
                            " · " + esc(r.status) +
                            " · detections=" + esc(r.detection_records != null ? r.detection_records : "—") +
                            " · mode=" + esc(r.viewer_mode || "background") +
                            " · model=" + esc(r.model_identifier || "—") +
                            " · queued=" + esc(r.queued_at || "—") +
                            " · start=" + esc(r.started_at || "—") +
                            " · finish=" + esc(r.finished_at || "—") +
                            " · candidates=" + esc(r.violation_candidates || 0) +
                            " · " + esc(annotationSummary) +
                            " · rules=[" + esc(rules) + "]" +
                            (r.error_message ? " · error=" + esc(r.error_message) : "") +
                            "</li>";
                    }).join("") + "</ul>" : "<p class='small text-muted'>No runs yet.</p>") +
                    "<h6>Events</h6>" +
                    (events.length ? "<ul class='small'>" + events.map(function (ev) {
                        let detail = "";
                        try {
                            const d = typeof ev.detail_json === "string" ? JSON.parse(ev.detail_json) : (ev.detail || {});
                            if (d && d.message) detail = " — " + esc(d.message);
                        } catch (err) { /* ignore */ }
                        return "<li>" + esc(ev.created_at) + " · " + esc(ev.event_type) + detail + "</li>";
                    }).join("") + "</ul>" : "<p class='small text-muted'>No events.</p>");
                bootstrap.Modal.getOrCreateInstance(document.getElementById("videoHistoryModal")).show();
            });
    }

    // Bulk processing
    function eligibleBulkChecks() {
        return Array.from(videoList?.querySelectorAll(".bulk-video-check") || []).filter(function (cb) {
            return !cb.disabled && cb.getAttribute("data-ready") === "1";
        });
    }

    function syncSelectAllState() {
        const selectAll = document.getElementById("bulkSelectAll");
        if (!selectAll) return;
        const eligible = eligibleBulkChecks();
        const checked = eligible.filter(function (cb) { return cb.checked; });
        selectAll.checked = eligible.length > 0 && checked.length === eligible.length;
        selectAll.indeterminate = checked.length > 0 && checked.length < eligible.length;
    }

    function refreshBulkButton() {
        const checked = eligibleBulkChecks().filter(function (cb) { return cb.checked; });
        btnProcessSelected?.classList.toggle("d-none", checked.length === 0);
        syncSelectAllState();
    }

    document.getElementById("bulkSelectAll")?.addEventListener("change", function (e) {
        const on = !!e.target.checked;
        eligibleBulkChecks().forEach(function (cb) { cb.checked = on; });
        e.target.indeterminate = false;
        refreshBulkButton();
    });

    videoList?.addEventListener("change", function (e) {
        if (e.target.classList.contains("bulk-video-check")) {
            refreshBulkButton();
        }
    });
    btnProcessSelected?.addEventListener("click", function () {
        const ids = eligibleBulkChecks().filter(function (cb) { return cb.checked; }).map(function (cb) {
            return Number(cb.value);
        });
        if (!ids.length) return;
        btnProcessSelected.disabled = true;
        fetch("/api/videos/process-bulk", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ video_ids: ids }),
        })
            .then(function (r) { return r.json(); })
            .then(function (payload) {
                btnProcessSelected.disabled = false;
                if (!payload.success) {
                    showToast("Bulk Failed", payload.error || "Could not queue videos.", "danger");
                    return;
                }
                const msg = "Accepted " + (payload.accepted || []).length +
                    ", rejected " + (payload.rejected || []).length +
                    ", already queued " + (payload.already_queued || []).length;
                showToast("Bulk Processing", msg, "info");
                (payload.accepted || []).forEach(function (a) {
                    const label = videoList.querySelector('.video-status-label[data-db-id="' + a.video_id + '"]');
                    if (label) label.textContent = "Queued · pos " + (a.queue_position || "?");
                    const cb = videoList.querySelector('.bulk-video-check[value="' + a.video_id + '"]');
                    if (cb) {
                        cb.checked = false;
                        cb.disabled = true;
                        cb.setAttribute("data-ready", "0");
                    }
                });
                refreshBulkButton();
            })
            .catch(function () {
                btnProcessSelected.disabled = false;
                showToast("Bulk Failed", "Network error.", "danger");
            });
    });

    // --- Cross-video processing jobs ------------------------------------------

    const liveActiveJobs = document.getElementById("liveActiveJobs");
    const liveCompletedJobs = document.getElementById("liveCompletedJobs");
    const jobsTarget = window.TAVIDMProcessingJobs?.parseLiveMonitorTarget(window.location.search) || {
        videoId: null, runId: null, tab: "active",
    };
    let jobsTargetApplied = false;

    function setJobsTab(tab) {
        const completed = tab === "completed";
        liveActiveJobs?.classList.toggle("d-none", completed);
        liveCompletedJobs?.classList.toggle("d-none", !completed);
        document.querySelectorAll("[data-jobs-tab]").forEach(function (button) {
            const selected = button.dataset.jobsTab === (completed ? "completed" : "active");
            button.classList.toggle("active", selected);
            button.setAttribute("aria-selected", selected ? "true" : "false");
        });
    }

    document.getElementById("processingJobsWorkspace")?.addEventListener("click", function (event) {
        const tab = event.target.closest("[data-jobs-tab]");
        if (tab) setJobsTab(tab.dataset.jobsTab);
    });

    function findVideoButton(videoId) {
        return Array.from(videoList?.querySelectorAll(".camera-item[data-video]") || []).find(function (button) {
            try { return Number(JSON.parse(button.dataset.video).db_id) === Number(videoId); }
            catch (error) { return false; }
        }) || null;
    }

    function openJob(job) {
        const button = findVideoButton(job.video_id);
        if (!button) {
            showToast("Video unavailable", "This processing history entry no longer has a video.", "warning");
            return;
        }
        let video;
        try { video = JSON.parse(button.dataset.video); } catch (error) { return; }
        const isActive = job.status === "queued" || job.status === "running";
        Object.assign(video, {
            processing: isActive,
            status: isActive ? "processing" : (job.video_status || video.status),
            processed: job.status === "completed" && job.is_current_result ? true : video.processed,
            latest_run_id: job.id,
            annotated_video_ready: !!job.annotated_video_url,
            annotated_video_url: job.annotated_video_url || null,
        });
        button.dataset.video = JSON.stringify(video);
        selectVideo(video, button);
        if (!isActive && job.annotated_video_url) setMediaMode("annotated");
        window.history.replaceState({}, "", job.live_monitor_url);
    }

    function jobCard(job, active) {
        const card = document.createElement("article");
        card.className = "live-job-card";
        card.dataset.runId = String(job.id);
        const title = document.createElement("div");
        title.className = "d-flex justify-content-between gap-2";
        const name = document.createElement("span");
        name.className = "live-job-card-title";
        name.textContent = job.filename;
        const state = document.createElement("span");
        state.className = "badge text-bg-" + (job.status === "completed" ? "success" : job.status === "failed" ? "danger" : job.status === "cancelled" ? "secondary" : "warning");
        state.textContent = window.TAVIDMProcessingJobs.describeJobState(job);
        title.append(name, state);
        const meta = document.createElement("div");
        meta.className = "live-job-card-meta";
        meta.textContent = active
            ? "Run #" + job.id + " · " + (job.stage || job.status) + " · " + Math.round(Number(job.progress_percent) || 0) + "%" +
              (job.queue_position ? " · queue " + job.queue_position : "") +
              (job.processing_fps != null ? " · " + Number(job.processing_fps).toFixed(1) + " FPS" : "")
            : "Run #" + job.id + " · finished " + (job.finished_at || "—") + " · observations " +
              (job.detection_records || 0) + " · candidates " + (job.violation_candidates || 0) +
              (job.vehicles_crossed == null ? "" : " · crossed " + job.vehicles_crossed);
        const actions = document.createElement("div");
        actions.className = "live-job-card-actions";
        const open = document.createElement("button");
        open.type = "button";
        open.className = "btn btn-sm btn-outline-secondary";
        open.textContent = active ? "Watch" : (job.annotated_video_url ? "Preview result" : "Open video");
        open.addEventListener("click", function () { openJob(job); });
        actions.appendChild(open);
        if (job.download_url) {
            const download = document.createElement("a");
            download.className = "btn btn-sm btn-outline-danger";
            download.href = job.download_url;
            download.textContent = "Download";
            actions.appendChild(download);
        }
        if (active && job.can_stop) {
            const stop = document.createElement("button");
            stop.type = "button";
            stop.className = "btn btn-sm btn-outline-danger";
            stop.textContent = "Stop";
            stop.addEventListener("click", function () {
                if (!confirm("Stop processing " + job.filename + "? Partial results will not be used.")) return;
                stop.disabled = true;
                fetch("/api/videos/" + job.video_id + "/process-cancel", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ run_id: job.id }),
                }).then(function (response) { return response.json(); }).then(function (payload) {
                    if (!payload.success) throw new Error(payload.error || "Could not stop processing.");
                    window.TAVIDMProcessingJobs.controller?.refresh();
                }).catch(function (error) {
                    stop.disabled = false;
                    showToast("Stop failed", error.message, "danger");
                });
            });
            actions.appendChild(stop);
        }
        card.append(title, meta, actions);
        return card;
    }

    function renderLiveJobs(snapshot) {
        const active = Array.isArray(snapshot.active) ? snapshot.active : [];
        const recent = Array.isArray(snapshot.recent) ? snapshot.recent : [];
        document.getElementById("liveActiveJobsCount").textContent = String(active.length);
        [
            [liveActiveJobs, active, true, "No videos are queued or processing."],
            [liveCompletedJobs, recent, false, "No completed, failed, or cancelled jobs yet."],
        ].forEach(function (entry) {
            const container = entry[0];
            if (!container) return;
            container.replaceChildren();
            if (!entry[1].length) {
                const empty = document.createElement("p");
                empty.className = "text-muted small p-3 mb-0";
                empty.textContent = entry[3];
                container.appendChild(empty);
            } else {
                entry[1].forEach(function (job) { container.appendChild(jobCard(job, entry[2])); });
            }
        });
        active.forEach(function (job) { syncVideoRow(job.video_id, { processing: true, status: "processing" }); });
        if (!jobsTargetApplied && (jobsTarget.videoId || jobsTarget.runId)) {
            const all = active.concat(recent);
            const requested = all.find(function (job) {
                return jobsTarget.runId ? job.id === jobsTarget.runId : job.video_id === jobsTarget.videoId;
            });
            jobsTargetApplied = true;
            setJobsTab(jobsTarget.tab);
            if (requested) openJob(requested);
            else showToast("Processing job unavailable", "The requested job is no longer available in recent history.", "warning");
        }
    }

    document.addEventListener("tavidm:processing-jobs-updated", function (event) {
        renderLiveJobs(event.detail.snapshot);
    });
    const initialJobsSnapshot = window.TAVIDMProcessingJobs?.controller?.getSnapshot();
    if (initialJobsSnapshot) renderLiveJobs(initialJobsSnapshot);
    setJobsTab(jobsTarget.tab);

    // A page refresh does not start another processing run. Re-select the
    // active upload so the operator immediately sees the existing run's
    // persisted progress and the page resumes its status polling.
    if (!jobsTarget.videoId && !jobsTarget.runId && !restoreCamera() && videoList) {
        const activeRow = Array.from(videoList.querySelectorAll(".camera-item"))
            .map(function (button) {
                try {
                    return { button: button, video: JSON.parse(button.dataset.video || "{}") };
                } catch (_error) {
                    return null;
                }
            })
            .find(function (entry) { return entry && entry.video.processing; });
        if (activeRow) selectVideo(activeRow.video, activeRow.button);
    }

    // --- Violation alerts -------------------------------------------------------

    function alertIcon(type) {
        if (/counterflow/i.test(type)) return "bi-arrow-left-right";
        if (/truck/i.test(type)) return "bi-truck";
        if (/parking|stopping/i.test(type)) return "bi-p-square";
        if (/helmet/i.test(type)) return "bi-shield-x";
        if (/overload/i.test(type)) return "bi-people";
        if (/crossing/i.test(type)) return "bi-person-walking";
        return "bi-exclamation-triangle";
    }

    function refreshAlerts() {
        fetch("/api/review-queue?status=pending")
            .then(function (r) {
                const contentType = r.headers.get("content-type") || "";
                if (!r.ok || !contentType.toLowerCase().includes("application/json")) {
                    if (r.status === 401 && alertFeed) {
                        alertFeed.innerHTML = '<div class="text-center text-muted small py-4">Your session expired. <a href="/login">Sign in again</a>.</div>';
                    }
                    return null;
                }
                return r.json();
            })
            .then(function (payload) {
                if (!payload || !payload.success || !alertFeed) return;
                if (alertCount) alertCount.textContent = payload.total;
                const items = payload.items.slice(0, 8);
                if (!items.length) {
                    alertFeed.innerHTML = '<div class="text-center text-muted small py-4">No pending violation candidates.</div>';
                    return;
                }
                alertFeed.innerHTML = items.map(function (item) {
                    const score = item.violation_confidence !== undefined
                        ? item.violation_confidence : item.confidence;
                    const level = score >= 0.95 ? "critical" : "warning";
                    const ruleText = score === null || score === undefined || !Number.isFinite(Number(score))
                        ? "Unavailable" : Math.round(Number(score) * 100) + "%";
                    const detectorText = item.detection_confidence === null || item.detection_confidence === undefined || !Number.isFinite(Number(item.detection_confidence))
                        ? "Unavailable" : Math.round(Number(item.detection_confidence) * 100) + "%";
                    return (
                        '<div class="alert-feed-item alert-' + level + '">' +
                        '<div class="alert-icon"><i class="bi ' + alertIcon(item.violation_type) + '"></i></div>' +
                        '<div class="alert-content"><strong>' + item.violation_type + "</strong>" +
                        "<span>Track #" + item.track_id + " · " + item.video_name + "</span>" +
                        "<small>Frame " + item.frame_number + " · rule evidence score " + ruleText +
                        " · detector model score " + detectorText + "</small></div>" +
                        "</div>"
                    );
                }).join("");
            })
            .catch(function () {
                // Keep the last alert snapshot; gateway errors can return HTML
                // and must not become an unhandled JSON parsing exception.
            });
    }

    window.addEventListener("pageshow", function (event) {
        if (event.persisted) restoreCamera();
    });
    refreshAlerts();
    setInterval(refreshAlerts, 10000);
})();
