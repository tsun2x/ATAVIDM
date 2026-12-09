/**
 * TAVIDM - Video Upload + Zone Annotation Wizard
 */

(function () {
    "use strict";

    const dropzone = document.getElementById("uploadDropzone");
    const fileInput = document.getElementById("videoFileInput");
    const btnBrowse = document.getElementById("btnBrowseVideo");
    const folderInput = document.getElementById("videoFolderInput");
    const btnBrowseFolder = document.getElementById("btnBrowseVideoFolder");
    const selectedWrap = document.getElementById("uploadSelected");
    const selectedName = document.getElementById("selectedFileName");
    const btnUpload = document.getElementById("btnUploadVideo");
    const btnCancel = document.getElementById("btnCancelUpload");
    const progressWrap = document.getElementById("uploadProgressWrap");
    const progressBar = document.getElementById("uploadProgressBar");
    const uploadCondition = document.getElementById("uploadCondition");
    const uploadRecordedDate = document.getElementById("uploadRecordedDate");
    const uploadRecordedTime = document.getElementById("uploadRecordedTime");
    const videoList = document.getElementById("videoList");
    const batchPanel = document.getElementById("uploadBatch");
    const batchList = document.getElementById("uploadBatchList");
    const batchRowTemplate = document.getElementById("uploadBatchRow");
    const singleRecording = document.getElementById("uploadSingleRecording");
    const conditionLabel = document.getElementById("uploadConditionLabel");

    function refreshRecordingDateLimit() {
        if (!uploadRecordedDate || !uploadRecordedDate.dataset.timezone) return;
        try {
            const parts = new Intl.DateTimeFormat("en-US", {timeZone: uploadRecordedDate.dataset.timezone,
                year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit",
                minute: "2-digit", second: "2-digit", hourCycle: "h23"}).formatToParts(new Date());
            const value = Object.fromEntries(parts.map(function (part) { return [part.type, part.value]; }));
            uploadRecordedDate.max = value.year + "-" + value.month + "-" + value.day;
            if (uploadRecordedTime) {
                uploadRecordedTime.max = uploadRecordedDate.value === uploadRecordedDate.max
                    ? value.hour + ":" + value.minute + ":" + value.second
                    : "";
            }
        } catch (err) {
            // Keep the server-rendered limit; server validation remains authoritative.
        }
    }
    uploadRecordedDate?.addEventListener("focus", refreshRecordingDateLimit);
    uploadRecordedDate?.addEventListener("change", refreshRecordingDateLimit);
    uploadRecordedTime?.addEventListener("focus", refreshRecordingDateLimit);

    const wizardModalEl = document.getElementById("annotationWizardModal");
    const wizardStepChoose = document.getElementById("wizardStepChoose");
    const wizardStepEditor = document.getElementById("wizardStepEditor");
    const wizardStepTemplatePrompt = document.getElementById("wizardStepTemplatePrompt");
    const wizardTemplateSelect = document.getElementById("wizardTemplateSelect");
    const zoneTypeTabs = document.getElementById("zoneTypeTabs");
    const sceneKindTabs = document.getElementById("sceneKindTabs");
    const zoneEditorCanvas = document.getElementById("zoneEditorCanvas");
    const sceneLaneSelect = document.getElementById("sceneLaneSelect");
    const sceneProhibitedFrom = document.getElementById("sceneProhibitedFrom");
    const sceneSelectedLabel = document.getElementById("sceneSelectedLabel");
    const sceneObjectLegend = document.getElementById("sceneObjectLegend");
    const sceneObjectLegendList = document.getElementById("sceneObjectLegendList");
    const sceneEditorLayout = document.getElementById("sceneEditorLayout");
    const sceneTemplateCopy = document.getElementById("sceneTemplateCopy");
    const sceneTemplateSelect = document.getElementById("sceneTemplateSelect");
    const btnApplySceneTemplate = document.getElementById("btnApplySceneTemplate");
    const btnSaveCameraAsTemplate = document.getElementById("btnSaveCameraAsTemplate");

    if (!dropzone || !fileInput) return;

    const zoneTypes = window.TAVIDM_ZONE_TYPES || [];
    let maxMb = Number(dropzone.dataset.maxMb);

    let selectedFile = null;
    let activeXhr = null;
    let batchEntries = null;
    let batchRunning = false;
    let stopBatch = false;
    let selectionGeneration = 0;
    let wizardModal = null;
    let zoneEditor = null;
    let wizardState = {
        video: null,
        frameUrl: null,
        templates: [],
        mode: "new",
        sourceTemplateId: null,
        pendingZones: null,
        pendingScene: null,
        existingScene: null,
        baseScene: null,
        pendingCameraTemplate: null,
        draftStorageWarned: false,
        startAtEditor: false,
    };

    function draftIdentity() {
        if (wizardState.camera) return { type: "camera", id: wizardState.camera.id };
        if (wizardState.video && wizardState.video.db_id != null) return { type: "video", id: wizardState.video.db_id };
        return null;
    }

    function draftBaseScene() {
        return wizardState.baseScene || window.TAVIDMZoneEditor.emptySceneV2();
    }

    function readCurrentDraft() {
        const identity = draftIdentity();
        if (!identity || !window.TAVIDMAnnotationDrafts) return { ok: true, draft: null };
        const storage = getDraftStorage();
        if (!storage) return { ok: false, draft: null };
        return window.TAVIDMAnnotationDrafts.read(storage, window.TAVIDM_USER_ID, identity.type, identity.id);
    }

    function getDraftStorage() {
        try { return window.localStorage; } catch (err) { return null; }
    }

    function saveAnnotationDraft() {
        if (!zoneEditor || !window.TAVIDMAnnotationDrafts) return;
        const identity = draftIdentity();
        if (!identity) return;
        const storage = getDraftStorage();
        const result = storage && window.TAVIDMAnnotationDrafts.write(
            storage, window.TAVIDM_USER_ID, identity.type, identity.id,
            zoneEditor.getSceneDocument(), draftBaseScene()
        );
        if ((!result || !result.ok) && !wizardState.draftStorageWarned) {
            wizardState.draftStorageWarned = true;
            showToast("Draft Recovery Unavailable", "Browser storage is unavailable or full; unfinished annotation edits may not survive navigation.", "warning");
        }
    }

    function clearAnnotationDraft() {
        const identity = draftIdentity();
        if (!identity || !window.TAVIDMAnnotationDrafts) return;
        const storage = getDraftStorage();
        if (storage) {
            window.TAVIDMAnnotationDrafts.remove(storage, window.TAVIDM_USER_ID, identity.type, identity.id);
        }
    }

    function sceneKey(scene) {
        return JSON.stringify(window.TAVIDMZoneEditor.parseSceneDocument(scene, zoneTypes));
    }

    function recoverDraftOrDiscard(draft, sourceLabel, serverScene) {
        if (!draft) return { recovered: false, scene: serverScene || null };
        const changedOnServer = window.TAVIDMAnnotationDrafts.isStale(draft, serverScene, sceneKey);
        const staleWarning = changedOnServer
            ? " The saved scene has changed since this draft was made. Recovering it will replace the newer scene when you save."
            : "";
        const updated = draft.updated_at ? " (saved " + new Date(draft.updated_at).toLocaleString() + ")" : "";
        const recover = window.confirm(
            "An unfinished " + sourceLabel + " annotation draft exists" + updated + ". Recover this draft?" + staleWarning +
            "\n\nChoose Cancel to discard the draft and use the current saved scene."
        );
        if (recover) return { recovered: true, scene: draft.scene };
        clearAnnotationDraft();
        return { recovered: false, scene: serverScene || null };
    }

    if (wizardModalEl && window.bootstrap) {
        wizardModal = new bootstrap.Modal(wizardModalEl);
    }

    function resetSelection() {
        selectionGeneration++;
        selectedFile = null;
        batchEntries = null;
        batchList.replaceChildren();
        batchPanel.classList.add("d-none");
        singleRecording.classList.remove("d-none");
        conditionLabel.textContent = "Traffic Condition (manual)";
        uploadCondition.disabled = false;
        fileInput.value = "";
        folderInput.value = "";
        selectedWrap.classList.add("d-none");
        dropzone.classList.remove("d-none");
        progressWrap.classList.add("d-none");
        progressBar.style.width = "0%";
        btnUpload.disabled = false;
        btnCancel.disabled = true;
        btnCancel.textContent = "Cancel";
        btnUpload.innerHTML = '<i class="bi bi-upload me-1"></i> Upload';
        setUploadStage("");
    }

    function updateUploadLimit(value) {
        if (!Number.isInteger(value) || value < 1) return;
        maxMb = value;
        document.querySelectorAll("[data-upload-limit]").forEach(function (label) {
            label.textContent = "MP4 only · Max " + maxMb + " MiB per video";
        });
    }

    async function refreshUploadLimit() {
        try {
            const response = await fetch("/api/upload-video/limit", { cache: "no-store" });
            if (response.ok) updateUploadLimit((await response.json()).max_upload_mb);
        } catch (error) {
            // Keep the last displayed value. The upload endpoint enforces the current limit.
        }
    }

    function validateClient(file) {
        if (!file) return "No file selected.";
        const name = file.name.toLowerCase();
        if (!name.endsWith(".mp4")) return "Only MP4 video files are allowed.";
        if (file.size > maxMb * 1024 * 1024) return "File exceeds " + maxMb + " MiB.";
        return null;
    }

    function selectFile(file) {
        selectedFile = file;
        selectedName.textContent = file.name + " (" + formatBytes(file.size) + ")";
        dropzone.classList.add("d-none");
        selectedWrap.classList.remove("d-none");
        btnCancel.disabled = false;
        setUploadStage(validateClient(file) || "");
    }

    function formatBytes(bytes) {
        if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KiB";
        return (bytes / (1024 * 1024)).toFixed(1) + " MiB";
    }

    function showWizardStep(step) {
        wizardStepChoose.classList.toggle("d-none", step !== "choose");
        wizardStepEditor.classList.toggle("d-none", step !== "editor");
        wizardStepTemplatePrompt.classList.toggle("d-none", step !== "template");
    }

    function populateTemplateSelect(templates) {
        if (!wizardTemplateSelect) return;
        wizardTemplateSelect.innerHTML = '<option value="">— Select template —</option>';
        templates.forEach(function (t) {
            const opt = document.createElement("option");
            opt.value = t.id;
            opt.textContent = t.template_name + " (used " + (t.usage_count || 0) + "×)";
            wizardTemplateSelect.appendChild(opt);
        });
    }

    function currentTypeOptions(kind) {
        if (kind === "zones") {
            return (zoneTypes || []).filter(function (zt) { return zt.key !== "active_lane"; });
        }
        const kinds = (window.TAVIDMZoneEditor && window.TAVIDMZoneEditor.SCENE_KINDS) || [];
        const def = kinds.find(function (k) { return k.key === kind; });
        return (def && def.types) || [];
    }

    function refreshSceneFields() {
        if (!zoneEditor) return;
        const kind = zoneEditor.objectKind;
        const selected = zoneEditor.selectedObject && zoneEditor.selectedObject();
        if (sceneSelectedLabel) {
            sceneSelectedLabel.textContent = selected
                ? ((zoneEditor.isEditingSelected ? "Editing: " : "Drawing: ") + selected.id + " (" + selected.type + ")")
                : "Choose a type, then draw on the frame";
        }
        if (sceneLaneSelect) {
            const needsLane = kind === "flow_arrows" || kind === "threshold_lines" || kind === "signs" || kind === "markings";
            sceneLaneSelect.classList.toggle("d-none", !needsLane);
            sceneLaneSelect.innerHTML = '<option value="">— Apply to lane —</option>';
            (zoneEditor.scene.objects.lanes || []).forEach(function (lane) {
                const opt = document.createElement("option");
                opt.value = lane.id;
                opt.textContent = lane.id;
                sceneLaneSelect.appendChild(opt);
            });
            if (selected && selected.lane_ids && selected.lane_ids[0]) {
                sceneLaneSelect.value = selected.lane_ids[0];
            }
        }
        if (sceneProhibitedFrom) {
            const showPf = kind === "markings";
            sceneProhibitedFrom.classList.toggle("d-none", !showPf);
            if (selected && selected.prohibited_from) sceneProhibitedFrom.value = selected.prohibited_from;
        }
        refreshSceneLegend();
    }

    function refreshSceneLegend() {
        if (!zoneEditor || !sceneObjectLegend || !sceneObjectLegendList) return;
        const scene = zoneEditor.scene.objects;
        const kinds = window.TAVIDMZoneEditor.SCENE_KINDS || [];
        const lanes = scene.lanes || [];
        const entries = [];
        Object.keys(scene).forEach(function (kindKey) {
            const kind = kinds.find(function (item) { return item.key === kindKey; });
            (scene[kindKey] || []).forEach(function (object, index) {
                let label = object.type;
                if (kindKey === "lanes") {
                    const match = String(object.id).match(/(?:lane|lanes)[-_]?(\d+)$/i);
                    label = "Lane " + (match ? match[1] : index + 1);
                } else if (kindKey === "zones") {
                    const zoneType = zoneTypes.find(function (item) { return item.key === object.type; });
                    label = zoneType ? zoneType.label : object.type;
                } else {
                    const type = kind && (kind.types || []).find(function (item) { return item.key === object.type; });
                    label = type ? type.label : object.type;
                }
                const laneIds = Array.isArray(object.lane_ids) ? object.lane_ids : [];
                const laneLabels = laneIds.map(function (laneId) {
                    const laneIndex = lanes.findIndex(function (lane) { return lane.id === laneId; });
                    const lane = laneIndex >= 0 ? lanes[laneIndex] : null;
                    const match = String(laneId).match(/(?:lane|lanes)[-_]?(\d+)$/i);
                    return lane ? ("Lane " + (match ? match[1] : laneIndex + 1)) : laneId;
                });
                const detail = kindKey === "lanes"
                    ? "Approach lane"
                    : (laneLabels.length ? laneLabels.join(", ") : "No lane linked");
                const type = kindKey === "zones"
                    ? zoneTypes.find(function (item) { return item.key === object.type; })
                    : kind && (kind.types || []).find(function (item) { return item.key === object.type; });
                const color = type ? type.color : (kind && kind.color) || "#64748b";
                entries.push({ id: object.id, label: label, detail: detail, color: color });
            });
        });

        sceneObjectLegend.classList.toggle("d-none", entries.length === 0);
        sceneEditorLayout?.classList.toggle("has-annotations", entries.length > 0);
        sceneObjectLegendList.replaceChildren();
        entries.forEach(function (entry) {
            const button = document.createElement("button");
            button.type = "button";
            button.className = "scene-object-legend-item" + (zoneEditor.scene.selectedId === entry.id ? " active" : "");
            button.setAttribute("aria-pressed", zoneEditor.scene.selectedId === entry.id ? "true" : "false");
            button.setAttribute("aria-label", entry.label + ", " + entry.detail + ". Select to edit points.");
            const swatch = document.createElement("span");
            swatch.className = "scene-object-legend-swatch";
            swatch.style.backgroundColor = entry.color;
            swatch.setAttribute("aria-hidden", "true");
            const title = document.createElement("span");
            title.textContent = entry.label;
            const detail = document.createElement("span");
            detail.className = "scene-object-legend-detail";
            detail.textContent = entry.detail;
            button.append(swatch, title, detail);
            button.addEventListener("mouseenter", function () { zoneEditor.setHoveredObject(entry.id); });
            button.addEventListener("mouseleave", function () { zoneEditor.setHoveredObject(null); });
            button.addEventListener("focus", function () { zoneEditor.setHoveredObject(entry.id); });
            button.addEventListener("blur", function () { zoneEditor.setHoveredObject(null); });
            button.addEventListener("click", function () {
                if (!zoneEditor.selectObjectForEditing(entry.id)) return;
                buildZoneTabs();
            });
            sceneObjectLegendList.appendChild(button);
        });
    }

    function buildKindTabs() {
        if (!sceneKindTabs || !window.TAVIDMZoneEditor) return;
        sceneKindTabs.innerHTML = "";
        const kinds = window.TAVIDMZoneEditor.SCENE_KINDS || [];
        const activeKind = zoneEditor ? zoneEditor.objectKind : "zones";
        kinds.forEach(function (kind) {
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "btn btn-outline-secondary" + (kind.key === activeKind ? " active" : "");
            btn.dataset.kind = kind.key;
            btn.textContent = kind.label;
            btn.addEventListener("click", function () {
                sceneKindTabs.querySelectorAll(".btn").forEach(function (b) { b.classList.remove("active"); });
                btn.classList.add("active");
                if (zoneEditor) zoneEditor.setObjectKind(kind.key);
                buildTypeTabs();
                refreshSceneFields();
            });
            sceneKindTabs.appendChild(btn);
        });
    }

    function buildTypeTabs() {
        if (!zoneTypeTabs) return;
        zoneTypeTabs.innerHTML = "";
        const kind = zoneEditor ? zoneEditor.objectKind : "zones";
        const types = currentTypeOptions(kind);
        const activeType = zoneEditor ? zoneEditor.objectType : (types[0] && types[0].key);
        types.forEach(function (zt, idx) {
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "btn btn-outline-secondary" + (zt.key === activeType || (!activeType && idx === 0) ? " active" : "");
            btn.dataset.zoneKey = zt.key;
            btn.innerHTML = '<span class="zone-dot" style="background:' + zt.color + '"></span> ' + zt.label;
            btn.addEventListener("click", function () {
                zoneTypeTabs.querySelectorAll(".btn").forEach(function (b) { b.classList.remove("active"); });
                btn.classList.add("active");
                if (zoneEditor) {
                    if (kind === "zones") zoneEditor.setActiveZone(zt.key);
                    else zoneEditor.setObjectKind(kind, zt.key);
                }
                refreshSceneFields();
            });
            zoneTypeTabs.appendChild(btn);
        });
    }

    function buildZoneTabs() {
        buildKindTabs();
        buildTypeTabs();
        refreshSceneFields();
    }

    function destroyEditor() {
        if (zoneEditor) {
            zoneEditor.destroy();
            zoneEditor = null;
        }
    }

    function initEditor(sceneDoc) {
        destroyEditor();
        if (!zoneEditorCanvas || !wizardState.frameUrl) return;
        zoneEditor = window.TAVIDMZoneEditor.create(zoneEditorCanvas, {
            imageUrl: wizardState.camera ? wizardState.frameUrl : wizardState.frameUrl + "?t=" + Date.now(),
            zoneTypes: zoneTypes,
            sceneDocument: sceneDoc || window.TAVIDMZoneEditor.emptySceneV2(),
            activeZone: zoneTypes[0] && zoneTypes[0].key,
            onChange: function () {
                refreshSceneFields();
                saveAnnotationDraft();
            },
        });
        buildZoneTabs();
        populateSceneTemplateCopy();
    }

    function populateSceneTemplateCopy() {
        if (!sceneTemplateCopy || !sceneTemplateSelect) return;
        sceneTemplateSelect.innerHTML = '<option value="">— Select template —</option>';
        (wizardState.templates || []).forEach(function (template) {
            const option = document.createElement("option");
            option.value = String(template.id);
            option.textContent = template.template_name;
            sceneTemplateSelect.appendChild(option);
        });
        sceneTemplateCopy.hidden = !(wizardState.templates || []).length;
    }

    function rememberCameraTemplate(template) {
        const templates = window.TAVIDMZoneTemplateCache.upsert(window.TAVIDM_ZONE_TEMPLATES || [], template);
        window.TAVIDM_ZONE_TEMPLATES = templates;
        wizardState.templates = templates;
        populateTemplateSelect(templates);
        populateSceneTemplateCopy();
    }

    function refreshCameraTemplates(createdTemplate) {
        // Make the server-returned template selectable immediately, even if a
        // follow-up list refresh is unavailable.
        rememberCameraTemplate(createdTemplate);
        return window.TAVIDMZoneTemplateCache.refresh(
            window.TAVIDM_ZONE_TEMPLATES || [],
            createdTemplate,
            function () {
                return fetch("/api/zone-templates").then(function (response) {
                    if (!response.ok) throw new Error("Could not refresh zone templates.");
                    return response.json().then(function (payload) {
                        if (!payload.success || !Array.isArray(payload.templates)) {
                            throw new Error("Template list response is invalid.");
                        }
                        return payload.templates;
                    });
                });
            }
        ).then(function (result) {
            window.TAVIDM_ZONE_TEMPLATES = result.templates;
            wizardState.templates = result.templates;
            populateTemplateSelect(result.templates);
            populateSceneTemplateCopy();
            if (!result.ok) {
                showToast("Template Saved; List Refresh Failed", "The new template remains selectable in this editor, but other template updates could not be loaded.", "warning");
            }
            return result.ok;
        });
    }

    function getInitialScene() {
        if (wizardState.existingScene) {
            return window.TAVIDMZoneEditor.parseSceneDocument(wizardState.existingScene, zoneTypes);
        }
        if (wizardState.mode === "template" && wizardState.sourceTemplateId) {
            const tpl = wizardState.templates.find(function (t) {
                return String(t.id) === String(wizardState.sourceTemplateId);
            });
            if (tpl) return window.TAVIDMZoneEditor.parseSceneDocument(tpl.zones_json, zoneTypes);
        }
        return window.TAVIDMZoneEditor.emptySceneV2();
    }

    function openAnnotationWizard(payload) {
        wizardState.camera = payload.camera || null;
        wizardState.onCameraSaved = payload.on_camera_saved || null;
        wizardState.pendingScene = null;
        wizardState.video = payload.video;
        wizardState.frameUrl = payload.frame_url;
        wizardState.templates = payload.templates || (wizardState.camera ? window.TAVIDM_ZONE_TEMPLATES : []) || [];
        wizardState.mode = wizardState.templates.length ? "choose" : "new";
        wizardState.sourceTemplateId = null;
        wizardState.baseScene = payload.existing_scene || null;
        wizardState.pendingCameraTemplate = null;
        wizardState.draftStorageWarned = false;
        const draftResult = readCurrentDraft();
        if (!draftResult.ok) {
            wizardState.draftStorageWarned = true;
            showToast("Draft Recovery Unavailable", "Browser storage could not be read; only the saved scene will be opened.", "warning");
        }
        const recovered = recoverDraftOrDiscard(
            draftResult.draft,
            wizardState.camera ? "camera" : "video",
            wizardState.baseScene
        );
        wizardState.existingScene = recovered.scene;
        wizardState.startAtEditor = !!payload.start_at_editor || recovered.recovered;

        populateTemplateSelect(wizardState.templates);
        document.getElementById("optionUseTemplate")?.classList.toggle("d-none", !wizardState.templates.length);
        document.getElementById("optionNewAnnotation")?.classList.add("active");
        document.getElementById("optionUseTemplate")?.classList.remove("active");
        wizardTemplateSelect.value = "";
        document.getElementById("btnWizardBack")?.classList.toggle("d-none", !!wizardState.camera);
        btnSaveCameraAsTemplate?.classList.toggle("d-none", !wizardState.camera || window.TAVIDM_USER_ROLE !== "admin");
        if (btnSaveCameraAsTemplate) btnSaveCameraAsTemplate.textContent = "Save Camera + Copy as Template";

        document.getElementById("templateNameFields")?.classList.add("d-none");
        document.getElementById("btnUpdateTemplate")?.classList.add("d-none");

        if (!payload.frame_ready) {
            showToast("Frame Warning", payload.frame_error || "Reference frame unavailable.", "warning");
        }

        showWizardStep("choose");
        wizardModal?.show();
        if (wizardState.startAtEditor) {
            initEditor(getInitialScene());
            showWizardStep("editor");
        }
    }

    function appendVideoToList(video, { select = true } = {}) {
        if (!videoList) return;
        let check = videoList.querySelector('.bulk-video-check[value="' + Number(video.db_id) + '"]');
        let row = check?.closest(".camera-item-row");
        if (!row) {
            row = document.createElement("div");
            row.className = "camera-item-row d-flex align-items-stretch";
            row.innerHTML =
                '<label class="bulk-check-wrap px-2 d-flex align-items-center mb-0">' +
                '<input type="checkbox" class="form-check-input bulk-video-check"></label>' +
                '<button type="button" class="camera-item flex-grow-1">' +
                '<div class="camera-thumb"><img src="/static/images/camera_thumb.svg" alt="">' +
                '<span class="cam-status-dot"></span></div>' +
                '<div class="camera-info"><span class="camera-name"><span data-upload-filename></span>' +
                ' <span class="upload-badge">NEW</span></span>' +
                '<span class="camera-location video-status-label"></span></div>' +
                '<i class="bi bi-chevron-right"></i></button>';
            check = row.querySelector(".bulk-video-check");
            check.value = video.db_id;
            row.querySelector("[data-upload-filename]").textContent = video.filename;
            row.querySelector(".camera-name").title = video.filename;
            const deleteTemplate = document.getElementById("uploadDeleteButtonTemplate");
            if (deleteTemplate) {
                const actions = deleteTemplate.content.cloneNode(true);
                actions.querySelector(".video-delete-button").setAttribute("aria-label", "Delete " + video.filename);
                row.append(actions);
            }
            videoList.prepend(row);
            document.getElementById("uploadedVideosEmpty")?.classList.add("d-none");
        }
        const ready = !!(video.has_annotation && (video.status === "ready" || video.status === "processed"));
        check.disabled = !ready;
        if (!ready) check.checked = false;
        check.dataset.ready = ready ? "1" : "0";
        check.setAttribute("aria-label", "Select " + video.filename);

        const button = row.querySelector(".camera-item");
        button.dataset.video = JSON.stringify(video);
        const statusLabel = row.querySelector(".video-status-label");
        const condition = video.condition || "peak";
        statusLabel.dataset.dbId = video.db_id;
        statusLabel.textContent = condition.charAt(0).toUpperCase() + condition.slice(1) +
            " · " + (video.status || (video.has_annotation ? "ready" : "annotating"));
        row.querySelector(".cam-status-dot")?.classList.toggle("online", !!video.processed);
        row.querySelector(".cam-status-dot")?.classList.toggle("offline", !video.processed);
        check.dispatchEvent(new Event("change", { bubbles: true }));
        if (select) button.click();
    }

    function setUploadStage(label) {
        document.getElementById("uploadStageStatus").textContent = label;
    }

    function waitForUploadedFrame(payload, attempts) {
        const videoId = payload.video && payload.video.db_id;
        if (!videoId) return;
        fetch("/api/videos/" + videoId + "/frame-status", { credentials: "same-origin" })
            .then(function (response) {
                return response.json().then(function (body) {
                    return { ok: response.ok, status: response.status, body: body };
                });
            })
            .then(function (result) {
                const status = result.body;
                if (result.status === 404) return;
                if (!result.ok || !status.success) {
                    showToast("Preview Status", "The video was uploaded, but its preview status could not be checked. Check Uploaded Videos before retrying.", "warning");
                    return;
                }
                if (status.state === "ready") {
                    payload.frame_ready = true;
                    payload.frame_pending = false;
                    payload.video = status.video || payload.video;
                    const active = videoList?.querySelector(".camera-item.active[data-video]");
                    let activeId = null;
                    try { activeId = JSON.parse(active?.dataset.video || "{}").db_id; } catch (err) { /* keep selection */ }
                    if (Number(activeId) === Number(videoId)) {
                        appendVideoToList(payload.video);
                        openAnnotationWizard(payload);
                    } else {
                        showToast("Preview Ready", "The upload is saved. Select it in Uploaded Videos to annotate.", "success");
                    }
                    return;
                }
                if (status.state === "failed") {
                    showToast("Upload Saved; Preview Failed", status.error || "The video was saved, but its reference frame could not be prepared.", "danger");
                    return;
                }
                if (attempts >= 120) {
                    showToast("Upload Saved; Preview Still Preparing", "The video is saved. Its reference frame is taking longer than expected; check Uploaded Videos before retrying.", "warning");
                    return;
                }
                window.setTimeout(function () { waitForUploadedFrame(payload, attempts + 1); }, 1500);
            })
            .catch(function () {
                showToast("Upload Saved; Preview Status Unknown", "The video is saved. Check Uploaded Videos before retrying.", "warning");
            });
    }

    function saveAnnotation(saveMode, extra) {
        const scene = wizardState.pendingScene
            || (zoneEditor ? zoneEditor.getSceneDocument({ completeOnly: true }) : window.TAVIDMZoneEditor.emptySceneV2());
        if (!window.TAVIDMZoneEditor.sceneSaveReady(scene, zoneTypes)) {
            showToast("Incomplete Zones", "Draw at least one zone or lane; each drawn polygon needs at least 3 points.", "warning");
            return;
        }
        const check = window.TAVIDMZoneEditor.validateSceneDocument(scene);
        if (!check.ok) {
            showToast("Invalid Scene", check.error || "Scene document is invalid.", "warning");
            return;
        }

        const body = Object.assign({
            zones: scene,
            save_mode: saveMode,
            source_template_id: wizardState.sourceTemplateId,
        }, extra || {});

        const dbId = wizardState.video.db_id;
        fetch("/api/videos/" + dbId + "/annotation", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
        })
            .then(function (r) { return r.json(); })
            .then(function (payload) {
                if (!payload.success) {
                    showToast("Save Error", payload.error || "Could not save annotation.", "danger");
                    return;
                }
                showToast("Annotation Saved", payload.message, "success");
                clearAnnotationDraft();
                appendVideoToList(payload.video);
                wizardModal?.hide();
                destroyEditor();
            })
            .catch(function () {
                showToast("Save Error", "Network error while saving annotation.", "danger");
            });
    }

    document.getElementById("optionNewAnnotation")?.addEventListener("click", function () {
        wizardState.mode = "new";
        wizardState.sourceTemplateId = null;
        document.getElementById("optionNewAnnotation").classList.add("active");
        document.getElementById("optionUseTemplate")?.classList.remove("active");
    });

    document.getElementById("optionUseTemplate")?.addEventListener("click", function () {
        wizardState.mode = "template";
        document.getElementById("optionUseTemplate").classList.add("active");
        document.getElementById("optionNewAnnotation").classList.remove("active");
    });

    document.getElementById("btnWizardContinue")?.addEventListener("click", function () {
        if (wizardState.mode === "template") {
            wizardState.sourceTemplateId = wizardTemplateSelect.value;
            if (!wizardState.sourceTemplateId) {
                showToast("Select Template", "Choose a zone template to continue.", "warning");
                return;
            }
        } else {
            wizardState.sourceTemplateId = null;
        }
        initEditor(getInitialScene());
        showWizardStep("editor");
    });

    document.getElementById("btnWizardBack")?.addEventListener("click", function () {
        showWizardStep("choose");
    });

    document.getElementById("btnResetZone")?.addEventListener("click", function () {
        if (zoneEditor) zoneEditor.resetActiveZone();
        refreshSceneFields();
    });

    document.getElementById("btnNewSceneObject")?.addEventListener("click", function () {
        if (zoneEditor) zoneEditor.newObject();
        refreshSceneFields();
    });

    document.getElementById("btnDeleteSceneObject")?.addEventListener("click", function () {
        if (zoneEditor) zoneEditor.deleteSelected();
        refreshSceneFields();
    });

    sceneLaneSelect?.addEventListener("change", function () {
        const selected = zoneEditor && zoneEditor.selectedObject && zoneEditor.selectedObject();
        if (!selected || !sceneLaneSelect.value) return;
        selected.lane_ids = [sceneLaneSelect.value];
        if (zoneEditor) {
            zoneEditor.draw();
            refreshSceneLegend();
            saveAnnotationDraft();
        }
    });

    sceneProhibitedFrom?.addEventListener("change", function () {
        if (!zoneEditor) return;
        zoneEditor.prohibitedFrom = sceneProhibitedFrom.value;
        const selected = zoneEditor.selectedObject && zoneEditor.selectedObject();
        if (selected) selected.prohibited_from = sceneProhibitedFrom.value;
        zoneEditor.draw();
        saveAnnotationDraft();
    });

    document.getElementById("btnWizardSaveAnnotation")?.addEventListener("click", function () {
        if (!zoneEditor) return;
        wizardState.pendingScene = zoneEditor.getSceneDocument({ completeOnly: true });
        if (!window.TAVIDMZoneEditor.sceneSaveReady(wizardState.pendingScene, zoneTypes)) {
            showToast("Incomplete Zones", "Draw at least one zone or lane; each drawn polygon needs at least 3 points.", "warning");
            return;
        }
        const check = window.TAVIDMZoneEditor.validateSceneDocument(wizardState.pendingScene);
        if (!check.ok) {
            showToast("Invalid Scene", check.error || "Scene document is invalid.", "warning");
            return;
        }
        if (wizardState.camera) {
            saveCameraScene(wizardState.pendingScene, false);
            return;
        }
        const updateBtn = document.getElementById("btnUpdateTemplate");
        if (wizardState.sourceTemplateId) {
            updateBtn?.classList.remove("d-none");
        } else {
            updateBtn?.classList.add("d-none");
        }
        document.getElementById("templateNameFields")?.classList.add("d-none");
        showWizardStep("template");
    });

    function saveCameraScene(scene, alsoCreateTemplate) {
        const saveButton = document.getElementById("btnWizardSaveAnnotation");
        const templateButton = btnSaveCameraAsTemplate;
        if (saveButton) saveButton.disabled = true;
        if (templateButton) templateButton.disabled = true;
        const cameraId = wizardState.camera.id;
        const reusingTemplate = alsoCreateTemplate && !!wizardState.pendingCameraTemplate;
        const templateName = alsoCreateTemplate && !reusingTemplate
            ? window.prompt("Name this reusable copy of the camera scene:")
            : null;
        if (alsoCreateTemplate && !reusingTemplate && !templateName?.trim()) {
            if (saveButton) saveButton.disabled = false;
            if (templateButton) templateButton.disabled = false;
            return;
        }
        const createTemplate = reusingTemplate
            ? Promise.resolve(wizardState.pendingCameraTemplate)
            : alsoCreateTemplate
            ? fetch("/api/zone-templates", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ template_name: templateName.trim(), zones_json: scene }),
            }).then(function (response) {
                return response.json().then(function (body) {
                    if (!response.ok || !body.success) throw new Error(body.error || "Could not create the template copy.");
                    return body.template;
                });
            })
            : Promise.resolve(null);
        let templateCreated = false;
        let templateRefreshFailed = false;
        createTemplate.then(function (template) {
            if (template && alsoCreateTemplate) {
                if (!reusingTemplate) {
                    wizardState.pendingCameraTemplate = template;
                    templateCreated = true;
                    if (templateButton) templateButton.textContent = "Retry Camera Save (template copy exists)";
                    return refreshCameraTemplates(template).then(function (refreshed) {
                        templateRefreshFailed = !refreshed;
                    });
                }
            }
        }).then(function () {
            return fetch("/api/cameras/" + cameraId, {
                method: "PUT",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ zones_json: scene, expected_zones_json: wizardState.baseScene || {} }),
            });
        }).then(function (response) {
            if (!response) return null;
            return response.json().then(function (body) {
                if (!response.ok || !body.success) {
                    const error = new Error(body.error || "Could not save camera annotation.");
                    error.status = response.status;
                    throw error;
                }
                return body;
            });
        }).then(function (result) {
            if (!result) return;
            if (wizardState.onCameraSaved) wizardState.onCameraSaved(result.camera);
            clearAnnotationDraft();
            wizardState.pendingCameraTemplate = null;
            wizardModal?.hide();
            if (templateButton) templateButton.textContent = "Save Camera + Copy as Template";
            if (templateRefreshFailed) {
                showToast("Camera Saved; Template Refresh Failed", "The template was created and added locally, but the server list could not be refreshed.", "warning");
            } else if (reusingTemplate) {
                showToast("Camera Annotation Saved", "The camera scene was saved. The existing template remains an independent snapshot.", "success");
            } else {
                showToast("Camera Annotation Saved", alsoCreateTemplate
                    ? "The camera scene and reusable template copy were saved."
                    : "The saved camera scene is loading in the live stream.", "success");
            }
        }).catch(function (error) {
            const detail = templateCreated || reusingTemplate
                ? " The template copy remains saved. Retry the camera save to reuse it without creating another copy."
                : "";
            const conflict = error.status === 409
                ? " Reopen the camera editor to load and review the current saved scene before applying your changes."
                : "";
            showToast("Save Error", (error.message || "Could not save camera annotation.") + conflict + detail, "danger");
        }).finally(function () {
            if (saveButton) saveButton.disabled = false;
            if (templateButton) templateButton.disabled = false;
        });
    }

    btnApplySceneTemplate?.addEventListener("click", function () {
        if (!zoneEditor || !sceneTemplateSelect?.value) {
            showToast("Select Template", "Choose a scene template to copy.", "warning");
            return;
        }
        const template = wizardState.templates.find(function (item) {
            return String(item.id) === String(sceneTemplateSelect.value);
        });
        if (!template) {
            showToast("Template Unavailable", "That template is no longer in the current list. Refresh the page and try again.", "warning");
            return;
        }
        if (!window.confirm("Copy “" + template.template_name + "” to this scene? This copies the full scene and does not link it. Check the copied geometry against the reference frame; it assumes the same view and framing.")) return;
        zoneEditor.loadSceneDocument(window.TAVIDMZoneEditor.parseSceneDocument(template.zones_json, zoneTypes));
        showToast("Template Copied", "The full scene was copied. Inspect alignment against the target reference frame before saving.", "info");
    });

    btnSaveCameraAsTemplate?.addEventListener("click", function () {
        if (!zoneEditor || !wizardState.camera) return;
        const scene = zoneEditor.getSceneDocument({ completeOnly: true });
        if (!window.TAVIDMZoneEditor.sceneSaveReady(scene, zoneTypes)) {
            showToast("Incomplete Zones", "Draw at least one zone or lane before saving.", "warning");
            return;
        }
        const check = window.TAVIDMZoneEditor.validateSceneDocument(scene);
        if (!check.ok) {
            showToast("Invalid Scene", check.error || "Scene document is invalid.", "warning");
            return;
        }
        saveCameraScene(scene, true);
    });

    document.getElementById("btnSaveVideoOnly")?.addEventListener("click", function () {
        saveAnnotation("video_only");
    });

    document.getElementById("btnSaveAsTemplate")?.addEventListener("click", function () {
        document.getElementById("templateNameFields")?.classList.remove("d-none");
    });

    document.getElementById("btnUpdateTemplate")?.addEventListener("click", function () {
        saveAnnotation("update_template", { template_id: wizardState.sourceTemplateId });
    });

    document.getElementById("btnConfirmTemplateSave")?.addEventListener("click", function () {
        const name = document.getElementById("wizardTemplateName")?.value.trim();
        if (!name) {
            showToast("Template Name", "Enter a template name.", "warning");
            return;
        }
        saveAnnotation("new_template", {
            template_name: name,
            template_description: document.getElementById("wizardTemplateDescription")?.value.trim(),
        });
    });

    wizardModalEl?.addEventListener("hidden.bs.modal", function () {
        destroyEditor();
        if (wizardState.camera && wizardState.frameUrl) URL.revokeObjectURL(wizardState.frameUrl);
        wizardState.camera = null;
    });

    function sendUpload(file, condition, recordedAt) {
        const formData = new FormData();
        formData.append("video", file, file.name);
        formData.append("condition", condition);
        if (recordedAt) formData.append("recorded_at", recordedAt);

        progressWrap.classList.remove("d-none");
        progressBar.style.width = "0%";
        setUploadStage("Preparing " + file.name);
        return new Promise(function (resolve) {
            const xhr = new XMLHttpRequest();
            activeXhr = xhr;
            function finish(result) {
                activeXhr = null;
                resolve(result);
            }
            xhr.upload.addEventListener("progress", function (event) {
                if (event.lengthComputable) {
                    progressBar.style.width = Math.round((event.loaded / event.total) * 100) + "%";
                }
                setUploadStage("Uploading / saving " + file.name);
            });
            xhr.upload.addEventListener("load", function () {
                setUploadStage("Saving upload " + file.name);
            });
            xhr.addEventListener("load", function () {
                let payload;
                try { payload = JSON.parse(xhr.responseText); } catch (error) { /* gateway may send HTML */ }
                updateUploadLimit(payload?.max_upload_mb);
                if (xhr.status >= 200 && xhr.status < 300 && payload?.success) {
                    finish({ payload });
                } else {
                    const message = xhr.status === 413
                        ? "The server rejected this file size. Check the upload limit."
                        : "Upload could not be verified (HTTP " + xhr.status + "). Check Uploaded Videos before retrying.";
                    finish({ error: payload?.error || message, status: xhr.status });
                }
            });
            xhr.addEventListener("error", function () {
                finish({ error: "Network error. Check Uploaded Videos before retrying." });
            });
            xhr.addEventListener("abort", function () {
                finish({ error: "Upload cancelled. Check Uploaded Videos if the file had already reached the server." });
            });
            xhr.open("POST", "/api/upload-video");
            xhr.send(formData);
        });
    }

    async function uploadFile() {
        if (!selectedFile || activeXhr || btnUpload.disabled) return;
        refreshRecordingDateLimit();
        const recordedDate = uploadRecordedDate.value;
        const recordedTime = uploadRecordedTime.value;
        if (recordedDate && uploadRecordedDate.max && recordedDate > uploadRecordedDate.max) {
            showToast("Invalid Recording Date", "Recording date cannot be in the future.", "warning");
            uploadRecordedDate.focus();
            return;
        }
        if (recordedDate && recordedTime && uploadRecordedTime.max && recordedTime > uploadRecordedTime.max) {
            showToast("Invalid Recording Time", "Recording time cannot be in the future.", "warning");
            uploadRecordedTime.focus();
            return;
        }
        if (Boolean(recordedDate) !== Boolean(recordedTime)) {
            showToast("Recording Time Needed", "Enter both the recording date and time, or leave both blank.", "warning");
            (recordedDate ? uploadRecordedTime : uploadRecordedDate).focus();
            return;
        }

        btnUpload.disabled = true;
        btnCancel.disabled = true;
        await refreshUploadLimit();
        btnCancel.disabled = false;
        const error = validateClient(selectedFile);
        if (error) {
            setUploadStage(error);
            btnUpload.disabled = false;
            return;
        }
        const result = await sendUpload(selectedFile, uploadCondition.value,
            recordedDate ? recordedDate + " " + recordedTime : "");
        if (!result.payload) {
            progressWrap.classList.add("d-none");
            btnUpload.disabled = false;
            setUploadStage(result.error);
            return;
        }

        const payload = result.payload;
        resetSelection();
        appendVideoToList(payload.video);
        showToast("Upload Complete", payload.message, "success");
        if (!payload.requires_annotation) return;
        if (payload.frame_ready) {
            openAnnotationWizard(payload);
        } else if (payload.frame_error) {
            showToast("Upload Saved; Preview Failed", payload.frame_error, "danger");
        } else {
            waitForUploadedFrame(payload, 0);
        }
    }

    function describeBatchFile(entry, message, tone) {
        entry.status.textContent = formatBytes(entry.file.size) + " · " + message;
        entry.status.className = "small mb-1 text-" + tone;
    }

    function setBatchButton() {
        selectedName.textContent = batchEntries.length + (batchEntries.length === 1 ? " file selected" : " files selected");
        btnUpload.textContent = "Upload batch";
        btnUpload.disabled = !batchEntries.some(function (entry) { return !validateClient(entry.file); });
    }

    function selectBatch(files) {
        batchEntries = [];
        singleRecording.classList.add("d-none");
        batchPanel.classList.remove("d-none");
        dropzone.classList.add("d-none");
        selectedWrap.classList.remove("d-none");
        conditionLabel.textContent = "Default Traffic Condition";
        btnCancel.disabled = false;
        for (const file of files) {
            const row = batchRowTemplate.content.firstElementChild.cloneNode(true);
            const name = file.webkitRelativePath || file.name;
            row.querySelector("[data-file-name]").textContent = name;
            const entry = {
                file,
                status: row.querySelector("[data-file-status]"),
                condition: row.querySelector("[data-file-condition]"),
                recordedAt: row.querySelector("[data-file-recorded-at]"),
                remove: row.querySelector("[data-remove-file]"),
            };
            const problem = validateClient(file);
            describeBatchFile(entry, problem || "Ready to upload", problem ? "danger" : "muted");
            entry.remove.setAttribute("aria-label", "Remove " + name + " from batch");
            entry.remove.addEventListener("click", function () {
                batchEntries = batchEntries.filter(function (item) { return item !== entry; });
                row.remove();
                if (batchEntries.length) setBatchButton();
                else resetSelection();
            });
            batchEntries.push(entry);
            batchList.append(row);
        }
        setBatchButton();
    }

    async function selectFiles(files, folder = false) {
        const selection = Array.from(files || []);
        if (!selection.length || batchRunning || activeXhr) return;
        const generation = ++selectionGeneration;
        await refreshUploadLimit();
        if (generation !== selectionGeneration || batchRunning || activeXhr) return;
        resetSelection();
        if (selection.length === 1 && !folder) selectFile(selection[0]);
        else selectBatch(selection);
    }

    async function uploadBatch() {
        if (batchRunning || btnUpload.disabled) return;
        batchRunning = true;
        stopBatch = false;
        btnUpload.disabled = true;
        btnCancel.textContent = "Stop after current file";
        uploadCondition.disabled = true;
        for (const entry of batchEntries) {
            entry.condition.disabled = true;
            entry.recordedAt.disabled = true;
            entry.remove.disabled = true;
        }

        let saved = 0;
        let failed = 0;
        let skipped = 0;
        for (const entry of batchEntries) {
            if (!stopBatch) await refreshUploadLimit();
            if (stopBatch) {
                describeBatchFile(entry, "Not uploaded", "muted");
                skipped++;
                continue;
            }
            const problem = validateClient(entry.file);
            if (problem) {
                describeBatchFile(entry, problem, "danger");
                skipped++;
                continue;
            }
            describeBatchFile(entry, "Uploading", "muted");
            const result = await sendUpload(entry.file, entry.condition.value || uploadCondition.value, entry.recordedAt.value);
            if (result.payload) {
                appendVideoToList(result.payload.video, { select: false });
                const description = result.payload.frame_error ? "Uploaded. Reference frame unavailable." : "Uploaded";
                describeBatchFile(entry, description, result.payload.frame_error ? "warning" : "success");
                saved++;
            } else {
                describeBatchFile(entry, result.error, "danger");
                failed++;
                if (result.status === 401 || result.status === 403) stopBatch = true;
            }
        }
        batchRunning = false;
        progressWrap.classList.add("d-none");
        btnCancel.disabled = false;
        btnCancel.textContent = "Done";
        setUploadStage(saved + " uploaded, " + failed + " failed, " + skipped + " skipped.");
    }

    dropzone.addEventListener("click", function (e) {
        if (e.target.closest("#btnBrowseVideo") || e.target === dropzone) fileInput.click();
    });

    btnBrowse?.addEventListener("click", function (e) {
        e.stopPropagation();
        fileInput.click();
    });

    btnBrowseFolder.classList.toggle("d-none", !("webkitdirectory" in folderInput));
    btnBrowseFolder.addEventListener("click", function () { folderInput.click(); });
    folderInput.addEventListener("change", function () { selectFiles(folderInput.files, true); });
    fileInput.addEventListener("change", function () { selectFiles(fileInput.files); });

    ["dragenter", "dragover"].forEach(function (evt) {
        dropzone.addEventListener(evt, function (e) {
            e.preventDefault();
            dropzone.classList.add("dragover");
        });
    });

    ["dragleave", "drop"].forEach(function (evt) {
        dropzone.addEventListener(evt, function (e) {
            e.preventDefault();
            dropzone.classList.remove("dragover");
        });
    });

    dropzone.addEventListener("drop", function (event) {
        selectFiles(event.dataTransfer?.files);
    });

    btnUpload.addEventListener("click", function () {
        if (batchEntries) uploadBatch();
        else uploadFile();
    });

    btnCancel.addEventListener("click", function () {
        if (batchRunning) {
            stopBatch = true;
            btnCancel.disabled = true;
        } else if (activeXhr) {
            activeXhr.abort();
        } else {
            resetSelection();
        }
    });

    window.TAVIDM_upload = { resetSelection: resetSelection, openAnnotationWizard: openAnnotationWizard };
})();
