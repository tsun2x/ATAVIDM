(() => {
    "use strict";

    const selectAll = document.getElementById("pickupSelectAll");
    const bulkButton = document.getElementById("pickupBulkDismiss");
    const bulkStatus = document.getElementById("pickupBulkStatus");
    const selectedItems = () => Array.from(document.querySelectorAll(".pickup-review-item .pickup-select-item:checked"));
    const refreshBulkControls = () => {
        const count = selectedItems().length;
        if (bulkButton) {
            bulkButton.disabled = count === 0;
            bulkButton.querySelector("[data-selected-count]").textContent = String(count);
        }
        const eligible = Array.from(document.querySelectorAll(".pickup-review-item .pickup-select-item:not(:disabled)"));
        if (selectAll) {
            selectAll.disabled = eligible.length === 0;
            selectAll.checked = eligible.length > 0 && eligible.every((checkbox) => checkbox.checked);
            selectAll.indeterminate = count > 0 && count < eligible.length;
        }
    };

    document.addEventListener("change", (event) => {
        if (event.target.matches(".pickup-select-item")) refreshBulkControls();
        if (event.target === selectAll) {
            document.querySelectorAll(".pickup-review-item .pickup-select-item:not(:disabled)")
                .forEach((checkbox) => { checkbox.checked = selectAll.checked; });
            refreshBulkControls();
        }
    });

    bulkButton?.addEventListener("click", async () => {
        const checkboxes = selectedItems();
        if (!checkboxes.length) return;
        if (!window.confirm(`Dismiss ${checkboxes.length} selected pending pickup review item(s)? The evidence records will be kept.`)) return;
        bulkButton.disabled = true;
        let dismissed = 0;
        const failures = [];
        for (const checkbox of checkboxes) {
            const card = checkbox.closest(".pickup-review-item");
            try {
                const response = await fetch(`/api/pickup-detail-review/${card.dataset.candidateId}/outcome`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ outcome: "dismissed", notes: "", expected_outcome: "pending" })
                });
                const result = await response.json();
                if (!response.ok || !result.success) throw new Error(result.error || "Could not dismiss item.");
                dismissed += 1;
            } catch (error) {
                failures.push(`${card.querySelector("code")?.textContent || card.dataset.candidateId}: ${error.message}`);
            }
        }
        if (bulkStatus) {
            bulkStatus.textContent = failures.length
                ? `Dismissed ${dismissed}; ${failures.length} failed. Refreshing to show current outcomes. ${failures.join("; ")}`
                : `Dismissed ${dismissed} item(s). Refreshing the queue.`;
        }
        window.TAVIDMRefreshNavCounts?.(true);
        window.setTimeout(() => window.location.reload(), 900);
    });

    refreshBulkControls();

    const leadActions = "[data-pickup-outcome], [data-pickup-send], [data-pickup-delete]";

    async function deleteLead(card, button, status) {
        const id = button.dataset.pickupDelete;
        const confirmId = window.prompt(
            `Type ${id} to delete this lead from Pickup Review. Evidence and linked violation records are kept.`
        );
        if (confirmId === null) return;
        if (confirmId !== id) {
            status.textContent = "The pickup lead ID did not match.";
            return;
        }
        const actions = card.querySelectorAll(leadActions);
        actions.forEach((action) => { action.disabled = true; });
        status.textContent = "Deleting lead…";
        try {
            const response = await fetch(`/api/pickup-detail-review/${card.dataset.candidateId}`, {
                method: "DELETE",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    confirm_id: confirmId,
                    expected_outcome: card.dataset.outcome,
                    expected_processing_run_id: Number(card.dataset.processingRunId) || null
                })
            });
            const result = await response.json().catch(() => null);
            if (!response.ok || !result?.success) throw new Error(result?.error || "Could not delete this lead.");
            window.location.reload();
        } catch (error) {
            status.textContent = error.message;
            actions.forEach((action) => { action.disabled = false; });
        }
    }

    document.addEventListener("click", async (event) => {
        const button = event.target.closest(leadActions);
        if (!button) return;
        const card = button.closest(".pickup-review-item");
        if (!card) return;
        const status = card.querySelector("[data-save-status]");
        if (button.hasAttribute("data-pickup-delete")) {
            await deleteLead(card, button, status);
            return;
        }
        const notes = card.querySelector("textarea");
        const outcome = button.dataset.pickupOutcome;
        const sending = button.hasAttribute("data-pickup-send");
        const notPickup = button.hasAttribute("data-pickup-not-a-pickup");
        if (sending && !window.confirm("Can you verify that this vehicle is a pickup and the person is in its cargo bed? Confirm to send it to Violation Review.")) return;
        const reviewerNotes = notes?.value.trim() || "";
        const decisionNotes = notPickup
            ? ["Vehicle is not a pickup.", reviewerNotes].filter(Boolean).join(" ")
            : reviewerNotes;
        if (decisionNotes.length > 2000) {
            if (status) status.textContent = "Shorten the notes before saving this outcome.";
            return;
        }
        const actions = card.querySelectorAll(leadActions);
        actions.forEach((action) => { action.disabled = true; });
        if (status) status.textContent = sending ? "Sending evidence…" : "Saving review outcome…";
        try {
            const expectedOutcome = card.dataset.outcome || "pending";
            const decision = sending
                ? { approved: true, expected_processing_run_id: Number(card.dataset.processingRunId) }
                : { outcome };
            const endpoint = sending ? "send" : "outcome";
            const response = await fetch(`/api/pickup-detail-review/${card.dataset.candidateId}/${endpoint}`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    ...decision,
                    notes: decisionNotes,
                    expected_outcome: expectedOutcome
                })
            });
            const result = await response.json().catch(() => null);
            if (!response.ok || !result?.success) {
                const message = sending ? "Could not send evidence. Reload the lead and try again." : "Could not save outcome.";
                throw new Error(result?.error || message);
            }
            card.dataset.outcome = result.outcome;
            const badge = card.querySelector("[data-outcome]");
            if (badge) badge.textContent = result.outcome;
            if (sending) {
                card.dataset.sent = "true";
                const rejectVehicle = card.querySelector("[data-pickup-not-a-pickup]");
                if (rejectVehicle) rejectVehicle.hidden = true;
                card.querySelector("[data-handoff]").hidden = false;
                const reference = "RQ-" + String(result.review_id).padStart(5, "0");
                card.querySelector("[data-handoff-reference]").textContent =
                    ` · ${reference} · ${result.review_status || "Review removed"}`;
                const link = card.querySelector("[data-handoff-link]");
                if (link) link.hidden = result.review_status !== "pending";
            }
            const sendButton = card.querySelector("[data-pickup-send]");
            if (sendButton) sendButton.hidden = card.dataset.sent === "true" || !["pending", "reviewed"].includes(result.outcome);
            const selector = card.querySelector(".pickup-select-item");
            if (selector && (sending || result.outcome !== "pending")) {
                selector.checked = false;
                selector.disabled = true;
                refreshBulkControls();
            }
            if (status) status.textContent = sending
                ? (result.idempotent ? "This lead was already sent." : "Pending review item created.")
                : `Saved as ${result.outcome}. This does not create a violation case.`;
            window.TAVIDMRefreshNavCounts?.(true);
        } catch (error) {
            if (status) status.textContent = error.message || "Could not save outcome.";
        } finally {
            actions.forEach((action) => { action.disabled = false; });
        }
    });
})();
