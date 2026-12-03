/* DOM-facing adapter for reattaching the live monitor to a replacement camera worker. */
(function (global) {
    "use strict";

    function rememberedCamera(storage, cameraId) {
        const key = "tavidm.live.camera";
        try {
            if (cameraId === undefined) return storage().getItem(key);
            if (cameraId === null) storage().removeItem(key);
            else storage().setItem(key, String(cameraId));
        } catch (_) {
            // Storage can be unavailable in a restricted browser.
        }
        return null;
    }

    function create(controller, options) {
        var pendingImageSrc = null;
        var attachmentCount = 0;
        options = options || {};

        function setStatus(message) {
            if (typeof options.setStatus === "function") options.setStatus(message);
        }

        function observe(camera, status, running) {
            if (!camera) return "idle";
            if (status === "reconnecting") pendingImageSrc = null;
            var result = controller.observe(status, running, function () {
                attachmentCount += 1;
                pendingImageSrc = camera.stream_url + "?reconnect=" + Date.now() + "-" + attachmentCount;
                if (typeof options.showImage === "function") options.showImage(pendingImageSrc);
                setStatus("Camera is receiving frames. Attaching to the preview…");
            });
            if (result === "timeout") {
                setStatus("Camera restart is taking too long. Select the camera again to retry.");
            } else if (result === "stopped") {
                setStatus("Camera stream was stopped during restart. Select the camera again to start it.");
            } else if (result === "error") {
                setStatus("Camera restart failed. Check the stream status before retrying.");
            }
            return result;
        }

        return {
            begin: function (camera, status, running) {
                controller.begin();
                return observe(camera, status, running);
            },
            observe: observe,
            imageLoaded: function (src) {
                if (!pendingImageSrc || src !== pendingImageSrc) return false;
                pendingImageSrc = null;
                if (!controller.imageLoaded()) return false;
                setStatus("Reconnected to the camera stream.");
                return true;
            },
            imageFailed: function (src) {
                if (!pendingImageSrc || src !== pendingImageSrc) return "idle";
                pendingImageSrc = null;
                var result = controller.imageFailed();
                if (result === "retry") setStatus("The new stream did not attach yet; retrying while the camera is live…");
                if (result === "timeout") setStatus("Could not attach to the restarted camera stream. Select the camera again to retry.");
                return result;
            },
            reset: function () {
                pendingImageSrc = null;
                controller.reset();
            },
        };
    }

    global.TAVIDMLiveCameraReconnectUI = { create: create, rememberedCamera: rememberedCamera };
})(typeof window !== "undefined" ? window : global);
