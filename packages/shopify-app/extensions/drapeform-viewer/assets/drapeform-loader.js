(function () {
  "use strict";

  function readPayload(root) {
    var scriptEl = root.querySelector("[data-drapeform-payload]");
    if (!scriptEl) return null;
    try {
      return JSON.parse(scriptEl.textContent || "{}");
    } catch (_err) {
      return null;
    }
  }

  function initBlock(root) {
    if (root.dataset.drapeformBound === "true") return;
    root.dataset.drapeformBound = "true";

    var launchBtn = root.querySelector("[data-drapeform-launch]");
    var posterEl = root.querySelector("[data-drapeform-poster]");
    var statusEl = root.querySelector("[data-drapeform-status]");
    var fabricSelect = root.querySelector("[data-drapeform-fabric]");
    var fixtureSelect = root.querySelector("[data-drapeform-fixture]");
    var bodySelect = root.querySelector("[data-drapeform-body-slot]");

    var payload = readPayload(root);
    var engineController = null;
    var loadingPromise = null;

    var state = {
      fabric: (fabricSelect && fabricSelect.value) || "eu_rpet_230",
      fixture: (fixtureSelect && fixtureSelect.value) || "ghost_mannequin",
      bodySlot: (bodySelect && bodySelect.value) || "m_balanced",
    };

    function syncStateFromControls() {
      state.fabric = (fabricSelect && fabricSelect.value) || state.fabric;
      state.fixture = (fixtureSelect && fixtureSelect.value) || state.fixture;
      state.bodySlot = (bodySelect && bodySelect.value) || state.bodySlot;
      root.setAttribute("data-active-fabric", state.fabric);
      root.setAttribute("data-active-fixture", state.fixture);
      root.setAttribute("data-active-body-slot", state.bodySlot);
      if (engineController && typeof engineController.update === "function") {
        engineController.update(state);
      }
    }

    if (fabricSelect) fabricSelect.addEventListener("change", syncStateFromControls);
    if (fixtureSelect) fixtureSelect.addEventListener("change", syncStateFromControls);
    if (bodySelect) bodySelect.addEventListener("change", syncStateFromControls);

    if (launchBtn) {
      launchBtn.addEventListener("click", function () {
        if (loadingPromise) return;
        var engineUrl =
          root.getAttribute("data-engine-url") ||
          (payload && payload.engine_bundle_url);
        if (!engineUrl) {
          if (statusEl) {
            statusEl.textContent = "3D engine bundle URL missing in product metafield.";
          }
          return;
        }

        launchBtn.disabled = true;
        if (statusEl) {
          statusEl.textContent = "Loading WebGPU 3D studio…";
        }

        loadingPromise = import(engineUrl)
          .then(function (mod) {
            if (typeof mod.mountDrapeformViewer !== "function") {
              throw new Error("mountDrapeformViewer export not found");
            }
            return mod.mountDrapeformViewer(root, payload, state);
          })
          .then(function (controller) {
            engineController = controller || null;
            if (posterEl) posterEl.hidden = true;
            launchBtn.hidden = true;
            if (statusEl) {
              statusEl.textContent =
                "3D WebGPU Viewer Active (" +
                state.fabric +
                " / " +
                state.fixture +
                " / " +
                state.bodySlot +
                ")";
            }
          })
          .catch(function (err) {
            loadingPromise = null;
            launchBtn.disabled = false;
            if (statusEl) {
              statusEl.textContent =
                "Unable to start 3D viewer: " +
                (err && err.message ? err.message : String(err));
            }
          });
      });
    }
  }

  function boot() {
    var nodes = document.querySelectorAll("[data-drapeform-root]");
    for (var i = 0; i < nodes.length; i += 1) {
      initBlock(nodes[i]);
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
