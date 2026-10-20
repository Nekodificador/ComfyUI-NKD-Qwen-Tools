import { app } from "../../scripts/app.js";

console.log("[NKD Qwen Tools] rev 0.1.0");

function hideWidget(widget) {
    widget.hidden = true;                              // classic canvas render (1.0)
    if (widget.options) widget.options.hidden = true;  // Vue layout render (2.0)
    widget.computeSize = () => [0, -4];                // collapse the gap on canvas (1.0)
}

function showWidget(widget) {
    widget.hidden = false;
    if (widget.options) widget.options.hidden = false;
    delete widget.computeSize;
}

// Push visibility changes to BOTH renderers: re-assigning node.widgets
// invalidates the 2.0 snapshot, the no-op property change makes Vue re-read it
// (a connection change does not do that on its own).
function refreshNode(node) {
    if (Array.isArray(node.widgets)) node.widgets = [...node.widgets];
    node.graph?.trigger?.("node:property:changed", {
        type: "node:property:changed", nodeId: node.id,
        property: "bgcolor", oldValue: node.bgcolor, newValue: node.bgcolor,
    });
    node.setSize(node.computeSize());
    node.setDirtyCanvas(true, true);
}

// widget.callback is the only hook that fires on edit in both renderers.
function wrapWidgetCallback(node, name, handler) {
    const w = node.widgets?.find(x => x.name === name);
    if (!w || w._nkd_cb_wrapped) return;
    const orig = w.callback;
    w.callback = function () {
        const r = orig?.apply(this, arguments);
        handler(node);
        return r;
    };
    w._nkd_cb_wrapped = true;
}

const getWidgetValue = (node, name) => node.widgets?.find(w => w.name === name)?.value;
const isInputConnected = (node, name) => node.inputs?.some(i => i.name === name && i.link != null) ?? false;
const isRefConnected = (node) => node.inputs?.some(i => i.name?.startsWith("ref_") && i.link != null) ?? false;

function setWidgetVisible(node, name, visible) {
    const w = node.widgets?.find(x => x.name === name);
    if (!w) return;
    if (visible) showWidget(w); else hideWidget(w);
}

function updatePresampling(node) {
    // Without a reference there is nothing to keep the size of: Resize hides and the
    // sizing controls always show (the backend sizes t2i from them anyway).
    const refOn = isRefConnected(node);
    const resize = !refOn || getWidgetValue(node, "resize") !== false;
    const aspect = getWidgetValue(node, "aspect_ratio");
    const maskOn = isInputConnected(node, "mask");

    setWidgetVisible(node, "resize", refOn);
    setWidgetVisible(node, "aspect_ratio", resize);
    setWidgetVisible(node, "megapixels", resize);
    setWidgetVisible(node, "custom_width", resize && aspect === "Custom");
    setWidgetVisible(node, "custom_height", resize && aspect === "Custom");

    setWidgetVisible(node, "bypass_reference", refOn);
    setWidgetVisible(node, "reference_strength", refOn);
    setWidgetVisible(node, "pack_references", refOn);

    // Image Fit only matters when the canvas ratio can differ from the source.
    const fitOn = resize && refOn && aspect !== "As Reference";
    const fit = getWidgetValue(node, "image_fit");
    setWidgetVisible(node, "image_fit", fitOn);
    setWidgetVisible(node, "outpaint_fill", fitOn && fit === "Outpaint");
    setWidgetVisible(node, "slide", fitOn && (fit === "Outpaint" || fit === "Center Crop"));

    for (const name of ["mask_expand", "mask_blur", "inpaint_blend", "use_detailing"]) {
        setWidgetVisible(node, name, maskOn);
    }
    // A stale use_detailing must not trigger a crop once the mask is gone.
    const detailing = node.widgets?.find(w => w.name === "use_detailing");
    if (!maskOn && detailing?.value === true) {
        detailing.value = false;
        detailing.callback?.(false);
    }
    setWidgetVisible(node, "detail_padding", maskOn && getWidgetValue(node, "use_detailing") === true);

    refreshNode(node);
}

function updatePostsampling(node) {
    const on = getWidgetValue(node, "auto_detect_edit_region") === true;
    for (const name of ["edge_softness", "region_padding", "fill_inner_gaps", "remove_specks", "extend_to_borders"]) {
        setWidgetVisible(node, name, on);
    }
    refreshNode(node);
}

function updateReferenceControl(node) {
    const on = isInputConnected(node, "mask");
    for (const name of ["region_weight", "outside_suppression", "region_hardness"]) {
        setWidgetVisible(node, name, on);
    }
    refreshNode(node);
}

const NODES = {
    NKDQwenPresampling: { update: updatePresampling, triggers: ["resize", "aspect_ratio", "image_fit", "use_detailing"] },
    NKDQwenPostsampling: { update: updatePostsampling, triggers: ["auto_detect_edit_region"] },
    NKDQwenReferenceControl: { update: updateReferenceControl, triggers: [] },
};

app.registerExtension({
    name: "nkd.qwen_tools",

    async beforeRegisterNodeDef(nodeType, nodeData) {
        const spec = NODES[nodeData.name];
        if (!spec) return;
        // "Refresh node definitions" re-runs this hook on the same prototype.
        if (nodeType.prototype.__nkdWrapped) return;
        nodeType.prototype.__nkdWrapped = true;

        const setup = (node) => {
            for (const name of spec.triggers) wrapWidgetCallback(node, name, spec.update);
            spec.update(node);
        };

        const origOnCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = origOnCreated?.apply(this, arguments);
            requestAnimationFrame(() => setup(this));
            return r;
        };

        // saved workflows restore widget values after creation
        const origOnConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = origOnConfigure?.apply(this, arguments);
            requestAnimationFrame(() => setup(this));
            return r;
        };

        const origOnConnectionsChange = nodeType.prototype.onConnectionsChange;
        nodeType.prototype.onConnectionsChange = function (type) {
            const r = origOnConnectionsChange?.apply(this, arguments);
            if (type === 1) spec.update(this);  // 1 = input
            return r;
        };
    },
});
