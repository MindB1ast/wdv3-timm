import { app } from "../../scripts/app.js";

// Keep widget order and values intact for legacy workflow serialization.
const sizes = new WeakMap();
function refresh(node) {
    const enabled = name => node.widgets?.find(w => w.name === name)?.value;
    const saving = enabled("save_txt") || enabled("save_json") ||
        node.inputs?.some(input => input.name === "save_settings" && input.link != null);
    for (const widget of node.widgets || []) {
        let visible;
        if (["output_directory", "overwrite", "save_workflow"].includes(widget.name)) visible = saving;
        else if (["package_mode", "include_crops", "include_preview"].includes(widget.name)) visible = enabled("save_package");
        else if (widget.name === "tag_separator") visible = enabled("txt_mode") === "append";
        else continue;
        if (!visible && !sizes.has(widget)) {
            sizes.set(widget, {computeSize: widget.computeSize, hidden: widget.hidden});
            widget.hidden = true;
            widget.computeSize = () => [0, -4];
        } else if (visible && sizes.has(widget)) {
            Object.assign(widget, sizes.get(widget));
            sizes.delete(widget);
        }
    }
    node.setDirtyCanvas(true, true);
}

app.registerExtension({
    name: "wdv3.result-save",
    beforeRegisterNodeDef(Type, data) {
        if (!["WDV3TagFolder", "WDV3SaveResult", "WDV3ResultSaveSettings"].includes(data.name)) return;
        for (const event of ["onNodeCreated", "onConfigure", "onConnectionsChange", "onWidgetChanged"]) {
            const previous = Type.prototype[event];
            Type.prototype[event] = function (...args) {
                const result = previous?.apply(this, args);
                queueMicrotask(() => refresh(this));
                return result;
            };
        }
    },
});
