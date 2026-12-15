import { app } from "../../scripts/app.js";

// The backend also resolves "preset" for API prompts and old saved widgets.
// Only an explicit user selection should replace edits to a saved profile.
const defaults = {
    coordinate_order: "x1,y1,x2,y2", units: "pixels", origin: "standard",
    enclosure: "none", invert_x: false, invert_y: false, anchor: "top_left",
};
const presets = {
    normalized: {units: "normalized"},
    xywh: {coordinate_order: "x,y,w,h"},
    center_xywh: {coordinate_order: "cx,cy,w,h"},
    YOLO: {coordinate_order: "cx,cy,w,h", units: "normalized"},
    "MOSS Layout": {coordinate_order: "y1,x1,y2,x2", origin: "center", enclosure: "outward"},
};

app.registerExtension({
    name: "wdv3.coordinate-settings",
    beforeRegisterNodeDef(Type, data) {
        if (data.name !== "WDV3CoordinateSettings") return;
        const created = Type.prototype.onNodeCreated;
        Type.prototype.onNodeCreated = function(...args) {
            const result = created?.apply(this, args);
            const fields = Object.fromEntries(this.widgets.map(w => [w.name, w]));
            const preset = fields.preset;
            const callback = preset.callback;
            preset.callback = (...values) => {
                callback?.apply(preset, values);
                if (app.configuringGraph) return;
                const profile = {...defaults, ...presets[preset.value]};
                for (const [key, value] of Object.entries(profile)) {
                    if (fields[key]) fields[key].value = value;
                }
                this.setDirtyCanvas(true, true);
            };
            return result;
        };
    },
});
