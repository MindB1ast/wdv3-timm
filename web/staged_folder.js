import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const panels = new Map();

function panelFor(node) {
    if (panels.has(node)) return panels.get(node);
    const panel = document.createElement("div");
    panel.style.cssText = "padding:6px;color:#ddd;background:#242832;font:12px sans-serif;white-space:pre-wrap;overflow:auto;max-height:240px";
    panel.textContent = "staged_cpu: план, стадии, монитор и итоговые счётчики появятся после запуска Tag Folder.";
    const widget = node.addDOMWidget("wdv3_staged", "wdv3_staged", panel, {
        serialize: false,
        getHeight: () => 210,
    });
    const entry = { panel, widget };
    panels.set(node, entry);
    return entry;
}

function renderLive(node, event) {
    if (event?.stage === "plan") {
        const plan = event.plan || {};
        const groups = (plan.groups || []).map(g => `${g.loader}:${g.wave}:${(g.stages || []).join("+")}`).join(", ");
        panelFor(node).panel.textContent =
            `staged_cpu план: кадров ${plan.frames ?? 0}; групп ${(plan.groups || []).length}; ` +
            `reused ${plan.reused ?? 0}, missing ${plan.missing ?? 0}, deferred ${plan.deferred ?? 0}\n` +
            `Группы: ${groups || "нет (кэш готов)"}`;
    } else if (event?.stage === "group_start" || event?.stage === "group_end") {
        const group = event.group || {};
        const progress = event.progress || {};
        panelFor(node).panel.textContent =
            `staged_cpu ${event.stage === "group_start" ? "стадия" : "завершена"}: ${group.loader} ` +
            `wave ${group.wave}, действий ${group.keys}; ${progress.done ?? 0}/${progress.total ?? 0}` +
            (event.failure || event.stop_reason ? `\n${event.failure || event.stop_reason}: ${event.diagnosis || ""}` : "");
    }
}

function renderSummary(node, summary) {
    if (!summary) return;
    const plan = summary.plan || {};
    const lines = [
        `staged_cpu: ${summary.status}${summary.mode ? ` (${summary.mode})` : ""}`,
        `План: кадров ${plan.frames ?? 0}, групп ${(plan.groups || []).length}; ` +
        `reused ${plan.reused ?? 0}, missing ${plan.missing ?? 0}, deferred ${plan.deferred ?? 0}`,
    ];
    for (const group of summary.groups || []) {
        lines.push(`Группа ${group.loader} wave ${group.wave}: ${(group.stages || []).join("+") || "—"}, ` +
            `${group.complete ? "complete" : "incomplete"}` +
            (group.execution?.diagnosis ? ` — ${group.execution.diagnosis}` : ""));
    }
    const calls = summary.model_calls || {};
    lines.push(`Кэш/вызовы: reused ${(summary.cache || {}).reused ?? 0}, computed ${(summary.cache || {}).computed ?? 0}; ` +
        `model_calls ${Object.entries(calls).filter(([, v]) => v).map(([k, v]) => `${k}=${v}`).join(" ") || "0"}`);
    const memory = summary.memory || {};
    if (memory.groups) {
        lines.push(`Память: групп ${memory.groups}, peak private ${memory.peak_private_bytes ?? "—"} B, ` +
            `peak RSS ${memory.peak_rss_bytes ?? "—"} B, min available ${memory.min_available_bytes ?? "—"} B`);
        lines.push(`Фазы: ${Object.entries(memory.phases || {}).map(([name, row]) =>
            `${name} ${row.samples} сэмпл(ов) ${Number(row.elapsed_seconds || 0).toFixed(2)} с`).join("; ") || "—"}`);
    }
    if (summary.diagnosis) lines.push(`Диагностика: ${summary.diagnosis}`);
    panelFor(node).panel.textContent = lines.join("\n");
}

app.registerExtension({
    name: "wdv3.staged-folder",
    async setup() {
        api.addEventListener("wdv3_staged_status", event => {
            const data = event?.detail || event || {};
            for (const node of app.graph?._nodes || []) {
                if (node?.type !== "WDV3TagFolder") continue;
                if (data.node_id != null && String(node.id) !== String(data.node_id)) continue;
                renderLive(node, data.event);
            }
        });
    },
    beforeRegisterNodeDef(Type, data) {
        if (data.name !== "WDV3TagFolder") return;
        const configured = Type.prototype.onConfigure;
        Type.prototype.onConfigure = function (...args) {
            const result = configured?.apply(this, args);
            panelFor(this);
            return result;
        };
        const executed = Type.prototype.onExecuted;
        Type.prototype.onExecuted = function (message) {
            const result = executed?.apply(this, arguments);
            const summary = message?.wdv3_staged?.[0];
            if (summary) renderSummary(this, summary);
            return result;
        };
    },
});
