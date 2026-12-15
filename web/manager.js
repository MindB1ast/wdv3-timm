import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

async function openManager() {
    const tab = window.open("about:blank", "_blank");
    if (tab) {
        tab.opener = null;
        tab.document.body.textContent = "Запуск WDV3 Manager…";
    }
    try {
        const response = await api.fetchApi("/wdv3/manager", { method: "POST" });
        if (response.status === 403) throw new Error("Откройте ComfyUI через localhost.");
        if (response.status === 404) throw new Error("Перезапустите ComfyUI и проверьте установку WDV3.");
        const result = await response.json();
        if (!response.ok || !/^http:\/\/127\.0\.0\.1:\d+\/$/.test(result.url))
            throw new Error(result.error || "Проверьте install.bat");
        if (tab && !tab.closed) tab.location.replace(result.url);
        else window.prompt("Откройте WDV3 Manager по ссылке:", result.url);
    } catch (error) {
        tab?.close();
        window.alert(`WDV3 Manager: ${error.message}`);
    }
}

app.registerExtension({
    name: "wdv3.manager",
    commands: [{ id: "wdv3.openManager", label: "WDV3 Manager", function: openManager }],
    menuCommands: [{ path: ["WDV3"], commands: ["wdv3.openManager"] }],
});
