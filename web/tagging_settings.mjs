// Old workflows can restore a blank/DOM-widget placeholder into the new INT slot.
export function samBatchSize(value) {
    if ((typeof value !== 'number' && typeof value !== 'string') ||
        (typeof value === 'string' && !value.trim())) return 1;
    const number = Number(value);
    return Number.isSafeInteger(number) ? Math.min(16, Math.max(1, number)) : 1;
}

export function scheduleValue(value) {
    return value === 'staged_cpu' ? 'staged_cpu' : 'frame';
}

export function integerSetting(value, fallback, minimum) {
    if ((typeof value !== 'number' && typeof value !== 'string') ||
        (typeof value === 'string' && !value.trim())) return fallback;
    const number = Number(value);
    return Number.isSafeInteger(number) && number >= minimum ? number : fallback;
}

export function pollSeconds(value) {
    if ((typeof value !== 'number' && typeof value !== 'string') ||
        (typeof value === 'string' && !value.trim())) return 0.25;
    const number = Number(value);
    return Number.isFinite(number) && number > 0 ? number : 0.25;
}

export function repairTaggingSettings(node) {
    const widget = node.widgets?.find(widget => widget.name === 'sam_batch_size');
    if (widget) {
        widget.value = samBatchSize(widget.value);
        // Resolve at submission time as well, including subsequent user edits.
        widget.serializeValue = () => samBatchSize(widget.value);
    }
    const repair = (name, normalize) => {
        const item = node.widgets?.find(widget => widget.name === name);
        if (!item) return;
        item.value = normalize(item.value);
        item.serializeValue = () => normalize(item.value);
    };
    repair('schedule', scheduleValue);
    repair('reserve_mib', value => integerSetting(value, 768, 0));
    repair('tree_limit_mib', value => integerSetting(value, 4608, 1));
    repair('poll_seconds', pollSeconds);
}
