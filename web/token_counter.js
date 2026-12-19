// SPDX-License-Identifier: GPL-3.0-only
import { app } from "../../scripts/app.js";

const labels = {
    zh: {
        capacity: "建议容量", copy: "复制", copied: "已复制", manual: "请手动复制",
        image: "图像", text: "文本", total: "合计", positive: "正向", negative: "负向", align: "对齐",
    },
    en: {
        capacity: "Suggested capacity", copy: "Copy", copied: "Copied", manual: "Copy manually",
        image: "Image", text: "Text", total: "Total", positive: "Positive", negative: "Negative", align: "Align",
    },
};

function language() {
    const locale = app.extensionManager?.setting?.get?.("Comfy.Locale")
        || document.documentElement.lang || navigator.language;
    return /^zh/i.test(locale) ? labels.zh : labels.en;
}

function render(counts) {
    const row = document.createElement("div");
    const t = language();
    const { capacity, total, image, text, positive, negative, alignment } = counts;
    const header = document.createElement("div");
    header.style.cssText = "display:flex;align-items:center;justify-content:space-between;gap:6px;flex-wrap:wrap";
    const button = document.createElement("button");
    button.type = "button";
    button.style.cssText = `display:flex;align-items:center;gap:8px;padding:3px 9px;border-radius:6px;
        color:inherit;background:var(--comfy-input-bg,#333);border:1px solid var(--border-color,#666);cursor:pointer`;
    const number = document.createElement("strong");
    number.style.fontSize = "17px";
    number.textContent = String(capacity);
    const status = document.createElement("span");
    status.setAttribute("aria-live", "polite");
    status.textContent = t.copy;
    button.append(number, status);
    button.onclick = async () => {
        try {
            await navigator.clipboard.writeText(number.textContent);
            status.textContent = t.copied;
        } catch {
            // Clipboard access may be unavailable on a LAN over HTTP.
            window.getSelection()?.selectAllChildren(number);
            status.textContent = t.manual;
        }
        setTimeout(() => { status.textContent = t.copy; }, 1600);
    };
    header.append(t.capacity, button);
    const sum = document.createElement("div");
    sum.textContent = `${t.image} ${image} + ${t.text} ${text} = ${t.total} ${total}`;
    const detail = document.createElement("div");
    detail.style.cssText = "font-size:11px;opacity:.82";
    detail.textContent = `${t.positive} ${positive}  ·  ${t.negative} ${negative}  ·  ${t.align} ${alignment}`;
    row.append(header, sum, detail);
    return row;
}

const panels = new WeakMap();

function showCounts(node, counts) {
    let panel = panels.get(node);
    if (!panel) {
        panel = document.createElement("section");
        panel.style.cssText = `box-sizing:border-box;padding:8px 10px;border-radius:8px;overflow:auto;
            color:var(--input-text,#eee);background:var(--comfy-menu-bg,#222);font:12px/1.65 system-ui;
            font-variant-numeric:tabular-nums;user-select:text`;
        node.addDOMWidget("token_count_report", "k2-report", panel, {
            serialize: false, getMinHeight: () => 94, getMaxHeight: () => 94,
        });
        panels.set(node, panel);
        const [width, height] = node.computeSize();
        node.setSize([Math.max(node.size[0], width, 300), Math.max(node.size[1], height)]);
    }
    panel.replaceChildren(...counts.map(render));
    panel.scrollTop = 0;
    node.setDirtyCanvas(true, true);
}

app.registerExtension({
    name: "K2.TokenCounter",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "K2TokenCounter") return;
        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            const result = onExecuted?.apply(this, arguments);
            const counts = message?.k2_counts;
            if (counts?.length) showCounts(this, counts);
            return result;
        };
    },
});
