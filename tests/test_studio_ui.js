const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const indexHtml = fs.readFileSync(path.join(__dirname, "../web_ui/index.html"), "utf8");
const appJs = fs.readFileSync(path.join(__dirname, "../web_ui/app.js"), "utf8");

test("index.html has balanced <div> tags and keeps Studio modes inside the same .card", () => {
    const opens = (indexHtml.match(/<div\b[^>]*>/gi) || []).length;
    const closes = (indexHtml.match(/<\/div>/gi) || []).length;
    assert.equal(opens, closes, `Unbalanced <div> count: ${opens} opens vs ${closes} closes`);

    // Verify studioModePrompt, studioModeBridge, and studioModeBlend share the same depth inside #tab-studio's first .card
    const studioStart = indexHtml.indexOf('id="tab-studio"');
    const cardStart = indexHtml.indexOf('<div class="card">', studioStart);
    const resultCardStart = indexHtml.indexOf('id="studioResultCard"', cardStart);
    const cardSlice = indexHtml.slice(cardStart, resultCardStart);

    const depths = {};
    let depth = 0;
    const tagRe = /<\/?div\b[^>]*>/gi;
    let m;
    while ((m = tagRe.exec(cardSlice)) !== null) {
        const tag = m[0];
        if (tag.startsWith("</")) {
            depth -= 1;
        } else {
            depth += 1;
            const idMatch = tag.match(/id="([^"]+)"/);
            if (idMatch) depths[idMatch[1]] = depth;
        }
    }
    assert.equal(depth, 0, "Studio mode card slice should close cleanly back to depth 0");
    assert.equal(depths.studioModePrompt, 2);
    assert.equal(depths.studioModeBridge, 2);
    assert.equal(depths.studioModeBlend, 2);
});

test("Preferences keeps #btnTestLlm outside #cloudLlmConfigBox and includes #btnClearCloudKey", () => {
    const cloudIdIdx = indexHtml.indexOf('id="cloudLlmConfigBox"');
    const cloudTagStart = indexHtml.lastIndexOf("<div", cloudIdIdx);
    const clearKeyIdx = indexHtml.indexOf('id="btnClearCloudKey"');
    const testBtnIdx = indexHtml.indexOf('id="btnTestLlm"');
    const criticIdx = indexHtml.indexOf('id="prefCriticDepth"');
    assert.ok(cloudTagStart > 0 && clearKeyIdx > cloudTagStart);
    assert.ok(testBtnIdx > clearKeyIdx && testBtnIdx < criticIdx);
    // Find exact closing tag of #cloudLlmConfigBox
    const tagRe = /<\/?div\b[^>]*>/gi;
    tagRe.lastIndex = cloudTagStart;
    let depth = 0;
    let cloudEnd = -1;
    let m;
    while ((m = tagRe.exec(indexHtml)) !== null) {
        depth += m[0].startsWith("</") ? -1 : 1;
        if (depth === 0) {
            cloudEnd = tagRe.lastIndex;
            break;
        }
    }
    assert.ok(cloudEnd > cloudTagStart, "#cloudLlmConfigBox should close cleanly");
    assert.ok(clearKeyIdx < cloudEnd, "#btnClearCloudKey should live inside #cloudLlmConfigBox");
    assert.ok(testBtnIdx > cloudEnd, "#btnTestLlm should appear after #cloudLlmConfigBox closes");
});

test("Studio preview button carries separate data-name and data-artist attributes", () => {
    assert.match(appJs, /class="btn btn-xs preview-btn"[^>]*data-name=/);
    assert.match(appJs, /class="btn btn-xs preview-btn"[^>]*data-artist=/);
    assert.match(appJs, /name:\s*prevBtn\.dataset\.name\s*\|\|\s*prevBtn\.dataset\.title/);
    assert.match(appJs, /artist:\s*prevBtn\.dataset\.artist\s*\|\|\s*""/);
});

test("Studio SSE listens on run_error separately from transport onerror and closes streams on pagehide", () => {
    assert.match(appJs, /es\.addEventListener\("run_error"/);
    assert.doesNotMatch(appJs, /es\.addEventListener\("error"/);
    assert.match(appJs, /es\.onerror\s*=/);
    assert.match(appJs, /window\.addEventListener\("pagehide"/);
    assert.match(appJs, /\/api\/playlists\/archive\/activate/);
});

test("applyPresetByName updates ratio UI and guardrailsDirty protects unsaved chips", async () => {
    const elements = new Map();
    const makeEl = () => ({
        value: "",
        checked: false,
        textContent: "",
        innerHTML: "",
        style: {},
        dataset: {},
        disabled: false,
        classList: { toggle() {}, add() {}, remove() {}, contains() { return false; } },
        appendChild() {},
    });
    const document = {
        hidden: false,
        createElement: makeEl,
        getElementById(id) {
            if (!elements.has(id)) elements.set(id, makeEl());
            return elements.get(id);
        },
        querySelectorAll() { return []; },
    };
    const context = vm.createContext({
        document,
        window: { addEventListener() {} },
        setTimeout: () => 0,
        clearTimeout: () => {},
        fetch: async (url) => ({
            ok: true,
            headers: { get: () => "application/json" },
            json: async () => url.includes("/api/status")
                ? { studio: { session_avoid_artists: ["ServerArt"], session_avoid_genres: [] }, hardware: {}, pipeline: {}, job: {} }
                : { avoid_artists: ["PresetArt"], avoid_genres: [] },
        }),
    });
    const boot = appJs.indexOf("    // Boot");
    vm.runInContext(
        appJs.slice(0, boot) + "globalThis.app = { state, applyPresetByName, refreshStatus };})();",
        context
    );
    const app = context.app;
    let ratioSynced = 0;
    app.state.syncRatioUi = () => { ratioSynced += 1; };
    app.state.presets = { Focus: { avoid_artists: ["PresetArt"], local_only: true, size: 20 } };

    await app.applyPresetByName("Focus");
    assert.equal(ratioSynced, 1);
    assert.equal(app.state.guardrailsDirty, false);
    assert.deepEqual(Array.from(app.state.avoidArtists), ["PresetArt"]);

    // While dirty, background refreshStatus must NOT overwrite local unsaved chips
    app.state.avoidArtists = ["LocalUnsaved"];
    app.state.guardrailsDirty = true;
    await app.refreshStatus(true);
    assert.deepEqual(Array.from(app.state.avoidArtists), ["LocalUnsaved"]);
});
