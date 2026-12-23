const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");

const nodes = new Map();
const context = vm.createContext({
  document: {
    addEventListener() {},
    querySelector(selector) {
      if (!nodes.has(selector)) nodes.set(selector, {
        innerHTML: "", textContent: "button", dataset: {}, disabled: false,
        listeners: {}, addEventListener(event, handler) { this.listeners[event] = handler; },
      });
      return nodes.get(selector);
    },
  },
  Intl,
  AbortController,
  setTimeout,
  clearTimeout,
  fetch: null,
});
vm.runInContext(fs.readFileSync(path.join(__dirname, "../static/js/app.js"), "utf8"), context);

(async () => {
  context.fetch = async () => ({ status: 502, ok: false, json: async () => { throw Error("HTML"); } });
  await assert.rejects(vm.runInContext('fetchJson("/api/categories")', context), /502/);
  context.fetch = async () => ({ status: 200, ok: true, json: async () => null });
  await assert.rejects(vm.runInContext('fetchJson("/api/categories")', context), /数据格式无效/);

  context.fetch = async (url, options) => new Promise((resolve, reject) => {
    options.signal.addEventListener("abort", () => reject(new Error("aborted")), { once: true });
  });
  await assert.rejects(vm.runInContext('fetchJson("/api/dataset/featured", undefined, 10)', context), /读取超时/);

  // A missing category file must not prevent the other sections from loading.
  context.fetch = async (url) => ({
    status: url === "/api/categories" ? 503 : 200,
    ok: url !== "/api/categories",
    json: async () => ({
      "/api/categories": { ok: false, error: "missing categories" },
      "/api/dataset/overview": { ok: true, summary: {}, pipeline: [] },
      "/api/dataset/featured": { ok: true, items: [] },
      "/api/system/status": { ok: true, devices: { sd35: "cuda:0" },
        debug: { base_sd_only: true }, generation: { steps: 20, width: 512, height: 512, seed: 42 } },
    })[url],
  });
  await vm.runInContext("loadInitialData()", context);
  assert.match(nodes.get("#categoryDetail").innerHTML, /missing categories/);
  assert.match(nodes.get("#featuredGallery").innerHTML, /未找到精选图片/);
  assert.match(nodes.get("#sdConfigStrip").innerHTML, /20 steps/);
  assert.equal(nodes.get("#modelStatus").innerHTML.trim(), "");
  assert.equal(nodes.get("#modelStatus").hidden, true);
  vm.runInContext('renderStatus({ dependencies: { torch: false }, files: {}, generation: {} })', context);
  assert.match(nodes.get("#modelStatus").innerHTML, /torch 未在当前 Python 中发现/);
  assert.equal(nodes.get("#modelStatus").hidden, false);
  assert.doesNotMatch(nodes.get("#modelStatus").innerHTML, /Model devices|Default SD mode|模型依赖已在当前/);
  const requests = [];
  context.fetch = async (url, options) => {
    const payload = JSON.parse(options.body);
    requests.push(payload);
    assert.equal(nodes.get("#generateButton").disabled, true);
    return { status: 200, ok: true, json: async () => ({ ok: true, ...payload,
      image_url: `/${payload.mode}.png`, width: 512, height: 512, steps: 20, seed: 42 }) };
  };
  vm.runInContext("setupGenerator()", context);
  vm.runInContext('$("#promptInput").value = "a quiet forest"', context);
  await nodes.get("#generateForm").listeners.submit({ preventDefault() {} });
  assert.deepEqual(requests, [
    { prompt: "a quiet forest", mode: "base_sd_only" },
    { prompt: "a quiet forest", mode: "lora" },
  ]);
  assert.match(nodes.get("#generatedFrameLora").innerHTML, /\/lora.png/);
  assert.match(nodes.get("#generatedFrameBase").innerHTML, /\/base_sd_only.png/);
  assert.equal(nodes.get("#generateButton").disabled, false);
  assert.equal(nodes.get("#promptInput").disabled, false);

  context.fetch = async (url, options) => {
    const payload = JSON.parse(options.body);
    return { status: payload.mode === "lora" ? 200 : 500, ok: payload.mode === "lora",
      json: async () => payload.mode === "lora"
        ? { ok: true, ...payload, image_url: "/lora-success.png" }
        : { ok: false, error: "base failed" } };
  };
  await nodes.get("#generateForm").listeners.submit({ preventDefault() {} });
  assert.match(nodes.get("#generateResultBase").innerHTML, /base failed/);
  assert.match(nodes.get("#generatedFrameBase").innerHTML, /生成失败/);
  assert.match(nodes.get("#generatedFrameLora").innerHTML, /lora-success/);
  console.log("Frontend checks passed: request errors, timeout, partial loading, paired generation, per-side failure.");
})().catch((error) => { console.error(error); process.exitCode = 1; });
