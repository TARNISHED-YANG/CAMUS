const state = {
  categories: {},
  overview: null,
  featured: [],
  activeCategory: "",
};

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => Array.from(document.querySelectorAll(selector));

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function formatNumber(value) {
  if (typeof value === "string") return value;
  const number = Number(value || 0);
  return new Intl.NumberFormat("en-US").format(number);
}

async function fetchJson(url, options, timeoutMs = 0) {
  const controller = timeoutMs > 0 ? new AbortController() : null;
  const timer = controller ? setTimeout(() => controller.abort(), timeoutMs) : null;
  try {
    const response = await fetch(url, controller ? { ...options, signal: controller.signal } : options);
    let data;
    try {
      data = await response.json();
    } catch (error) {
      if (controller?.signal.aborted) throw error;
      throw new Error(`接口 ${url} 返回了非 JSON 内容（HTTP ${response.status}），请检查 Flask 终端和访问地址。`);
    }
    if (!data || typeof data !== "object" || Array.isArray(data)) {
      throw new Error(`接口 ${url} 返回的数据格式无效。`);
    }
    if (!response.ok || data.ok === false) {
      const message = data.detail ? `${data.error}: ${data.detail}` : data.error;
      throw new Error(message || `Request failed: ${response.status}`);
    }
    return data;
  } catch (error) {
    if (controller?.signal.aborted) {
      throw new Error(`接口 ${url} 读取超时，请刷新页面重试，并检查 Flask 终端日志。`);
    }
    throw error;
  } finally {
    if (timer !== null) clearTimeout(timer);
  }
}

function setPage(page) {
  const target = ["dataset", "scorer", "generator"].includes(page) ? page : "dataset";
  $$("[data-page-panel]").forEach((panel) => {
    panel.classList.toggle("is-active", panel.dataset.pagePanel === target);
  });
  $$("[data-page]").forEach((button) => {
    button.classList.toggle("is-active", button.dataset.page === target);
  });
  if (window.location.hash !== `#${target}`) {
    window.history.replaceState(null, "", `#${target}`);
  }
}

function renderMetrics() {
  const summary = state.overview?.summary;
  if (!summary) return;
  $("#summaryMetrics").innerHTML = [
    ["大类别", summary.top_categories],
    ["小类别", summary.subcategories],
    ["标注样例", summary.dataset_items],
    ["长视频来源", summary.source_videos],
  ]
    .map(
      ([label, value]) => `
        <div class="metric-card">
          <span class="metric-value">${formatNumber(value)}</span>
          <span class="metric-label">${escapeHtml(label)}</span>
        </div>
      `,
    )
    .join("");
}

function renderPipeline() {
  const pipeline = state.overview?.pipeline;
  if (!Array.isArray(pipeline)) return;
  $("#pipelineList").innerHTML = pipeline
    .map((item) => `<li>${escapeHtml(item)}</li>`)
    .join("");
}

function categoryStats(name) {
  return state.overview?.top_categories?.find((item) => item.name === name) || null;
}

function renderCategoryList() {
  const names = Object.keys(state.categories);
  if (!names.length) {
    $("#categoryList").innerHTML = '<p class="muted">类别文件为空。</p>';
    return;
  }
  if (!state.activeCategory || !state.categories[state.activeCategory]) {
    state.activeCategory = names[0];
  }
  $("#categoryList").innerHTML = names
    .map((name) => {
      const stats = categoryStats(name);
      const count = stats ? formatNumber(stats.sample_count) : "0";
      return `
        <button class="category-button ${name === state.activeCategory ? "is-active" : ""}"
          type="button" data-category="${escapeHtml(name)}">
          ${escapeHtml(name)}
          <span class="category-count">${count}</span>
        </button>
      `;
    })
    .join("");

  $$("#categoryList .category-button").forEach((button) => {
    button.addEventListener("click", () => {
      state.activeCategory = button.dataset.category;
      renderCategoryList();
      renderCategoryDetail();
    });
  });
}

function renderCategoryDetail() {
  const name = state.activeCategory;
  const subcategories = state.categories[name] || [];
  const stats = categoryStats(name);
  const dimensions = state.overview?.dimensions || [];
  $("#categoryDetail").innerHTML = `
    <h3>${escapeHtml(name)}</h3>
    <p class="category-meta">
      ${formatNumber(stats?.sample_count || 0)} 条样例，${subcategories.length} 个小类
    </p>
    <div class="chip-wrap">
      ${subcategories.map((item) => `<span class="chip">${escapeHtml(item)}</span>`).join("")}
    </div>
    <div class="dimension-list">
      ${dimensions
        .map(
          (item) => `
            <div class="dimension-item">
              <strong>${escapeHtml(item.label)}</strong>
              <span>${escapeHtml(item.description)}</span>
            </div>
          `,
        )
        .join("")}
    </div>
  `;
}

function renderFeatured() {
  const gallery = $("#featuredGallery");
  if (!state.featured.length) {
    gallery.innerHTML = '<p class="muted">未找到精选图片，请检查数据目录和后端 FEATURED_IMAGE_PATHS 配置。</p>';
    return;
  }
  gallery.innerHTML = state.featured
    .map((item) => {
      const title = [item.top_cat, item.sub_cat].filter(Boolean).join(" / ") || item.filename;
      return `
        <figure class="sample-card">
          <img src="${escapeHtml(item.url)}" alt="${escapeHtml(title)}" loading="lazy" />
          <figcaption class="sample-caption">
            <h3>${escapeHtml(title)}</h3>
            <p>${escapeHtml(item.caption || item.filename)}</p>
          </figcaption>
        </figure>
      `;
    })
    .join("");
}

function renderSelects() {
  const topSelect = $("#scoreTopCat");
  const subSelect = $("#scoreSubCat");
  const names = Object.keys(state.categories);
  topSelect.innerHTML = names
    .map((name) => `<option value="${escapeHtml(name)}">${escapeHtml(name)}</option>`)
    .join("");

  const refreshSubcats = () => {
    const subs = state.categories[topSelect.value] || [];
    subSelect.innerHTML = subs
      .map((name) => `<option value="${escapeHtml(name)}">${escapeHtml(name)}</option>`)
      .join("");
  };

  topSelect.addEventListener("change", refreshSubcats);
  refreshSubcats();
}

function renderStatus(data) {
  const deps = data.dependencies || {};
  const missing = Object.entries(deps)
    .filter(([, available]) => !available)
    .map(([name]) => name);
  $("#modelStatus").innerHTML = `
    ${missing.length ? `<div>模型环境待确认：${escapeHtml(missing.join(", "))} 未在当前 Python 中发现。</div>` : ""}
    ${Object.entries(data.files || {})
      .filter(([, file]) => !file.exists)
      .map(([, file]) => `<div>缺少文件或目录：${escapeHtml(file.path)}</div>`).join("")}
  `;
  $("#modelStatus").hidden = !$("#modelStatus").innerHTML.trim();
  const config = data.generation || {};
  $("#sdConfigStrip").innerHTML = [
    `GPU ${data.devices?.sd35}`, `${config.width} x ${config.height}`,
    `${config.steps} steps`, `seed ${config.seed}`, `guidance ${config.guidance_scale}`,
  ].map((value) => `<span>${escapeHtml(value)}</span>`).join("");
}

function showError(container, message) {
  container.innerHTML = `<div class="error-box">${escapeHtml(message)}</div>`;
}

function setButtonBusy(button, busy, label) {
  if (!button.dataset.originalText) {
    button.dataset.originalText = button.textContent.trim();
  }
  button.disabled = busy;
  button.textContent = busy ? label : button.dataset.originalText;
}

function previewUpload(file) {
  const preview = $("#scorePreview");
  if (!file) {
    preview.innerHTML = '<span class="empty-preview">图片预览</span>';
    return;
  }
  const url = URL.createObjectURL(file);
  preview.innerHTML = `<img src="${url}" alt="Uploaded image preview" />`;
}

function setupUpload() {
  const input = $("#scoreImage");
  const box = $("#uploadBox");
  input.addEventListener("change", () => previewUpload(input.files?.[0]));
  box.addEventListener("dragover", (event) => {
    event.preventDefault();
    box.classList.add("is-dragging");
  });
  box.addEventListener("dragleave", () => box.classList.remove("is-dragging"));
  box.addEventListener("drop", (event) => {
    event.preventDefault();
    box.classList.remove("is-dragging");
    if (event.dataTransfer.files?.length) {
      input.files = event.dataTransfer.files;
      previewUpload(input.files[0]);
    }
  });
}

function renderScoreResult(data) {
  const maxHead = 30;
  const bar = (label, value) => {
    const pct = Math.max(0, Math.min(100, (Number(value) / maxHead) * 100));
    return `
      <div class="bar-row">
        <span>${escapeHtml(label)}</span>
        <div class="bar-track"><div class="bar-fill" style="width: ${pct}%"></div></div>
        <strong>${Number(value).toFixed(2)}</strong>
      </div>
    `;
  };

  $("#scoreResult").innerHTML = `
    <div class="score-main">
      <span>Weighted score · 0-120</span>
      <strong>${Number(data.weighted_score_0_120).toFixed(2)}</strong>
    </div>
    <div class="score-bars">
      ${bar("Semantic", data.semantic)}
      ${bar("Healing", data.healing)}
      ${bar("Quality", data.quality)}
    </div>
    <p class="success-note">
      Formula: S + 2H + Q · raw unweighted total 0-90: ${Number(data.raw_score_0_90 || data.raw_score).toFixed(2)}
    </p>
  `;
}

function setupScorer() {
  $("#scoreForm").addEventListener("submit", async (event) => {
    event.preventDefault();
    const image = $("#scoreImage").files?.[0];
    const result = $("#scoreResult");
    const button = $("#scoreButton");
    if (!image) {
      showError(result, "请先选择一张图片。");
      return;
    }
    if (!$("#scoreTopCat").value || !$("#scoreSubCat").value) {
      showError(result, "类别尚未加载，请检查类别文件配置。");
      return;
    }

    const formData = new FormData();
    formData.append("image", image);
    formData.append("top_cat", $("#scoreTopCat").value);
    formData.append("sub_cat", $("#scoreSubCat").value);

    setButtonBusy(button, true, "打分中...");
    result.innerHTML = '<p class="muted">正在加载打分模型并计算分数...</p>';
    try {
      const data = await fetchJson("/api/reward/score", {
        method: "POST",
        body: formData,
      });
      renderScoreResult(data);
    } catch (error) {
      showError(result, error.message);
    } finally {
      setButtonBusy(button, false);
    }
  });
}

function renderGenerateResult(data, side) {
  $(`#generatedFrame${side}`).innerHTML = `
    <img src="${escapeHtml(data.image_url)}" alt="${side === "Lora" ? "LoRA" : "基座"} 生成结果" />
  `;
  $(`#generateResult${side}`).innerHTML = `
    <p class="success-note">
      ${escapeHtml(data.width)} x ${escapeHtml(data.height)} · ${escapeHtml(data.steps)} steps · guidance ${escapeHtml(data.guidance_scale)} · seed ${escapeHtml(data.seed)} · ${escapeHtml(data.mode || "lora")}
    </p>
    <details class="generation-prompt"><summary>输入提示词</summary><p>${escapeHtml(data.prompt)}</p></details>
  `;
}

function setupGenerator() {
  const buttons = [$("#generateButton"), $("#generateLoraButton"), $("#generateBaseButton")];
  let busy = false;
  const run = async (modes) => {
    if (busy) return;
    const prompt = $("#promptInput").value.trim();
    const sideFor = (mode) => mode === "lora" ? "Lora" : "Base";
    if (!prompt) {
      modes.forEach((mode) => showError($(`#generateResult${sideFor(mode)}`), "请输入 prompt。"));
      return;
    }
    busy = true;
    buttons.forEach((button) => setButtonBusy(button, true, "生成中..."));
    $("#promptInput").disabled = true;
    modes.forEach((mode) => {
      const side = sideFor(mode);
      $(`#generatedFrame${side}`).innerHTML = '<span class="empty-preview">等待生成...</span>';
      $(`#generateResult${side}`).innerHTML = '<p class="muted">已排队，等待生成。</p>';
    });
    try {
      for (const mode of modes) {
        const side = sideFor(mode);
        const result = $(`#generateResult${side}`);
        result.innerHTML = '<p class="muted">正在加载模型并生成图像...</p>';
        try {
          const data = await fetchJson("/api/sd35/generate", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ prompt, mode }),
          });
          if (data.mode !== mode) throw new Error("后端返回的模型模式不匹配，请重启 Flask 后重试。");
          renderGenerateResult(data, side);
        } catch (error) {
          $(`#generatedFrame${side}`).innerHTML = '<span class="empty-preview">生成失败</span>';
          showError(result, error.message);
        }
      }
    } finally {
      busy = false;
      buttons.forEach((button) => setButtonBusy(button, false));
      $("#promptInput").disabled = false;
    }
  };
  $("#generateForm").addEventListener("submit", (event) => {
    event.preventDefault();
    return run(["base_sd_only", "lora"]);
  });
  $("#generateLoraButton").addEventListener("click", () => run(["lora"]));
  $("#generateBaseButton").addEventListener("click", () => run(["base_sd_only"]));
}

async function loadInitialData() {
  await Promise.allSettled([
    (async () => { try {
    const categories = await fetchJson("/api/categories");
    state.categories = categories.categories || {};
    renderCategoryList();
    renderCategoryDetail();
    renderSelects();
    } catch (error) {
    showError($("#categoryList"), error.message);
    showError($("#categoryDetail"), error.message);
    showError($("#scoreResult"), error.message);
    } })(),
    (async () => { try {
    state.overview = await fetchJson("/api/dataset/overview");
    renderMetrics();
    renderPipeline();
    if (Object.keys(state.categories).length) {
      renderCategoryList();
      renderCategoryDetail();
    }
    } catch (error) { showError($("#summaryMetrics"), error.message); } })(),
    (async () => { try {
    const featured = await fetchJson("/api/dataset/featured", undefined, 15000);
    state.featured = featured.items || [];
    renderFeatured();
    } catch (error) {
    showError($("#featuredGallery"), error.message);
    } })(),
    (async () => { try {
    renderStatus(await fetchJson("/api/system/status"));
    } catch (error) {
    $("#modelStatus").hidden = false;
    showError($("#modelStatus"), error.message);
    showError($("#sdConfigStrip"), error.message);
    } })(),
  ]);
}

function setupTabs() {
  $$("[data-page]").forEach((button) => {
    button.addEventListener("click", () => setPage(button.dataset.page));
  });
  window.addEventListener("hashchange", () => {
    setPage(window.location.hash.replace("#", ""));
  });
  setPage(window.location.hash.replace("#", "") || "dataset");
}

document.addEventListener("DOMContentLoaded", () => {
  setupTabs();
  setupUpload();
  setupScorer();
  setupGenerator();
  loadInitialData();
});
