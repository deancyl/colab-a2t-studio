(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const state = {
    config: {},
    accounts: [],
    runtimes: [],
    mode: "free",
    selectedAccounts: new Set(),
    pickedFiles: [],
    jobs: [],
    activeJobId: "",
    activeJob: null,
    activeView: "monitor",
    reviewItems: [],
    reviewFileKey: "",
    reviewSpeakerMap: {},
    reviewTextOverrides: {},
    logPlain: true,
    logScrollPaused: false,
    renderedLogJobId: "",
    renderedLogPlain: true,
    renderedLogCount: 0,
    loginFlowId: "",
    formDirty: false,
    manuallyClearedTiers: new Set(),
    pollFailCount: 0,
    healthFailCount: 0,
    confirmResolve: null,
    reviewDirty: false,
    submittingJob: false,
    toastTimer: null,
  };

  async function api(url, opts = {}) {
    const res = await fetch(url, opts);
    let data = null;
    try { data = await res.json(); } catch (_) { data = null; }
    if (!res.ok) {
      const err = new Error((data && (data.detail || data.error)) || `请求失败 (${res.status})`);
      err.status = res.status;
      err.payload = data;
      throw err;
    }
    return data || {};
  }

  function toast(msg, ms = 2800) {
    const el = $("toast");
    if (!el) return;
    el.textContent = String(msg || "");
    el.classList.remove("hidden");
    clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(() => el.classList.add("hidden"), ms);
  }

  function escapeHtml(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtDur(sec) {
    const s = Math.max(0, Math.round(Number(sec || 0)));
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const r = s % 60;
    if (h > 0) return `${h}:${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
    return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
  }

  function fmtMs(ms) {
    return fmtDur(Math.floor(Math.max(0, Number(ms || 0)) / 1000));
  }

  function translateLog(line) {
    let s = String(line || "");
    if (!state.logPlain) return s;
    if (/503|service unavailable/i.test(s)) s += "（解读：Google 免费机房暂满，正在自动切换账号或降级 CPU）";
    else if (/412|too many/i.test(s)) s += "（解读：该账号已有活跃实例，已避让保护防止冲突）";
    else if (/429|quota|exhausted/i.test(s)) s += "（解读：当前账号 GPU 额度耗尽，将自动切换或回退 CPU）";
    else if (/HF_HUB_OFFLINE|offline_cache/i.test(s)) s += "（解读：已命中本机缓存，免重复下载模型）";
    return s;
  }

  function showConfirm({ title = "请确认操作", message = "", okText = "确认", okClass = "btn btn-danger", cancelText = "取消" } = {}) {
    return new Promise((resolve) => {
      if (state.confirmResolve) {
        const prev = state.confirmResolve;
        state.confirmResolve = null;
        prev(false);
      }
      state.confirmResolve = resolve;
      $("confirmModalTitle").textContent = title;
      $("confirmModalText").textContent = message;
      const okBtn = $("btnConfirmOk");
      const cancelBtn = $("btnConfirmCancel");
      okBtn.textContent = okText;
      okBtn.className = okClass;
      cancelBtn.textContent = cancelText;
      $("modalConfirm").classList.remove("hidden");
      cancelBtn.focus();
    });
  }

  function closeConfirm(result) {
    $("modalConfirm").classList.add("hidden");
    if (state.confirmResolve) {
      const fn = state.confirmResolve;
      state.confirmResolve = null;
      fn(Boolean(result));
    }
  }

  function updateDisconnectBanner(source, ok) {
    if (source === "poll") state.pollFailCount = ok ? 0 : state.pollFailCount + 1;
    if (source === "health") state.healthFailCount = ok ? 0 : state.healthFailCount + 1;
    const shouldShow = state.pollFailCount >= 2 || state.healthFailCount >= 2;
    $("disconnectBanner").classList.toggle("hidden", !shouldShow);
  }

  function updateFreeCpuMaxLabel(minutes) {
    const m = Math.max(1, Number(minutes || state.config.free_cpu_max_minutes || 15));
    const opt = $("optFreeStrategyAuto");
    if (opt) {
      opt.textContent = `智能路由（≤${m}分钟优先 CPU，>${m}分钟优先 T4 + 503 自动回退 CPU）`;
    }
  }

  function syncLinkedControls() {
    const isPro = state.mode === "pro";
    const isForceCpu = !isPro && $("selFreeStrategy").value === "cpu";
    const engine = $("selAsrEngine") ? $("selAsrEngine").value : "auto";

    // Pro mode disables keep_free_warm
    const keepChk = $("chkKeepFreeWarm");
    const keepRow = $("rowKeepFreeWarm");
    const keepHint = $("hintKeepFreeWarm");
    if (keepChk && keepRow && keepHint) {
      keepChk.disabled = isPro;
      keepRow.classList.toggle("option-disabled", isPro);
      if (isPro) {
        keepHint.textContent = "Pro 付费模式默认自动停机止费，不使用免费热机。";
        keepHint.classList.remove("hidden");
      } else {
        keepHint.textContent = "";
        keepHint.classList.add("hidden");
      }
    }

    // Force CPU disables wait_gpu controls
    const waitChk = $("chkWaitGpuEnabled");
    const waitInp = $("inpWaitGpuMaxMin");
    const waitRow = $("rowWaitGpu");
    const waitHint = $("hintWaitGpu");
    if (waitChk && waitInp && waitRow && waitHint) {
      waitChk.disabled = isForceCpu;
      waitInp.disabled = isForceCpu;
      waitRow.classList.toggle("option-disabled", isForceCpu);
      if (isForceCpu) {
        waitHint.textContent = "当前为强制 CPU 模式，无需排队等待 GPU。";
        waitHint.classList.remove("hidden");
      } else {
        waitHint.textContent = "";
        waitHint.classList.add("hidden");
      }
    }

    // Engine capability hints
    const engHint = $("asrEngineHint");
    if (engHint) {
      engHint.classList.remove("warn");
      if (engine === "qwen3" && isForceCpu) {
        engHint.textContent = "⚠️ Qwen3-ASR 仅支持 GPU（实验），纯 CPU 模式下建议切回「智能推荐」或「Free CPU 极速（SenseVoice）」。";
        engHint.classList.add("warn");
        engHint.classList.remove("hidden");
      } else if (engine === "qwen3") {
        engHint.textContent = "ℹ️ 实验引擎：需分配到 GPU 运行，若当前任务回退至 CPU 请改用其它引擎。";
        engHint.classList.remove("hidden");
      } else if (engine === "sherpa") {
        engHint.textContent = "ℹ️ 免 PyTorch 轻量化引擎，最适合 Free CPU 极速免排队转写。";
        engHint.classList.remove("hidden");
      } else {
        engHint.textContent = "";
        engHint.classList.add("hidden");
      }
    }
  }

  async function saveConfigPatch(patch) {
    try {
      const res = await api("/api/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(patch),
      });
      if (res && res.config) {
        state.config = res.config;
        updateFreeCpuMaxLabel(res.config.free_cpu_max_minutes);
      }
    } catch (e) {
      toast(`保存设置失败: ${e.message}`, 4000);
    }
  }

  function syncPresetHighlight() {
    const mode = state.mode;
    const strat = $("selFreeStrategy").value;
    const useSpk = $("chkUseSpk").checked;
    let activeKey = "";
    if (mode === "free") {
      if (strat === "cpu") activeKey = "cpu_only";
      else if (strat === "auto") activeKey = useSpk ? "meeting" : "solo";
    }
    document.querySelectorAll("#presetGrid .preset-card").forEach((c) => {
      c.classList.toggle("active", Boolean(activeKey) && c.dataset.preset === activeKey);
    });
  }

  function setReviewDirty(flag) {
    state.reviewDirty = Boolean(flag);
    const btn = $("btnSaveReview");
    if (btn) {
      btn.textContent = state.reviewDirty ? "💾 保存审校修订 *" : "💾 保存审校修订";
      btn.classList.toggle("btn-dirty", state.reviewDirty);
    }
  }

  function applyModeUI(mode, persist = false) {
    state.mode = mode === "pro" ? "pro" : "free";
    $("tabModeFree").classList.toggle("active", state.mode === "free");
    $("tabModePro").classList.toggle("active", state.mode === "pro");
    $("freeOptionsBox").classList.toggle("hidden", state.mode !== "free");
    $("proOptionsBox").classList.toggle("hidden", state.mode !== "pro");
    syncPresetHighlight();
    syncLinkedControls();
    renderAccounts();
    updateRoutePreview();
    if (persist) saveConfigPatch({ preferred_mode: state.mode });
  }

  function renderAccounts() {
    const box = $("accountsContainer");
    const targetTier = state.mode;
    const filtered = state.accounts.filter((a) => String(a.tier || "free").toLowerCase() === targetTier);

    if (!filtered.length) {
      box.innerHTML = `<div class="hint">暂无 ${targetTier === "pro" ? "Pro" : "Free"} 账号，请点击右上角「+ 绑定 Google 账号」。</div>`;
      return;
    }

    // Auto-select first eligible account in this tier unless user manually cleared all in this tier
    const validNames = new Set(filtered.map((a) => a.account));
    const currentInTier = [...state.selectedAccounts].filter((n) => validNames.has(n));
    if (!currentInTier.length && !state.manuallyClearedTiers.has(targetTier)) {
      state.selectedAccounts.add(filtered[0].account);
    }

    const rtMap = new Map();
    for (const rt of state.runtimes || []) {
      const acct = String(rt.account || rt.account_name || "").trim();
      if (!acct) continue;
      if (!rtMap.has(acct)) rtMap.set(acct, []);
      rtMap.get(acct).push(rt);
    }

    box.innerHTML = filtered
      .map((a) => {
        const checked = state.selectedAccounts.has(a.account) ? "checked" : "";
        const badge = targetTier === "pro"
          ? `<span class="acc-badge pro">Pro · ${Number(a.ccu_balance || 0).toFixed(1)} CCU</span>`
          : `<span class="acc-badge">Free</span>`;
        const acctRts = rtMap.get(a.account) || [];
        const stopBtn = acctRts.length
          ? `<button type="button" class="acc-stop-btn" data-acc="${escapeHtml(a.account)}" title="释放该账号的活跃云端运行时">释放${acctRts.length > 1 ? `(${acctRts.length})` : ""}</button>`
          : "";
        return `
          <div class="acc-item">
            <label class="acc-left">
              <input type="checkbox" class="acc-chk" value="${escapeHtml(a.account)}" ${checked} />
              <span class="acc-name" title="${escapeHtml(a.email || a.account)}">${escapeHtml(a.account)}</span>
            </label>
            <span class="acc-right">
              ${badge}
              ${stopBtn}
              <button type="button" class="acc-remove-btn" data-acc="${escapeHtml(a.account)}" title="解绑该账号">解绑</button>
            </span>
          </div>`;
      })
      .join("");

    box.querySelectorAll(".acc-chk").forEach((chk) => {
      chk.addEventListener("change", () => {
        if (chk.checked) {
          state.selectedAccounts.add(chk.value);
          state.manuallyClearedTiers.delete(targetTier);
        } else {
          state.selectedAccounts.delete(chk.value);
          const leftInTier = [...state.selectedAccounts].filter((n) => validNames.has(n));
          if (!leftInTier.length) state.manuallyClearedTiers.add(targetTier);
        }
        updateRoutePreview();
      });
    });

    box.querySelectorAll(".acc-stop-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const acct = btn.dataset.acc || "";
        if (!acct) return;
        const acctRts = rtMap.get(acct) || [];
        const confirmed = await showConfirm({
          title: "释放单号运行时",
          message: `确定释放账号「${acct}」上的 ${acctRts.length} 个云端运行时吗？释放后该实例将立即停止计费。`,
          okText: "确认释放",
          okClass: "btn btn-danger",
        });
        if (!confirmed) return;
        try {
          const singleSession = acctRts.length === 1
            ? (acctRts[0].session_name || acctRts[0].session || acctRts[0].name || null)
            : null;
          await api("/api/runtimes/stop", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              account: acct,
              session_name: singleSession,
              stop_all_for_account: acctRts.length > 1 || !singleSession,
            }),
          });
          toast(`🛑 已请求释放账号「${acct}」的运行时`);
          await refreshAccounts(true);
        } catch (e) {
          toast(`释放失败: ${e.message}`, 4000);
        }
      });
    });

    box.querySelectorAll(".acc-remove-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const acct = btn.dataset.acc || "";
        if (!acct) return;
        const confirmed = await showConfirm({
          title: "解绑 Google 账号",
          message: `确定解绑账号「${acct}」吗？解绑后仅删除本地授权缓存，不会影响你的 Google 账号本身。`,
          okText: "确认解绑",
          okClass: "btn btn-danger",
        });
        if (!confirmed) return;
        try {
          await api("/api/accounts/remove", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ account: acct }),
          });
          state.selectedAccounts.delete(acct);
          toast(`🗑️ 已解绑账号 ${acct}`);
          await refreshAccounts(false);
        } catch (e) {
          toast(`解绑失败: ${e.message}`);
        }
      });
    });
  }

  function renderPickedFiles() {
    const list = $("selectedFilesList");
    if (!state.pickedFiles.length) {
      list.innerHTML = "";
      $("routePreviewBar").classList.add("hidden");
      return;
    }
    list.innerHTML = state.pickedFiles
      .map((f, idx) => {
        const durText = f.duration_sec > 0 ? fmtDur(f.duration_sec) : (f.is_zip ? "ZIP 压缩包" : `${f.size_mb} MB`);
        return `
          <div class="file-chip">
            <span class="file-chip-name" title="${escapeHtml(f.path)}">${escapeHtml(f.name)}</span>
            <span class="file-chip-meta">${escapeHtml(durText)}</span>
            <button class="file-chip-del" data-idx="${idx}" title="移除">✕</button>
          </div>`;
      })
      .join("");
    list.querySelectorAll(".file-chip-del").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.pickedFiles.splice(Number(btn.dataset.idx), 1);
        renderPickedFiles();
        updateRoutePreview();
      });
    });
    updateRoutePreview();
  }

  async function updateRoutePreview() {
    const bar = $("routePreviewBar");
    if (!state.pickedFiles.length) {
      bar.classList.add("hidden");
      return;
    }
    const sel = [...state.selectedAccounts];
    try {
      const res = await api("/api/a2t/plan-route", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          files: state.pickedFiles,
          mode: state.mode,
          free_strategy: $("selFreeStrategy").value,
          pro_gpu: $("selProGpu").value,
          asr_engine: $("selAsrEngine").value,
          selected_accounts: sel,
        }),
      });
      const r = res.route || {};
      const est = r.estimated_sec ? `预计约 ${fmtDur(r.estimated_sec)}` : "";
      bar.textContent = `${r.reason || ""} ${est ? "· " + est : ""}`;
      bar.classList.remove("hidden");
    } catch (_) {
      bar.classList.add("hidden");
    }
  }

  function statusBadgeClass(st) {
    if (st === "completed") return "pill pill-ok";
    if (st === "waiting_gpu") return "pill pill-wait";
    if (st === "failed" || st === "cancelled") return "pill pill-err";
    if (["queued", "preparing", "provisioning", "uploading", "transcribing", "downloading"].includes(st)) {
      return "pill pill-run";
    }
    return "pill pill-muted";
  }

  function statusZh(st) {
    const map = {
      queued: "排队中",
      preparing: "准备中",
      provisioning: "分配算力",
      waiting_gpu: "排队等卡",
      uploading: "上传中",
      transcribing: "转写中",
      downloading: "拉取文稿",
      completed: "已完成",
      failed: "失败",
      cancelled: "已取消",
    };
    return map[st] || st || "空闲";
  }

  function renderJobsHistory() {
    const box = $("jobsHistoryList");
    $("jobsCountHint").textContent = `${state.jobs.length} 条`;
    if (!state.jobs.length) {
      box.innerHTML = `<div class="hint">暂无转写任务</div>`;
      return;
    }
    box.innerHTML = state.jobs
      .map((j) => {
        const active = j.job_id === state.activeJobId ? "active" : "";
        const title = (j.files && j.files.length)
          ? (j.files.length === 1 ? j.files[0].name : `${j.files[0].name} 等 ${j.files.length} 个文件`)
          : j.job_id;
        const isTerminal = ["completed", "failed", "cancelled"].includes(j.status);
        return `
          <div class="job-row ${active}" data-jid="${escapeHtml(j.job_id)}">
            <div class="job-row-top">
              <span class="file-chip-name" title="${escapeHtml(title)}">${escapeHtml(title)}</span>
              <span class="job-row-right">
                <span class="${statusBadgeClass(j.status)}">${statusZh(j.status)}</span>
                ${isTerminal ? `<button type="button" class="job-del-btn" data-jid="${escapeHtml(j.job_id)}" title="删除该历史任务">✕</button>` : ""}
              </span>
            </div>
            <div class="job-row-sub">
              <span>${escapeHtml(j.mode === "pro" ? "Pro" : "Free")} · ${escapeHtml(j.primary_gpu || "CPU")}</span>
              <span>${j.status === "waiting_gpu" ? `第${j.wait_attempt || 1}次问卡` : `${Math.round(Number(j.progress_pct || 0))}%`}</span>
            </div>
            ${j.status === "failed" && j.error ? `<div class="job-row-err" title="${escapeHtml(j.error)}">原因: ${escapeHtml(j.error)}</div>` : ""}
          </div>`;
      })
      .join("");
    box.querySelectorAll(".job-row").forEach((row) => {
      row.addEventListener("click", () => selectJob(row.dataset.jid));
    });
    box.querySelectorAll(".job-del-btn").forEach((btn) => {
      btn.addEventListener("click", async (e) => {
        e.stopPropagation();
        const jid = btn.dataset.jid || "";
        if (!jid) return;
        const confirmed = await showConfirm({
          title: "删除历史任务",
          message: "确定删除这条历史任务记录及本地输出文稿吗？",
          okText: "确认删除",
          okClass: "btn btn-danger",
        });
        if (!confirmed) return;
        try {
          await api(`/api/a2t/jobs/${encodeURIComponent(jid)}`, { method: "DELETE" });
          if (state.activeJobId === jid) {
            state.activeJobId = "";
            state.activeJob = null;
            state.reviewItems = [];
            renderActiveJobMonitor();
            renderReviewWorkspace();
          }
          toast("🗑️ 已删除历史任务");
          await pollJobs();
        } catch (err) {
          toast(`删除失败: ${err.message}`);
        }
      });
    });
  }

  function renderLogsIncremental(job) {
    const viewer = $("jobLogsPre");
    const logs = (job && Array.isArray(job.logs)) ? job.logs : [];
    const jid = job ? String(job.job_id || "") : "";

    if (!logs.length) {
      if (state.renderedLogCount !== 0 || state.renderedLogJobId !== jid) {
        viewer.replaceChildren();
        const d = document.createElement("div");
        d.className = "hint";
        d.textContent = "等待任务日志输出...";
        viewer.appendChild(d);
        state.renderedLogJobId = jid;
        state.renderedLogCount = 0;
        state.renderedLogPlain = state.logPlain;
      }
      return;
    }

    const sel = window.getSelection ? window.getSelection() : null;
    const hasSel = Boolean(sel && !sel.isCollapsed && sel.anchorNode && viewer.contains(sel.anchorNode));
    const nearBottom = (viewer.scrollHeight - viewer.scrollTop - viewer.clientHeight) <= 32;

    const fullReset = (jid !== state.renderedLogJobId) || (state.logPlain !== state.renderedLogPlain) || (logs.length < state.renderedLogCount);
    if (fullReset) {
      viewer.replaceChildren();
      state.renderedLogCount = 0;
      state.renderedLogJobId = jid;
      state.renderedLogPlain = state.logPlain;
    }

    if (logs.length > state.renderedLogCount) {
      const frag = document.createDocumentFragment();
      for (let i = state.renderedLogCount; i < logs.length; i++) {
        const div = document.createElement("div");
        div.className = "log-line";
        div.textContent = translateLog(logs[i]);
        frag.appendChild(div);
      }
      viewer.appendChild(frag);
      state.renderedLogCount = logs.length;
      if (!state.logScrollPaused && !hasSel && (nearBottom || fullReset)) {
        viewer.scrollTop = viewer.scrollHeight;
      }
    }
  }

  function renderActiveJobMonitor() {
    const job = state.activeJob;
    if (!job) {
      $("jobTitleText").textContent = "尚未选择任务";
      $("jobMetaText").textContent = "在左侧添加音视频并点击「开始云端转写」，或点击左侧历史任务查看结果。";
      $("jobStatusBadge").className = "pill pill-muted";
      $("jobStatusBadge").textContent = "空闲";
      $("jobProgressBar").style.width = "0%";
      $("jobStageText").textContent = "等待启动";
      $("jobEtaText").textContent = "--";
      $("btnRetryGpuNow").classList.add("hidden");
      $("btnFallbackCpu").classList.add("hidden");
      $("btnCancelJob").classList.add("hidden");
      $("btnOpenOutputDir").classList.add("hidden");
      $("conflict412Banner").classList.add("hidden");
      renderLogsIncremental(null);
      return;
    }

    const files = job.files || [];
    const title = files.length === 1 ? files[0].name : `${files[0]?.name || job.job_id}（共 ${files.length} 个文件）`;
    $("jobTitleText").textContent = title;
    const accs = (job.assigned_accounts || []).join(", ");
    $("jobMetaText").textContent = `模式: ${job.mode === "pro" ? "Pro" : "Free"} | 策略: ${job.primary_gpu || "CPU"} | 账号: ${accs} | 说话人分离: ${job.use_spk ? "开" : "关"} | 热词: ${job.hotwords_count || 0}`;
    $("jobStatusBadge").className = statusBadgeClass(job.status);
    $("jobStatusBadge").textContent = statusZh(job.status);
    $("jobProgressBar").style.width = `${Math.min(100, Math.max(0, Number(job.progress_pct || 0)))}%`;
    $("jobStageText").textContent = job.stage_label || statusZh(job.status);
    $("jobEtaText").textContent = (job.eta_sec !== null && job.eta_sec !== undefined && job.status !== "completed")
      ? `预计剩余 ${fmtDur(job.eta_sec)}`
      : `${Math.round(Number(job.progress_pct || 0))}%`;

    const isRunning = !["completed", "failed", "cancelled"].includes(job.status);
    $("btnRetryGpuNow").classList.toggle("hidden", job.status !== "waiting_gpu");
    $("btnFallbackCpu").classList.toggle("hidden", !(job.status === "waiting_gpu" && job.mode === "free"));
    $("btnCancelJob").classList.toggle("hidden", !isRunning);
    $("btnOpenOutputDir").classList.toggle("hidden", job.status !== "completed");

    const c412 = job.conflict_412;
    if (c412 && c412.message) {
      $("conflict412Text").textContent = `⚠️ [${c412.account || "账号"}] ${c412.message}`;
      $("conflict412Banner").classList.remove("hidden");
    } else {
      $("conflict412Banner").classList.add("hidden");
    }
    renderLogsIncremental(job);
  }

  async function selectJob(jobId) {
    if (state.reviewDirty && jobId !== state.activeJobId) {
      const saved = await saveCurrentReview(true);
      if (!saved) {
        toast("当前审校修改保存失败，已取消切换任务", 4000);
        return;
      }
    }
    state.activeJobId = jobId;
    renderJobsHistory();
    try {
      const res = await api(`/api/a2t/jobs/${encodeURIComponent(jobId)}`);
      state.activeJob = res.job;
      renderActiveJobMonitor();
      if (state.activeJob && state.activeJob.status === "completed") {
        await loadReviewData(jobId);
      } else {
        state.reviewItems = [];
        renderReviewWorkspace();
      }
    } catch (e) {
      toast(e.message);
    }
  }

  async function loadReviewData(jobId) {
    try {
      const res = await api(`/api/a2t/jobs/${encodeURIComponent(jobId)}/result`);
      state.reviewItems = res.items || [];
      if (state.reviewItems.length && !state.reviewItems.some((it) => it.file_key === state.reviewFileKey)) {
        state.reviewFileKey = state.reviewItems[0].file_key;
      }
      syncActiveReviewItemState();
      renderReviewWorkspace();
    } catch (_) {
      state.reviewItems = [];
      renderReviewWorkspace();
    }
  }

  function currentReviewItem() {
    return state.reviewItems.find((it) => it.file_key === state.reviewFileKey) || state.reviewItems[0] || null;
  }

  function syncActiveReviewItemState() {
    const it = currentReviewItem();
    if (!it) {
      state.reviewSpeakerMap = {};
      state.reviewTextOverrides = {};
      setReviewDirty(false);
      return;
    }
    state.reviewSpeakerMap = Object.assign({}, it.speaker_map || {});
    state.reviewTextOverrides = Object.assign({}, it.text_overrides || {});
    setReviewDirty(false);
  }

  async function saveCurrentReview(silent = false) {
    const item = currentReviewItem();
    if (!item || !state.activeJobId) return false;
    try {
      await api(`/api/a2t/jobs/${encodeURIComponent(state.activeJobId)}/review`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          file_key: item.file_key,
          speaker_map: state.reviewSpeakerMap,
          text_overrides: state.reviewTextOverrides,
        }),
      });
      item.speaker_map = Object.assign({}, state.reviewSpeakerMap);
      item.text_overrides = Object.assign({}, state.reviewTextOverrides);
      setReviewDirty(false);
      if (!silent) toast("💾 审校修改已保存并同步刷新本地 TXT/SRT！");
      return true;
    } catch (e) {
      toast(`保存审校失败: ${e.message}`, 4000);
      return false;
    }
  }

  function renderReviewWorkspace() {
    const empty = $("reviewEmptyState");
    const ws = $("reviewWorkspace");
    const item = currentReviewItem();
    if (!item) {
      empty.classList.remove("hidden");
      ws.classList.add("hidden");
      return;
    }
    empty.classList.add("hidden");
    ws.classList.remove("hidden");

    // File tabs
    const tabs = $("reviewFileTabs");
    tabs.innerHTML = state.reviewItems
      .map((it) => `<button class="file-tab ${it.file_key === item.file_key ? "active" : ""}" data-key="${escapeHtml(it.file_key)}">${escapeHtml(it.title)}</button>`)
      .join("");
    tabs.querySelectorAll(".file-tab").forEach((btn) => {
      btn.addEventListener("click", async () => {
        if (btn.dataset.key === state.reviewFileKey) return;
        if (state.reviewDirty) {
          const saved = await saveCurrentReview(true);
          if (!saved) return;
        }
        state.reviewFileKey = btn.dataset.key;
        syncActiveReviewItemState();
        renderReviewWorkspace();
      });
    });

    // Media player
    const mediaBox = $("mediaContainer");
    if (item.has_media && item.media_url) {
      const tag = item.is_video ? "video" : "audio";
      mediaBox.innerHTML = `<${tag} id="reviewMediaEl" controls preload="metadata" src="${escapeHtml(item.media_url)}"></${tag}>`;
      const mediaEl = $("reviewMediaEl");
      mediaEl.playbackRate = Number($("selPlaybackRate").value || 1);
      mediaEl.addEventListener("timeupdate", () => highlightPlayingSegment(mediaEl.currentTime * 1000));
    } else {
      mediaBox.innerHTML = `<div class="hint">原始音视频路径不可用，仍可审校文稿与导出。</div>`;
    }

    // Speaker rename bar
    const spkBar = $("speakerRenameBar");
    const spkWrap = $("speakerInputsWrap");
    if (item.speakers && item.speakers.length) {
      spkBar.classList.remove("hidden");
      spkWrap.innerHTML = item.speakers
        .map((spk) => {
          const val = state.reviewSpeakerMap[spk] || "";
          return `
            <div class="spk-edit-chip">
              <span class="hint">${escapeHtml(spk)} →</span>
              <input class="input spk-rename-inp" data-spk="${escapeHtml(spk)}" value="${escapeHtml(val)}" placeholder="输入真实姓名" />
            </div>`;
        })
        .join("");
      spkWrap.querySelectorAll(".spk-rename-inp").forEach((inp) => {
        inp.addEventListener("input", () => {
          const raw = inp.dataset.spk;
          const v = inp.value.trim();
          if (v) state.reviewSpeakerMap[raw] = v;
          else delete state.reviewSpeakerMap[raw];
          setReviewDirty(true);
          renderSegmentsList();
        });
      });
    } else {
      spkBar.classList.add("hidden");
    }

    renderSegmentsList();
  }

  function renderSegmentsList() {
    const item = currentReviewItem();
    const box = $("segmentsContainer");
    if (!item) return;
    const kw = ($("inpSearchTranscript").value || "").trim().toLowerCase();
    const segs = item.segments || [];
    if (!segs.length) {
      box.innerHTML = `<div class="card"><div class="seg-text">${escapeHtml(item.full_text || "（无识别内容）")}</div></div>`;
      return;
    }

    const html = [];
    for (let i = 0; i < segs.length; i++) {
      const s = segs[i];
      const rawSpk = String(s.speaker || "");
      const dispSpk = state.reviewSpeakerMap[rawSpk] || rawSpk || "—";
      const txt = (state.reviewTextOverrides[String(i)] !== undefined) ? state.reviewTextOverrides[String(i)] : String(s.text || "");
      if (kw && !txt.toLowerCase().includes(kw) && !dispSpk.toLowerCase().includes(kw)) continue;
      html.push(`
        <div class="seg-card" data-idx="${i}" data-start="${Number(s.start_ms || 0)}" data-end="${Number(s.end_ms || 0)}">
          <button class="seg-ts" data-ms="${Number(s.start_ms || 0)}" title="点击跳转播放">${fmtMs(s.start_ms)}</button>
          <div class="seg-spk" title="${escapeHtml(dispSpk)}">${escapeHtml(dispSpk)}</div>
          <div class="seg-text" contenteditable="true" data-idx="${i}">${escapeHtml(txt)}</div>
        </div>`);
    }
    box.innerHTML = html.join("") || `<div class="hint">没有匹配「${escapeHtml(kw)}」的片段</div>`;

    box.querySelectorAll(".seg-ts").forEach((btn) => {
      btn.addEventListener("click", () => {
        const mediaEl = $("reviewMediaEl");
        if (!mediaEl) return;
        mediaEl.currentTime = Number(btn.dataset.ms || 0) / 1000.0;
        mediaEl.play().catch(() => {});
      });
    });

    box.querySelectorAll(".seg-text").forEach((el) => {
      el.addEventListener("input", () => {
        state.reviewTextOverrides[el.dataset.idx] = el.textContent || "";
        setReviewDirty(true);
      });
    });
  }

  function highlightPlayingSegment(currentMs) {
    const cards = document.querySelectorAll("#segmentsContainer .seg-card");
    cards.forEach((c) => {
      const st = Number(c.dataset.start || 0);
      const ed = Number(c.dataset.end || 0);
      c.classList.toggle("playing", currentMs >= st && currentMs <= Math.max(ed, st + 500));
    });
  }

  function switchView(view) {
    state.activeView = view;
    $("tabViewMonitor").classList.toggle("active", view === "monitor");
    $("tabViewReview").classList.toggle("active", view === "review");
    $("viewMonitor").classList.toggle("hidden", view !== "monitor");
    $("viewReview").classList.toggle("hidden", view !== "review");
  }

  async function refreshAccounts(forceRefresh = false) {
    try {
      const res = await api(`/api/accounts?refresh=${forceRefresh ? "true" : "false"}`);
      state.accounts = res.accounts || [];
      state.runtimes = res.runtimes || [];
      $("runtimeBadge").textContent = `活跃运行时: ${state.runtimes.length}`;
      $("runtimeBadge").className = state.runtimes.length ? "pill pill-run" : "pill pill-muted";
      renderAccounts();
      updateRoutePreview();
    } catch (e) {
      toast(`刷新账号失败: ${e.message}`);
    }
  }

  async function refreshHealthAndHotwords() {
    try {
      const [h, eng, hw] = await Promise.all([
        api("/api/health"),
        api("/api/a2t/engine"),
        api("/api/a2t/hotwords"),
      ]);
      const ok = Boolean(h.ok && eng.engine && eng.engine.ok);
      $("engineBadge").textContent = ok ? "FunASR 引擎就绪" : "引擎脚本缺失";
      $("engineBadge").className = ok ? "pill pill-ok" : "pill pill-err";
      if (eng.engine && eng.engine.colab_cli_outdated) {
        $("cliVerText").textContent = `google-colab-cli ${eng.engine.colab_cli_version || ""}`;
        $("cliUpgradeBanner").classList.remove("hidden");
      } else {
        $("cliUpgradeBanner").classList.add("hidden");
      }
      if (h.buildStale || h.build_stale || h.needs_restart) {
        $("restartBanner").classList.remove("hidden");
      }
      $("hotwordsBadge").textContent = String(hw.count || 0);
      $("txtHotwords").value = hw.raw || "";
      updateDisconnectBanner("health", true);
    } catch (_) {
      updateDisconnectBanner("health", false);
    }
  }

  async function loadConfig(force = false) {
    if (!force && state.formDirty) return;
    try {
      const res = await api("/api/config");
      if (!force && state.formDirty) return;
      const c = res.config || {};
      state.config = c;
      if (c.free_hardware_strategy) $("selFreeStrategy").value = c.free_hardware_strategy;
      if (c.pro_gpu) $("selProGpu").value = c.pro_gpu;
      if (c.asr_engine && $("selAsrEngine")) $("selAsrEngine").value = c.asr_engine;
      if (c.pro_auto_stop !== undefined) $("chkProAutoStop").checked = Boolean(c.pro_auto_stop);
      if (c.keep_free_warm !== undefined) $("chkKeepFreeWarm").checked = Boolean(c.keep_free_warm);
      if (c.parallel_accounts !== undefined) $("chkParallelAccounts").checked = Boolean(c.parallel_accounts);
      if (c.use_spk !== undefined) $("chkUseSpk").checked = Boolean(c.use_spk);
      if (c.wait_gpu_enabled !== undefined) $("chkWaitGpuEnabled").checked = Boolean(c.wait_gpu_enabled);
      if (c.wait_gpu_max_minutes !== undefined) $("inpWaitGpuMaxMin").value = String(c.wait_gpu_max_minutes);
      updateFreeCpuMaxLabel(c.free_cpu_max_minutes);
      applyModeUI(c.preferred_mode || "free", false);
    } catch (_) {}
  }

  async function pollJobs() {
    try {
      const res = await api("/api/a2t/jobs?limit=50");
      state.jobs = res.jobs || [];
      renderJobsHistory();
      if (state.activeJobId) {
        const found = state.jobs.find((j) => j.job_id === state.activeJobId);
        if (found) {
          const prevStatus = state.activeJob ? state.activeJob.status : "";
          state.activeJob = found;
          renderActiveJobMonitor();
          if (prevStatus !== "completed" && found.status === "completed") {
            await loadReviewData(found.job_id);
            toast("✅ 转写完成！可点击「交互式成品审校台」查看与导出。");
          }
        }
      } else if (state.jobs.length) {
        await selectJob(state.jobs[0].job_id);
      }
      updateDisconnectBanner("poll", true);
    } catch (_) {
      updateDisconnectBanner("poll", false);
    }
  }

  async function submitJob(forceParallel = false) {
    if (state.submittingJob) return;
    if (!state.pickedFiles.length) {
      toast("请先选择至少一个音视频文件或 .zip 压缩包。");
      return;
    }
    const selAccs = [...state.selectedAccounts].filter((name) => {
      const acc = state.accounts.find((a) => a.account === name);
      return acc && String(acc.tier || "free").toLowerCase() === state.mode;
    });
    if (!selAccs.length) {
      toast(`请至少勾选一个 ${state.mode === "pro" ? "Pro" : "Free"} 账号。`);
      return;
    }

    const payload = {
      files: state.pickedFiles,
      mode: state.mode,
      free_strategy: $("selFreeStrategy").value,
      pro_gpu: $("selProGpu").value,
      asr_engine: $("selAsrEngine").value,
      selected_accounts: selAccs,
      use_spk: $("chkUseSpk").checked,
      pro_auto_stop: $("chkProAutoStop").checked,
      keep_free_warm: $("chkKeepFreeWarm").checked,
      parallel_accounts: $("chkParallelAccounts").checked,
      wait_gpu_enabled: $("chkWaitGpuEnabled").checked,
      wait_gpu_max_minutes: Math.max(1, Number($("inpWaitGpuMaxMin").value || 30)),
      force_parallel: forceParallel,
    };

    state.submittingJob = true;
    const startBtn = $("btnStartJob");
    const origLabel = startBtn ? startBtn.textContent : "";
    if (startBtn) {
      startBtn.disabled = true;
      startBtn.textContent = "⏳ 正在提交任务...";
    }
    try {
      const res = await api("/api/a2t/jobs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      state.activeJobId = res.job.job_id;
      state.activeJob = res.job;
      state.formDirty = false;
      switchView("monitor");
      renderActiveJobMonitor();
      await pollJobs();
      toast("🚀 转写任务已启动！");
    } catch (e) {
      if (e.status === 409 && !forceParallel && !String(e.message).includes("占用账号")) {
        $("conflictMsgText").textContent = e.message;
        $("modalConflict").classList.remove("hidden");
        $("btnConflictCancel").focus();
      } else {
        toast(e.message, 4500);
      }
    } finally {
      state.submittingJob = false;
      if (startBtn) {
        startBtn.disabled = false;
        startBtn.textContent = origLabel || "🚀 开始云端转写";
      }
    }
  }

  function bindEvents() {
    // Dirty-form guard: mark form dirty on any user edit in sidebar so background polling never overwrites it
    const sidebarEl = document.querySelector(".sidebar");
    sidebarEl?.addEventListener("input", () => { state.formDirty = true; });
    sidebarEl?.addEventListener("change", () => { state.formDirty = true; });

    $("tabModeFree").addEventListener("click", () => { state.formDirty = true; applyModeUI("free", true); });
    $("tabModePro").addEventListener("click", () => { state.formDirty = true; applyModeUI("pro", true); });
    $("selFreeStrategy").addEventListener("change", () => {
      saveConfigPatch({ free_hardware_strategy: $("selFreeStrategy").value });
      syncPresetHighlight();
      syncLinkedControls();
      updateRoutePreview();
    });
    $("selProGpu").addEventListener("change", () => {
      saveConfigPatch({ pro_gpu: $("selProGpu").value });
      updateRoutePreview();
    });
    $("selAsrEngine").addEventListener("change", () => {
      saveConfigPatch({ asr_engine: $("selAsrEngine").value });
      syncLinkedControls();
      updateRoutePreview();
    });
    $("chkProAutoStop").addEventListener("change", () => saveConfigPatch({ pro_auto_stop: $("chkProAutoStop").checked }));
    $("chkKeepFreeWarm").addEventListener("change", () => saveConfigPatch({ keep_free_warm: $("chkKeepFreeWarm").checked }));
    $("chkParallelAccounts").addEventListener("change", () => saveConfigPatch({ parallel_accounts: $("chkParallelAccounts").checked }));
    $("chkUseSpk").addEventListener("change", () => {
      saveConfigPatch({ use_spk: $("chkUseSpk").checked });
      syncPresetHighlight();
    });
    $("chkWaitGpuEnabled").addEventListener("change", () => saveConfigPatch({ wait_gpu_enabled: $("chkWaitGpuEnabled").checked }));
    $("inpWaitGpuMaxMin").addEventListener("change", () => {
      const v = Math.max(1, Math.min(120, Number($("inpWaitGpuMaxMin").value || 30)));
      $("inpWaitGpuMaxMin").value = String(v);
      saveConfigPatch({ wait_gpu_max_minutes: v });
    });
    $("btnDismissCliBanner").addEventListener("click", () => $("cliUpgradeBanner").classList.add("hidden"));
    $("btnFallbackCpu").addEventListener("click", async () => {
      if (!state.activeJobId) return;
      try {
        await api(`/api/a2t/jobs/${encodeURIComponent(state.activeJobId)}/fallback-cpu`, { method: "POST" });
        toast("⚡ 已发送切换指令，正在立即改用免费 CPU！");
        await pollJobs();
      } catch (e) { toast(e.message); }
    });

    // File picking & drag-drop
    $("btnPickFiles").addEventListener("click", async () => {
      try {
        const res = await api("/api/a2t/pick-files", { method: "POST" });
        if (res.ok && Array.isArray(res.files) && res.files.length) {
          state.pickedFiles.push(...res.files);
          renderPickedFiles();
        }
      } catch (e) {
        $("fileInputHidden").click();
      }
    });

    function uploadFilesWithProgress(fileList) {
      return new Promise((resolve, reject) => {
        const fd = new FormData();
        for (const f of fileList) fd.append("files", f);
        const box = $("uploadProgressBox");
        const fill = $("uploadProgressFill");
        const txt = $("uploadProgressText");
        if (box && fill && txt) {
          fill.style.width = "0%";
          txt.textContent = "上传中 0%...";
          box.classList.remove("hidden");
        }
        const xhr = new XMLHttpRequest();
        xhr.open("POST", "/api/a2t/upload");
        xhr.upload.addEventListener("progress", (ev) => {
          if (!ev.lengthComputable || !fill || !txt) return;
          const pct = Math.min(100, Math.round((ev.loaded / ev.total) * 100));
          fill.style.width = `${pct}%`;
          txt.textContent = pct >= 100 ? "上传完成，正在探测音视频时长..." : `上传中 ${pct}%`;
        });
        xhr.addEventListener("load", () => {
          if (box) box.classList.add("hidden");
          let data = null;
          try { data = JSON.parse(xhr.responseText || "{}"); } catch (_) { data = null; }
          if (xhr.status >= 200 && xhr.status < 300) {
            resolve(data || {});
          } else {
            reject(new Error((data && (data.detail || data.error)) || `上传失败 (${xhr.status})`));
          }
        });
        xhr.addEventListener("error", () => {
          if (box) box.classList.add("hidden");
          reject(new Error("上传网络异常，请检查本地服务状态"));
        });
        xhr.send(fd);
      });
    }

    const dz = $("dropZone");
    dz.addEventListener("click", () => $("btnPickFiles").click());
    dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
    dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
    dz.addEventListener("drop", async (e) => {
      e.preventDefault();
      dz.classList.remove("dragover");
      if (!e.dataTransfer || !e.dataTransfer.files.length) return;
      toast("正在上传拖拽文件并探测时长...");
      try {
        const res = await uploadFilesWithProgress(e.dataTransfer.files);
        if (res.files) {
          state.pickedFiles.push(...res.files);
          renderPickedFiles();
          toast(`已添加 ${res.files.length} 个文件`);
        }
      } catch (err) {
        toast(err.message, 4000);
      }
    });

    $("fileInputHidden").addEventListener("change", async (e) => {
      const files = e.target.files;
      if (!files || !files.length) return;
      try {
        const res = await uploadFilesWithProgress(files);
        if (res.files) {
          state.pickedFiles.push(...res.files);
          renderPickedFiles();
          toast(`已添加 ${res.files.length} 个文件`);
        }
      } catch (err) {
        toast(err.message, 4000);
      }
      e.target.value = "";
    });

    $("btnStartJob").addEventListener("click", () => submitJob(false));
    $("btnRefreshAccounts").addEventListener("click", () => refreshAccounts(true));
    $("btnStopAllRuntimes").addEventListener("click", async () => {
      const activeJobsCount = state.jobs.filter((j) => !["completed", "failed", "cancelled"].includes(j.status)).length;
      const runtimeCount = state.runtimes.length;
      const confirmed = await showConfirm({
        title: "释放全部云端运行时",
        message: `当前共有 ${runtimeCount} 个活跃运行时、${activeJobsCount} 个进行中的任务。确认立即释放全部运行时并中止在途任务吗？`,
        okText: "确认释放全部",
        okClass: "btn btn-danger",
      });
      if (!confirmed) return;
      try {
        await api("/api/runtimes/stop-all", { method: "POST" });
        toast("🛑 已请求释放全部云端运行时。");
        await refreshAccounts(true);
      } catch (e) {
        toast(e.message, 4000);
      }
    });

    $("btnRetryConnect").addEventListener("click", async () => {
      await Promise.all([refreshHealthAndHotwords(), pollJobs(), refreshAccounts(false)]);
    });

    $("tabViewMonitor").addEventListener("click", () => switchView("monitor"));
    $("tabViewReview").addEventListener("click", () => switchView("review"));

    $("btnCancelJob").addEventListener("click", async () => {
      if (!state.activeJobId) return;
      try {
        await api(`/api/a2t/jobs/${encodeURIComponent(state.activeJobId)}/cancel`, { method: "POST" });
        toast("已发送中止指令");
        await pollJobs();
      } catch (e) { toast(e.message); }
    });

    $("btnOpenOutputDir").addEventListener("click", async () => {
      if (!state.activeJobId) return;
      try {
        await api(`/api/a2t/jobs/${encodeURIComponent(state.activeJobId)}/open-output`, { method: "POST" });
      } catch (e) { toast(e.message); }
    });

    $("btnDismissRestartBanner").addEventListener("click", () => {
      $("restartBanner").classList.add("hidden");
    });

    // 3 scenario presets ("傻瓜最优预设")
    function applyScenarioPreset(presetKey) {
      state.formDirty = true;
      if (presetKey === "meeting") {
        $("chkUseSpk").checked = true;
        $("selFreeStrategy").value = "auto";
        applyModeUI("free", false);
        saveConfigPatch({ use_spk: true, free_hardware_strategy: "auto", preferred_mode: "free" });
      } else if (presetKey === "solo") {
        $("chkUseSpk").checked = false;
        $("selFreeStrategy").value = "auto";
        applyModeUI("free", false);
        saveConfigPatch({ use_spk: false, free_hardware_strategy: "auto", preferred_mode: "free" });
      } else if (presetKey === "cpu_only") {
        $("selFreeStrategy").value = "cpu";
        applyModeUI("free", false);
        saveConfigPatch({ free_hardware_strategy: "cpu", preferred_mode: "free" });
      }
    }
    document.querySelectorAll("#presetGrid .preset-card").forEach((card) => {
      card.addEventListener("click", () => applyScenarioPreset(card.dataset.preset));
    });

    $("btnRetryGpuNow").addEventListener("click", async () => {
      if (!state.activeJobId) return;
      try {
        await api(`/api/a2t/jobs/${encodeURIComponent(state.activeJobId)}/retry-now`, { method: "POST" });
        toast("⚡ 已立即触发新一轮算力询问...");
        await pollJobs();
      } catch (e) { toast(e.message); }
    });

    $("btnOpenColab412").addEventListener("click", async () => {
      try {
        await api("/api/system/open-url", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ url: "https://colab.research.google.com/" }),
        });
      } catch (_) {
        window.open("https://colab.research.google.com/", "_blank");
      }
    });
    $("btnReleaseAll412").addEventListener("click", () => $("btnStopAllRuntimes").click());

    $("btnCopyOAuthUrl").addEventListener("click", async () => {
      const href = $("oauthUrlAnchor").href || "";
      if (!href || href === "#") return;
      try {
        await navigator.clipboard.writeText(href);
        toast("📋 已复制 OAuth 授权链接到剪贴板");
      } catch (_) {
        toast("复制失败，请手动选中链接复制");
      }
    });

    // Log controls
    $("chkLogPlain").addEventListener("change", () => {
      state.logPlain = $("chkLogPlain").checked;
      renderLogsIncremental(state.activeJob);
    });
    $("btnPauseScroll").addEventListener("click", () => {
      state.logScrollPaused = !state.logScrollPaused;
      $("btnPauseScroll").textContent = state.logScrollPaused ? "▶️ 恢复滚底" : "⏸️ 暂停滚底";
    });
    $("btnCopyLogs").addEventListener("click", async () => {
      const logs = (state.activeJob && state.activeJob.logs) ? state.activeJob.logs.map(translateLog).join("\n") : "";
      if (!logs) return toast("当前暂无日志可复制");
      try {
        await navigator.clipboard.writeText(logs);
        toast("📋 已复制全部日志到剪贴板");
      } catch (_) {
        toast("复制失败，请手动选中复制");
      }
    });

    // Review controls
    $("selPlaybackRate").addEventListener("change", () => {
      const el = $("reviewMediaEl");
      if (el) el.playbackRate = Number($("selPlaybackRate").value || 1);
    });
    $("inpSearchTranscript").addEventListener("input", renderSegmentsList);

    $("btnSaveReview").addEventListener("click", () => saveCurrentReview(false));

    document.querySelectorAll(".btn-export").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const item = currentReviewItem();
        if (!item || !state.activeJobId) return;
        if (state.reviewDirty) {
          const saved = await saveCurrentReview(true);
          if (!saved) return;
        }
        const url = `/api/a2t/jobs/${encodeURIComponent(state.activeJobId)}/export?file_key=${encodeURIComponent(item.file_key)}&fmt=${encodeURIComponent(btn.dataset.fmt)}`;
        window.open(url, "_blank");
      });
    });

    // Hotwords modal
    $("btnOpenHotwords").addEventListener("click", () => $("modalHotwords").classList.remove("hidden"));
    $("btnSaveHotwords").addEventListener("click", async () => {
      try {
        const res = await api("/api/a2t/hotwords", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ raw: $("txtHotwords").value }),
        });
        $("hotwordsBadge").textContent = String(res.count || 0);
        $("modalHotwords").classList.add("hidden");
        toast(`✅ 热词本已保存（共 ${res.count} 条有效热词）`);
      } catch (e) { toast(e.message); }
    });

    // Bind Google Account modal
    $("btnBindAccount").addEventListener("click", () => {
      $("oauthStatusMsg").textContent = "";
      $("inpOAuthCode").value = "";
      $("modalBindAccount").classList.remove("hidden");
    });
    $("btnStartOAuth").addEventListener("click", async () => {
      $("oauthStatusMsg").textContent = "正在生成 OAuth 授权链接...";
      try {
        const res = await api("/api/accounts/login/start", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ account_hint: $("inpAccountHint").value.trim(), open_browser: true }),
        });
        const data = (res && res.data) || res || {};
        state.loginFlowId = data.flow_id || "";
        if (data.auth_url) {
          $("oauthUrlAnchor").href = data.auth_url;
          $("oauthUrlAnchor").textContent = data.auth_url;
          $("oauthLinkBox").classList.remove("hidden");
        }
        $("oauthStatusMsg").textContent = "请在浏览器中完成授权，然后粘贴 Authorization Code 点击「完成绑定」。";
      } catch (e) {
        $("oauthStatusMsg").textContent = `启动授权失败: ${e.message}`;
      }
    });
    $("btnFinishOAuth").addEventListener("click", async () => {
      const code = $("inpOAuthCode").value.trim();
      if (!state.loginFlowId || !code) return toast("请先点击打开浏览器授权并粘贴授权码");
      $("oauthStatusMsg").textContent = "正在校验授权码并保存账号...";
      try {
        await api("/api/accounts/login/finish", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ flow_id: state.loginFlowId, code }),
        });
        $("modalBindAccount").classList.add("hidden");
        toast("✅ Google 账号绑定成功！");
        await refreshAccounts(true);
      } catch (e) {
        $("oauthStatusMsg").textContent = `绑定失败: ${e.message}`;
      }
    });

    // Conflict guard modal
    $("btnConflictCancel").addEventListener("click", () => {
      $("modalConflict").classList.add("hidden");
    });
    $("btnConflictProceed").addEventListener("click", () => {
      $("modalConflict").classList.add("hidden");
      submitJob(true);
    });

    // Confirm modal
    $("btnConfirmCancel").addEventListener("click", () => closeConfirm(false));
    $("btnConfirmOk").addEventListener("click", () => closeConfirm(true));

    document.querySelectorAll(".modal-close").forEach((btn) => {
      btn.addEventListener("click", () => $(btn.dataset.close).classList.add("hidden"));
    });

    // Backdrop click to close any modal
    document.querySelectorAll(".modal").forEach((modal) => {
      modal.addEventListener("click", (e) => {
        if (e.target !== modal) return;
        if (modal.id === "modalConfirm") closeConfirm(false);
        else modal.classList.add("hidden");
      });
    });

    // Escape key closes topmost visible modal
    document.addEventListener("keydown", (e) => {
      if (e.key !== "Escape") return;
      if (!$("modalConfirm").classList.contains("hidden")) {
        closeConfirm(false);
      } else if (!$("modalConflict").classList.contains("hidden")) {
        $("modalConflict").classList.add("hidden");
      } else if (!$("modalBindAccount").classList.contains("hidden")) {
        $("modalBindAccount").classList.add("hidden");
      } else if (!$("modalHotwords").classList.contains("hidden")) {
        $("modalHotwords").classList.add("hidden");
      }
    });

    // Warn before unloading tab with unsaved review edits
    window.addEventListener("beforeunload", (e) => {
      if (!state.reviewDirty) return;
      e.preventDefault();
      e.returnValue = "";
    });
  }

  async function init() {
    bindEvents();
    await loadConfig(true);
    await Promise.all([refreshHealthAndHotwords(), refreshAccounts(false), pollJobs()]);
    setInterval(pollJobs, 3000);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
