/* moonbit-corpus interactive benchmark dashboard (zero build deps, works via https:// & file://) */

const FALLBACK_DATA = {
  meta: {
    project: "moonbit-corpus",
    version: "v1.0",
    updated_at: "2026-12-06",
    hardware: "NVIDIA L4 24GB (Ada sm_89 · Native BF16 + Liger-Kernel + vLLM)",
    holdout_total: 736,
    holdout_splits: { humaneval: 154, mbpp: 355, mceval_hard: 227 },
    hyperparams: {
      precision: "Native BF16 + Liger-Kernel",
      max_seq_length: 4096,
      lora_r: 16,
      lora_alpha: 32,
      cpt_steps: 120,
      cpt_tokens_fed: "3.93M / 47.63M (8.2% of 1 epoch)",
      sft_steps: 200,
      sft_epoch_fed: "0.44 epoch (1,600 / 3,607 samples)",
      rlvr_steps: 24,
      rlvr_group_size: 2,
      rlvr_max_completion: 768,
      eval_max_new_tokens: 512,
      eval_decoding: "Greedy @1 (Zero compiler feedback)",
    },
  },
  corpus: {
    total_harvested_modules: 4106,
    community_repos_added: 339,
    permissive_entered: 3320,
    total_cpt_tokens_m: 47.63,
    configs: [
      {
        id: "cpt_permissive",
        rows: 2037,
        metric_label_zh: "47.63M tokens · 849 仓库簇",
        metric_label_en: "47.63M tokens · 849 repo clusters",
        detail_zh: "767 tier1_verified + 1,270 tier2_migrated；单簇占比上限 1.11% (≤8%)；含 AST 对齐 FIM 区间",
        detail_en: "767 tier1_verified + 1,270 tier2_migrated; max single-cluster share 1.11% (≤8%); AST-aligned FIM spans",
        license: "Permissive Only",
        share_pct: 100,
      },
      {
        id: "sft_permissive",
        rows: 3607,
        metric_label_zh: "3,607 条指令样本 · 100% 零警告编译",
        metric_label_en: "3,607 instruction pairs · 100% --deny-warn",
        detail_zh: "3,213 docstring_to_code + 394 compiler_repair；全部通过 moon check --deny-warn 校验",
        detail_en: "3,213 docstring_to_code + 394 compiler_repair; 100% verified under moon check --deny-warn",
        license: "Permissive Only (0% ShareAlike)",
        share_pct: 72,
      },
      {
        id: "rl_verifiable",
        rows: 275,
        metric_label_zh: "252 train + 23 val · 64 独占簇",
        metric_label_en: "252 train + 23 val · 64 exclusive clusters",
        detail_zh: "零权限 Wasm 沙箱验证；正/负双探针校验 (ref_score=1.0, cheat_score=0.0)",
        detail_en: "Zero-privilege Wasm sandbox; positive/negative probe verified (ref_score=1.0, cheat_score=0.0)",
        license: "Permissive (RL-Exclusive)",
        share_pct: 34,
      },
      {
        id: "cpt_docs_cc_by_sa",
        rows: 23,
        metric_label_zh: "23 篇官方文档 · 物理隔离",
        metric_label_en: "23 official docs · physically isolated",
        detail_zh: "经 git log --follow 与 git blame 逐行版权溯源的 moonbit-docs 1.0 官方文档，独立封装不混入宽容许可分片",
        detail_en: "Line-level git blame provenance-verified official moonbit-docs, isolated from permissive configs",
        license: "CC-BY-SA-4.0 (Isolated)",
        share_pct: 16,
      },
    ],
    qa_gates: [
      { key: "holdout_leaks", value: "0 / 736", label_zh: "保留评测集泄露数", label_en: "Holdout Benchmark Leaks", passed: true },
      { key: "exact_dupes", value: "0", label_zh: "跨文件 SHA-256 精确重复", label_en: "Exact SHA-256 Duplicates", passed: true },
      { key: "cluster_overlap", value: "∅ (0)", label_zh: "(CPT ∪ SFT) ∩ RL 簇重叠", label_en: "(CPT ∪ SFT) ∩ RL Cluster Overlap", passed: true },
      { key: "max_cluster_share", value: "1.11%", label_zh: "单仓库簇最高 Token 占比 (阈值 ≤8%)", label_en: "Max Single-Cluster Share (Cap ≤8%)", passed: true },
      { key: "reward_seam", value: "1.0 / 0.0", label_zh: "RLVR 奖励探针 (真解=1.0 / 作弊桩=0.0)", label_en: "RLVR Seam Check (Ref=1.0 / Cheat=0.0)", passed: true },
      { key: "static_qa", value: "PASS", label_zh: "五层静态门禁 Violations = []", label_en: "5-Layer Static QA Violations = []", passed: true },
    ],
  },
  models: [
    {
      id: "seed-coder-8b",
      name: "ByteDance-Seed/Seed-Coder-8B-Base",
      short_name: "Seed-Coder-8B",
      family: "Seed-Coder",
      params: "8B",
      tasks: 736,
      status: "running",
      status_note_zh: "阶段 4 +RLVR (GRPO) 正在 Colab L4 上运行中",
      status_note_en: "Stage 4 +RLVR (GRPO) currently running on Colab L4",
      accent: "#4285F4",
      stages: [
        {
          stage: "baseline",
          label: "Baseline",
          status: "done",
          val_ppl: 1.347,
          compile_at_1: 5.71,
          strict_compile_at_1: 4.35,
          pass_at_1: 3.26,
          solved: 24,
          compiled: 42,
          strict_compiled: 32,
          by_benchmark: { humaneval: { pass_at_1: 6.49 }, mbpp: { pass_at_1: 2.82 }, mceval_hard: { pass_at_1: 1.76 } },
        },
        {
          stage: "plus_cpt",
          label: "+CPT",
          status: "done",
          note_zh: "120 steps · 3.93M tok (8.2% epoch)",
          note_en: "120 steps · 3.93M tok (8.2% epoch)",
          val_ppl: 1.278,
          compile_at_1: 6.52,
          strict_compile_at_1: 1.09,
          pass_at_1: 4.35,
          solved: 32,
          compiled: 48,
          strict_compiled: 8,
          by_benchmark: null,
        },
        {
          stage: "plus_sft",
          label: "+SFT",
          status: "done",
          note_zh: "200 steps · 0.44 epoch",
          note_en: "200 steps · 0.44 epoch",
          val_ppl: 1.279,
          compile_at_1: 63.04,
          strict_compile_at_1: 60.19,
          pass_at_1: 39.95,
          solved: 294,
          compiled: 464,
          strict_compiled: 443,
          by_benchmark: {
            humaneval: { pass_at_1: 46.75, compile_at_1: 68.18, strict_compile_at_1: 66.23 },
            mbpp: { pass_at_1: 52.68, compile_at_1: 74.65, strict_compile_at_1: 73.24 },
            mceval_hard: { pass_at_1: 15.42, compile_at_1: 41.41, strict_compile_at_1: 35.68 },
          },
        },
        {
          stage: "plus_rlvr",
          label: "+RLVR",
          status: "running",
          note_zh: "GRPO 24 steps 运行中 · 结果待写入",
          note_en: "GRPO 24 steps running · Pending",
          val_ppl: null,
          compile_at_1: null,
          strict_compile_at_1: null,
          pass_at_1: null,
          solved: null,
          compiled: null,
          strict_compiled: null,
          by_benchmark: null,
        },
      ],
    },
    {
      id: "qwen25-coder-7b",
      name: "Qwen/Qwen2.5-Coder-7B",
      short_name: "Qwen2.5-Coder-7B",
      family: "Qwen2.5-Coder",
      params: "7B",
      tasks: 736,
      status: "queued",
      status_note_zh: "Baseline 736 题已完成；阶段 2–4 排队中（Seed-Coder 完成后自动接续）",
      status_note_en: "736-task Baseline complete; Stages 2–4 queued right after Seed-Coder",
      accent: "#9B72CB",
      stages: [
        {
          stage: "baseline",
          label: "Baseline",
          status: "done",
          val_ppl: 1.372,
          compile_at_1: 4.21,
          strict_compile_at_1: 2.85,
          pass_at_1: 2.17,
          solved: 16,
          compiled: 31,
          strict_compiled: 21,
          by_benchmark: { humaneval: { pass_at_1: 4.55 }, mbpp: { pass_at_1: 1.69 }, mceval_hard: { pass_at_1: 1.32 } },
        },
        { stage: "plus_cpt", label: "+CPT", status: "pending", note_zh: "待运行 · 120 steps (同配超参)", note_en: "Queued · 120 steps (matched hyperparams)", val_ppl: null, compile_at_1: null, strict_compile_at_1: null, pass_at_1: null },
        { stage: "plus_sft", label: "+SFT", status: "pending", note_zh: "待运行 · 200 steps (同配超参)", note_en: "Queued · 200 steps (matched hyperparams)", val_ppl: null, compile_at_1: null, strict_compile_at_1: null, pass_at_1: null },
        { stage: "plus_rlvr", label: "+RLVR", status: "pending", note_zh: "待运行 · GRPO 24 steps (同配超参)", note_en: "Queued · GRPO 24 steps (matched hyperparams)", val_ppl: null, compile_at_1: null, strict_compile_at_1: null, pass_at_1: null },
      ],
    },
    {
      id: "pilot-qwen-1.5b",
      name: "Qwen/Qwen2.5-Coder-1.5B (Pilot · T4)",
      short_name: "Pilot 1.5B",
      family: "Pilot Validation",
      params: "1.5B",
      tasks: 36,
      status: "done",
      status_note_zh: "1.2% 小样本先导验证（52 CPT + 50 SFT + 12 RLVR），五层 QA 门禁 5/5 全绿",
      status_note_en: "1.2% pilot validation (52 CPT + 50 SFT + 12 RLVR), 5/5 Layer-5 QA gates passed",
      accent: "#D96570",
      stages: [
        { stage: "baseline", label: "Baseline", status: "done", val_ppl: 1.78, compile_at_1: 0.0, strict_compile_at_1: 0.0, pass_at_1: 0.0, solved: 0, compiled: 0, strict_compiled: 0 },
        { stage: "plus_cpt", label: "+CPT", status: "done", note_zh: "60 steps (997k tok)", note_en: "60 steps (997k tok)", val_ppl: 1.75, compile_at_1: 22.22, strict_compile_at_1: 0.0, pass_at_1: 0.0, solved: 0, compiled: 8, strict_compiled: 0 },
        { stage: "plus_sft", label: "+SFT", status: "done", note_zh: "60 steps", note_en: "60 steps", val_ppl: 2.3, compile_at_1: 38.89, strict_compile_at_1: 36.11, pass_at_1: 22.22, solved: 8, compiled: 14, strict_compiled: 13 },
        { stage: "plus_rlvr", label: "+RLVR", status: "done", note_zh: "15 steps GRPO", note_en: "15 steps GRPO", val_ppl: 2.3, compile_at_1: 36.11, strict_compile_at_1: 33.33, pass_at_1: 22.22, solved: 8, compiled: 13, strict_compiled: 12 },
      ],
    },
  ],
  external_references: [
    { label_zh: "前沿通用大模型裸跑 (IEEE TSE 论文均值)", label_en: "Frontier LLMs Zero-Shot (IEEE TSE Paper)", model_tag: "Zero-Shot", mceval_hard: 1.0, kind: "ref" },
    { label_zh: "Seed-Coder-8B Baseline (本实验裸跑)", label_en: "Seed-Coder-8B Baseline (This Study)", model_tag: "8B Base", mceval_hard: 1.76, kind: "baseline" },
    { label_zh: "Seed-Coder-8B +CPT +SFT (本实验 · 8.2% CPT + 0.44 轮 SFT)", label_en: "Seed-Coder-8B +CPT +SFT (Ours · Partial Epoch LoRA r=16)", model_tag: "8B LoRA", mceval_hard: 15.42, kind: "ours" },
    { label_zh: "Qwen2.5-Coder-32B + MoonBit CPT (IEEE TSE 官方论文)", label_en: "Qwen2.5-Coder-32B + MoonBit CPT (IEEE TSE Official)", model_tag: "32B (4×)", mceval_hard: 25.86, kind: "ref_strong" },
  ],
};

const I18N = {
  zh: {
    nav_benchmarks: "评测看板",
    nav_breakdown: "分题集拆解",
    nav_corpus: "语料结构",
    nav_pipeline: "五阶段流程",
    hero_live_pill: "双 7B/8B 模型 736 题真机验证进行中 · 已出结果实时更新",
    hero_title_pre: "经编译器与 Wasm 沙箱验证的",
    hero_title_grad: "MoonBit 1.0 大模型训练语料",
    hero_subtitle:
      "覆盖继续预训练（CPT）、零警告指令微调（SFT）与可验证强化学习（RLVR / GRPO），在 736 道锁定保留评测题上以纯 BF16 双模型实证语料本身的真实提分能力。",
    sec_bench_eyebrow: "4-STAGE PROXY ABLATION",
    sec_bench_title: "双模型四阶段实测看板（736 题全量）",
    sec_bench_desc:
      "同时汇报绝对分数与相对 Baseline 的净提升（Δ pp / val_ppl）。尚未跑完的阶段保留明确占位标识，待真机出分后直接更新 benchmarks.json。",
    sec_break_eyebrow: "BENCHMARK DEEP DIVE",
    sec_break_title: "分题集实测拆解 & 外部论文基准对照",
    sec_break_desc:
      "HumanEval（154 题）、MBPP（355 题）与 McEval-Hard（227 题）全部采用确定性贪婪解码一次盲写（@1，无编译器报错重试），并通过真机 Wasm 沙箱执行全部单测。",
    card_seed_break_title: "Seed-Coder-8B-Base 分题集跃升（Baseline → +SFT）",
    card_seed_break_sub: "仅喂入 8.2% CPT（3.93M tok）+ 0.44 轮 SFT，三大评测集均录得大幅绝对提升。",
    card_ext_ref_title: "McEval-Hard 难题横向参照（对比 IEEE TSE 官方论文）",
    card_ext_ref_sub: "参照《No Resource, No Benchmarks, No Problem?》公布的 MoonBit McEval-Hard pass@1 水平。",
    sec_corpus_eyebrow: "VERIFIED CORPUS ANATOMY",
    sec_corpus_title: "全量 v1 语料组成与五层质量门禁",
    sec_corpus_desc:
      "覆盖 mooncakes.io 全量 4,106 个模块、官方仓与 339 个社区仓；经物理 LICENSE/SPDX 门控后 ~3,320 个宽容许可模块入库，严格执行簇级隔离与零权限 Wasm 探针。",
    sec_pipe_eyebrow: "END-TO-END VERIFICATION",
    sec_pipe_title: "五阶段验证流程与当前实时进度",
    sec_pipe_desc:
      "两家独立基座模型（Seed-Coder-8B 与 Qwen2.5-Coder-7B）锁定完全一致的数据切分、超参数与评测沙箱，确保结论可复现。",
    footer_copy: " · MoonBit 1.0 编译器与 Wasm 沙箱验证语料看板 · 最后更新 ",
    tab_compare: "双模型对比",
    status_done: "已出分",
    status_running: "运行中 · 占位",
    status_pending: "排队中 · 占位",
    th_model_stage: "模型 / 阶段",
    th_status: "状态",
    th_val_ppl: "val_ppl ↓",
    th_compile: "compile@1",
    th_strict: "strict_compile@1",
    th_pass: "pass@1 (Δ vs Base)",
    th_solved: "一次做对题数",
    partial_note:
      "<strong>说明（为何仍远未达语料上限）：</strong>当前 Colab L4 代理验证每模型仅跑 <code>CPT 120 steps (3.93M / 47.63M tok = 8.2%)</code> + <code>SFT 200 steps (0.44 epoch)</code> + <code>LoRA r=16</code>，且评测使用单次无反馈盲写（<code>max_new_tokens=512</code>）。跑满全量 epoch 或切换 32B 基座后仍有显著上升空间。",
    ext_ref_note:
      "<strong>解读：</strong>前沿闭源模型裸跑 MoonBit McEval-Hard 仅 ~0–1%，官方论文用 4 倍参数量的 <code>Qwen2.5-Coder-32B</code> 做 CPT 达到 ~25.86%；本实验仅用 <strong>8B LoRA (r=16)</strong> 喂入 8.2% CPT + 0.44 轮 SFT 即从 1.76% 跃升至 <strong>15.42%（8.75×）</strong>。",
  },
  en: {
    nav_benchmarks: "Benchmarks",
    nav_breakdown: "Breakdown",
    nav_corpus: "Corpus",
    nav_pipeline: "Pipeline",
    hero_live_pill: "Dual 7B/8B Live Verification on 736 Holdout Tasks · Updating as Stages Finish",
    hero_title_pre: "Compiler- & Wasm-Verified",
    hero_title_grad: "MoonBit 1.0 LLM Training Corpus",
    hero_subtitle:
      "End-to-end CPT, zero-warning SFT, and verifiable RLVR (GRPO) corpus suite. Evaluated in native BF16 across two independent 7B/8B model families on 736 locked holdout tasks.",
    sec_bench_eyebrow: "4-STAGE PROXY ABLATION",
    sec_bench_title: "Dual-Model 4-Stage Evaluation Dashboard (736 Tasks)",
    sec_bench_desc:
      "Reports both absolute scores and net Δ vs Baseline (pp / val_ppl). In-progress and queued stages are transparently marked with shimmer placeholders until live GPU verification finishes.",
    sec_break_eyebrow: "BENCHMARK DEEP DIVE",
    sec_break_title: "Per-Benchmark Breakdown & Literature Reference",
    sec_break_desc:
      "HumanEval (154), MBPP (355), and McEval-Hard (227) are all evaluated with deterministic greedy decoding (@1, zero compiler retries) inside a real MoonBit 1.0 + Wasm sandbox.",
    card_seed_break_title: "Seed-Coder-8B-Base Per-Benchmark Leap (Baseline → +SFT)",
    card_seed_break_sub: "Huge absolute gains across every benchmark with only 8.2% CPT + 0.44 epoch SFT fed.",
    card_ext_ref_title: "McEval-Hard Comparison vs Published IEEE TSE Benchmark",
    card_ext_ref_sub: "Contextualized against published MoonBit McEval-Hard pass@1 scores from 'No Resource, No Benchmarks, No Problem?'.",
    sec_corpus_eyebrow: "VERIFIED CORPUS ANATOMY",
    sec_corpus_title: "Full-Scale v1 Corpus & 5-Layer QA Gates",
    sec_corpus_desc:
      "Harvested from 4,106 mooncakes.io modules, official repos, and 339 community repos; ~3,320 permissive modules passed physical license gating with strict cluster isolation.",
    sec_pipe_eyebrow: "END-TO-END VERIFICATION",
    sec_pipe_title: "5-Stage Verification Pipeline & Live Progress",
    sec_pipe_desc:
      "Both Seed-Coder-8B and Qwen2.5-Coder-7B share identical splits, hyperparameters, and sandbox verification so gains prove corpus quality rather than model luck.",
    footer_copy: " · MoonBit 1.0 Compiler- & Wasm-Verified Corpus Dashboard · Updated ",
    tab_compare: "Dual-Model Compare",
    status_done: "Verified",
    status_running: "Running · Placeholder",
    status_pending: "Queued · Placeholder",
    th_model_stage: "Model / Stage",
    th_status: "Status",
    th_val_ppl: "val_ppl ↓",
    th_compile: "compile@1",
    th_strict: "strict_compile@1",
    th_pass: "pass@1 (Δ vs Base)",
    th_solved: "Solved @1",
    partial_note:
      "<strong>Why this is still well below the corpus ceiling:</strong> Current Colab L4 proxy runs feed only <code>CPT 120 steps (3.93M / 47.63M tok = 8.2%)</code> + <code>SFT 200 steps (0.44 epoch)</code> with <code>LoRA r=16</code>, evaluated via single-shot greedy decoding (<code>max_new_tokens=512</code>, zero compiler retries).",
    ext_ref_note:
      "<strong>Takeaway:</strong> Frontier zero-shot LLMs average ~0–1% on MoonBit McEval-Hard; the IEEE TSE paper reaches ~25.86% using a 4× larger <code>Qwen2.5-Coder-32B + CPT</code>. Our <strong>8B LoRA (r=16)</strong> already leaps from 1.76% to <strong>15.42% (8.75×)</strong> on partial epochs.",
  },
};

const state = {
  data: FALLBACK_DATA,
  lang: localStorage.getItem("mbc_lang") || "zh",
  theme: localStorage.getItem("mbc_theme") || "light",
  modelTab: "compare", // 'compare' | model.id
  metricTab: "pass_at_1", // 'pass_at_1' | 'compile_at_1' | 'strict_compile_at_1' | 'val_ppl'
};

function t(key) {
  return (I18N[state.lang] && I18N[state.lang][key]) || I18N.zh[key] || key;
}

function applyTheme() {
  document.documentElement.setAttribute("data-theme", state.theme);
  const icon = document.getElementById("themeIcon");
  if (icon) icon.textContent = state.theme === "dark" ? "☀" : "☾";
}

function applyI18nStatic() {
  document.documentElement.lang = state.lang === "zh" ? "zh-CN" : "en";
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.getAttribute("data-i18n");
    if (key === "footer_copy") {
      el.textContent = t(key) + state.data.meta.updated_at;
    } else {
      el.textContent = t(key);
    }
  });
  const langBtn = document.getElementById("langToggle");
  if (langBtn) langBtn.innerHTML = `<span>${state.lang === "zh" ? "EN" : "中文"}</span>`;
  document.getElementById("partialEpochNote").innerHTML = t("partial_note");
  document.getElementById("extRefNote").innerHTML = t("ext_ref_note");
}

function renderKPIs() {
  const seed = state.data.models[0];
  const base = seed.stages[0];
  const sft = seed.stages[2];
  const passDelta = (sft.pass_at_1 - base.pass_at_1).toFixed(2);
  const compDelta = (sft.compile_at_1 - base.compile_at_1).toFixed(2);

  const cards = [
    {
      label: state.lang === "zh" ? "Seed-Coder-8B pass@1 (736 题)" : "Seed-Coder-8B pass@1 (736 Tasks)",
      badge: `+${passDelta}pp · 12.25×`,
      badgeClass: "delta-pos",
      value: `${base.pass_at_1.toFixed(2)}% → ${sft.pass_at_1.toFixed(2)}%`,
      sub:
        state.lang === "zh"
          ? `一次做对 ${base.solved} 题 → ${sft.solved} 题（仅喂 8.2% CPT + 0.44 轮 SFT）`
          : `${base.solved} → ${sft.solved} / 736 solved @1 (8.2% CPT + 0.44 ep SFT)`,
    },
    {
      label: state.lang === "zh" ? "零警告严格编译率 strict_compile@1" : "Zero-Warning strict_compile@1",
      badge: `+${(sft.strict_compile_at_1 - base.strict_compile_at_1).toFixed(2)}pp`,
      badgeClass: "delta-pos",
      value: `${sft.strict_compile_at_1.toFixed(2)}%`,
      sub:
        state.lang === "zh"
          ? `总编译率 ${sft.compile_at_1.toFixed(2)}% (+${compDelta}pp) · ${sft.strict_compiled}/736 零警告`
          : `compile@1 ${sft.compile_at_1.toFixed(2)}% (+${compDelta}pp) · ${sft.strict_compiled}/736 zero-warn`,
    },
    {
      label: state.lang === "zh" ? "全量 v1 验证 CPT 语料" : "Verified v1 CPT Corpus",
      badge: "849 Clusters",
      badgeClass: "delta-live",
      value: `${state.data.corpus.total_cpt_tokens_m}M tok`,
      sub:
        state.lang === "zh"
          ? "2,037 CPT 包 · 3,607 SFT · 275 RLVR 题 · 全宽容许可"
          : "2,037 CPT packs · 3,607 SFT · 275 RLVR · Permissive",
    },
    {
      label: state.lang === "zh" ? "防泄露与沙箱安全门禁" : "Decontam & Sandbox QA",
      badge: "5 / 5 PASS",
      badgeClass: "delta-pos",
      value: "0 / 736 Leaks",
      sub:
        state.lang === "zh"
          ? "簇隔离 (CPT∪SFT)∩RL = ∅ · 奖励探针 ref=1.0 / cheat=0.0"
          : "(CPT∪SFT)∩RL = ∅ · Seam check ref=1.0 / cheat=0.0",
    },
  ];

  const grid = document.getElementById("kpiGrid");
  grid.innerHTML = cards
    .map(
      (c) => `
      <article class="kpi-card">
        <div class="kpi-label">
          <span>${c.label}</span>
          <span class="delta-badge ${c.badgeClass}">${c.badge}</span>
        </div>
        <div class="kpi-value gradient-text">${c.value}</div>
        <div class="kpi-sub">${c.sub}</div>
      </article>`
    )
    .join("");
}

function renderTabs() {
  const modelTabsEl = document.getElementById("modelTabs");
  const modelButtons = [
    { id: "compare", label: t("tab_compare"), dot: "linear-gradient(135deg,#4285F4,#9B72CB)" },
    ...state.data.models.map((m) => ({
      id: m.id,
      label: m.short_name,
      dot: m.accent,
    })),
  ];

  modelTabsEl.innerHTML = modelButtons
    .map(
      (b) => `
      <button class="tab-btn ${state.modelTab === b.id ? "active" : ""}" data-model="${b.id}" type="button">
        <span class="tab-dot" style="background:${b.dot}"></span>
        <span>${b.label}</span>
      </button>`
    )
    .join("");

  modelTabsEl.querySelectorAll("button").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.modelTab = btn.getAttribute("data-model");
      renderTabs();
      renderStageChartAndTable();
    });
  });

  const metricTabsEl = document.getElementById("metricTabs");
  const metrics = [
    { id: "pass_at_1", label: "pass@1 (%)" },
    { id: "compile_at_1", label: "compile@1 (%)" },
    { id: "strict_compile_at_1", label: "strict_compile@1 (%)" },
    { id: "val_ppl", label: "val_ppl (↓)" },
  ];

  metricTabsEl.innerHTML = metrics
    .map(
      (m) => `
      <button class="tab-btn ${state.metricTab === m.id ? "active" : ""}" data-metric="${m.id}" type="button">
        ${m.label}
      </button>`
    )
    .join("");

  metricTabsEl.querySelectorAll("button").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.metricTab = btn.getAttribute("data-metric");
      renderTabs();
      renderStageChartAndTable();
    });
  });
}

function statusChipHTML(status) {
  if (status === "done") return `<span class="status-chip status-done">● ${t("status_done")}</span>`;
  if (status === "running") return `<span class="status-chip status-running">✦ ${t("status_running")}</span>`;
  return `<span class="status-chip status-pending">◌ ${t("status_pending")}</span>`;
}

function renderStageChartAndTable() {
  const modelsToShow =
    state.modelTab === "compare"
      ? state.data.models.filter((m) => m.id !== "pilot-qwen-1.5b")
      : state.data.models.filter((m) => m.id === state.modelTab);

  // Status note on top-right
  const statusBox = document.getElementById("activeModelStatus");
  if (state.modelTab === "compare") {
    statusBox.innerHTML = `<span class="placeholder-pill">✦ ${
      state.lang === "zh" ? "Seed-Coder +RLVR 运行中 · Qwen 7B 待续跑" : "Seed-Coder +RLVR Running · Qwen 7B Queued"
    }</span>`;
  } else {
    const m = modelsToShow[0];
    const note = state.lang === "zh" ? m.status_note_zh : m.status_note_en;
    statusBox.innerHTML = `<span class="status-chip ${
      m.status === "done" ? "status-done" : m.status === "running" ? "status-running" : "status-pending"
    }">${note}</span>`;
  }

  // Render SVG Grouped Bar Chart
  const svg = document.getElementById("stageChart");
  const W = 860;
  const H = 310;
  const pad = { top: 34, right: 24, bottom: 52, left: 54 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const isPpl = state.metricTab === "val_ppl";
  const allVals = [];
  modelsToShow.forEach((m) =>
    m.stages.forEach((s) => {
      const v = s[state.metricTab];
      if (typeof v === "number") allVals.push(v);
    })
  );

  const yMin = isPpl ? Math.max(1.0, Math.floor((Math.min(...allVals, 1.2) - 0.1) * 10) / 10) : 0;
  const yMax = isPpl
    ? Math.ceil((Math.max(...allVals, 1.5) + 0.15) * 10) / 10
    : Math.max(50, Math.ceil((Math.max(...allVals, 40) + 10) / 10) * 10);

  const yScale = (val) => pad.top + plotH - ((val - yMin) / Math.max(0.001, yMax - yMin)) * plotH;

  const stageNames = ["Baseline", "+CPT", "+SFT", "+RLVR"];
  const groupW = plotW / stageNames.length;
  const nModels = modelsToShow.length;
  const barW = Math.min(68, (groupW * 0.64) / nModels);
  const barGap = nModels > 1 ? 14 : 0;

  let defs = `
    <defs>
      <linearGradient id="barGradBlue" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#4285F4"/>
        <stop offset="100%" stop-color="#6B7CFF"/>
      </linearGradient>
      <linearGradient id="barGradViolet" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#9B72CB"/>
        <stop offset="100%" stop-color="#D96570"/>
      </linearGradient>
      <linearGradient id="barGradRose" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#D96570"/>
        <stop offset="100%" stop-color="#E37400"/>
      </linearGradient>
      <pattern id="diagHatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
        <line x1="0" y1="0" x2="0" y2="8" stroke="#9B72CB" stroke-opacity="0.35" stroke-width="2" />
      </pattern>
    </defs>`;

  const gradFor = (m) =>
    m.id === "seed-coder-8b"
      ? "url(#barGradBlue)"
      : m.id === "qwen25-coder-7b"
      ? "url(#barGradViolet)"
      : "url(#barGradRose)";

  // Grid lines
  let gridHtml = "";
  const ticks = 4;
  for (let i = 0; i <= ticks; i++) {
    const v = yMin + ((yMax - yMin) * i) / ticks;
    const y = yScale(v);
    const label = isPpl ? v.toFixed(2) : `${Math.round(v)}%`;
    gridHtml += `
      <line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="var(--border)" stroke-dasharray="${i === 0 ? "" : "4 4"}" />
      <text x="${pad.left - 10}" y="${y + 4}" text-anchor="end" fill="var(--text-tertiary)" font-size="11" font-family="var(--font-mono)">${label}</text>`;
  }

  // Bars
  let barsHtml = "";
  stageNames.forEach((stLabel, sIdx) => {
    const cx = pad.left + groupW * sIdx + groupW / 2;
    const totalW = nModels * barW + (nModels - 1) * barGap;
    const startX = cx - totalW / 2;

    barsHtml += `<text x="${cx}" y="${H - 18}" text-anchor="middle" fill="var(--text-primary)" font-size="13" font-weight="700">${stLabel}</text>`;

    modelsToShow.forEach((m, mIdx) => {
      const s = m.stages[sIdx];
      const bx = startX + mIdx * (barW + barGap);
      const val = s ? s[state.metricTab] : null;
      const baseVal = m.stages[0][state.metricTab];

      if (typeof val === "number") {
        const y = yScale(val);
        const h = Math.max(4, pad.top + plotH - y);
        const valStr = isPpl ? val.toFixed(3) : `${val.toFixed(2)}%`;
        const delta =
          sIdx > 0 && typeof baseVal === "number"
            ? isPpl
              ? `${(val - baseVal >= 0 ? "+" : "") + (val - baseVal).toFixed(3)}`
              : `${(val - baseVal >= 0 ? "+" : "") + (val - baseVal).toFixed(2)}pp`
            : "";
        const tipPayload = encodeURIComponent(
          JSON.stringify({
            model: m.short_name,
            stage: stLabel,
            metric: state.metricTab,
            value: valStr,
            delta,
            solved: s.solved,
            tasks: m.tasks,
            note: state.lang === "zh" ? s.note_zh || "" : s.note_en || "",
          })
        );

        barsHtml += `
          <g class="svg-bar-group" data-tip="${tipPayload}" style="cursor:pointer">
            <rect x="${bx}" y="${y}" width="${barW}" height="${h}" rx="8" fill="${gradFor(m)}" opacity="0.94" />
            <text x="${bx + barW / 2}" y="${y - 8}" text-anchor="middle" fill="var(--text-primary)" font-size="11.5" font-weight="700" font-family="var(--font-mono)">${valStr}</text>
          </g>`;
      } else {
        // Placeholder shimmer-dashed bar
        const phH = Math.round(plotH * 0.34);
        const phY = pad.top + plotH - phH;
        const phText = s && s.status === "running" ? (state.lang === "zh" ? "运行中" : "LIVE") : (state.lang === "zh" ? "待出分" : "TBD");
        const tipPayload = encodeURIComponent(
          JSON.stringify({
            model: m.short_name,
            stage: stLabel,
            metric: state.metricTab,
            value: phText,
            delta: "",
            solved: null,
            tasks: m.tasks,
            note: state.lang === "zh" ? (s && s.note_zh) || "待运行" : (s && s.note_en) || "Pending",
          })
        );
        barsHtml += `
          <g class="svg-bar-group" data-tip="${tipPayload}" style="cursor:pointer">
            <rect x="${bx}" y="${phY}" width="${barW}" height="${phH}" rx="8" fill="url(#diagHatch)" stroke="${m.accent}" stroke-width="1.5" stroke-dasharray="5 4" opacity="0.85" />
            <text x="${bx + barW / 2}" y="${phY + phH / 2 + 4}" text-anchor="middle" fill="var(--text-secondary)" font-size="11" font-weight="700" font-family="var(--font-mono)">${phText}</text>
          </g>`;
      }
    });
  });

  // Legend when comparing 2 models
  let legendHtml = "";
  if (nModels > 1) {
    modelsToShow.forEach((m, idx) => {
      const lx = pad.left + idx * 210;
      legendHtml += `
        <rect x="${lx}" y="6" width="12" height="12" rx="4" fill="${gradFor(m)}"/>
        <text x="${lx + 18}" y="16" fill="var(--text-secondary)" font-size="12" font-weight="600">${m.short_name} (${m.tasks} tasks)</text>`;
    });
  }

  svg.innerHTML = defs + gridHtml + barsHtml + legendHtml;

  // Bind tooltip interactions
  const tooltip = document.getElementById("chartTooltip");
  svg.querySelectorAll(".svg-bar-group").forEach((g) => {
    g.addEventListener("mouseenter", (e) => {
      const info = JSON.parse(decodeURIComponent(g.getAttribute("data-tip")));
      const solvedLine =
        typeof info.solved === "number"
          ? `<div>${state.lang === "zh" ? "一次通过" : "Solved @1"}: <strong>${info.solved} / ${info.tasks}</strong></div>`
          : "";
      const deltaLine = info.delta ? ` (${info.delta})` : "";
      const noteLine = info.note ? `<div style="opacity:0.8;margin-top:4px">${info.note}</div>` : "";
      tooltip.innerHTML = `
        <div style="font-weight:700;margin-bottom:3px">${info.model} · ${info.stage}</div>
        <div>${info.metric}: <strong>${info.value}</strong>${deltaLine}</div>
        ${solvedLine}${noteLine}`;
      tooltip.classList.add("visible");
      moveTooltip(e);
    });
    g.addEventListener("mousemove", moveTooltip);
    g.addEventListener("mouseleave", () => tooltip.classList.remove("visible"));
  });

  // Render Table
  document.getElementById("stageTableHead").innerHTML = `
    <tr>
      <th>${t("th_model_stage")}</th>
      <th>${t("th_status")}</th>
      <th class="num">${t("th_val_ppl")}</th>
      <th class="num">${t("th_compile")}</th>
      <th class="num">${t("th_strict")}</th>
      <th class="num">${t("th_pass")}</th>
      <th class="num">${t("th_solved")}</th>
    </tr>`;

  const fmtCell = (val, baseVal, isPplCell = false) => {
    if (typeof val !== "number") {
      return `<span class="placeholder-pill">✦ ${state.lang === "zh" ? "占位中" : "Pending"}</span>`;
    }
    const main = isPplCell ? val.toFixed(3) : `${val.toFixed(2)}%`;
    if (baseVal === null || typeof baseVal !== "number") return `<strong>${main}</strong>`;
    const diff = val - baseVal;
    const good = isPplCell ? diff <= 0 : diff >= 0;
    const deltaStr = isPplCell
      ? `${diff >= 0 ? "+" : ""}${diff.toFixed(3)}`
      : `${diff >= 0 ? "+" : ""}${diff.toFixed(2)}pp`;
    return `<strong>${main}</strong><span class="sub-delta ${good ? "" : "neg"}">${deltaStr}</span>`;
  };

  let rowsHtml = "";
  modelsToShow.forEach((m) => {
    const b = m.stages[0];
    m.stages.forEach((s, idx) => {
      const isBase = idx === 0;
      const note = state.lang === "zh" ? s.note_zh : s.note_en;
      rowsHtml += `
        <tr>
          <td>
            <div style="display:flex;align-items:center;gap:8px;">
              <span class="tab-dot" style="background:${m.accent}"></span>
              <div>
                <strong>${m.short_name} · ${s.label}</strong>
                ${note ? `<div style="font-size:0.76rem;color:var(--text-tertiary)">${note}</div>` : ""}
              </div>
            </div>
          </td>
          <td>${statusChipHTML(s.status)}</td>
          <td class="num">${fmtCell(s.val_ppl, isBase ? null : b.val_ppl, true)}</td>
          <td class="num">${fmtCell(s.compile_at_1, isBase ? null : b.compile_at_1)}</td>
          <td class="num">${fmtCell(s.strict_compile_at_1, isBase ? null : b.strict_compile_at_1)}</td>
          <td class="num">${fmtCell(s.pass_at_1, isBase ? null : b.pass_at_1)}</td>
          <td class="num">${
            typeof s.solved === "number"
              ? `<strong>${s.solved}</strong> <span style="color:var(--text-tertiary)">/ ${m.tasks}</span>`
              : `<span class="placeholder-pill">— / ${m.tasks}</span>`
          }</td>
        </tr>`;
    });
  });

  document.getElementById("stageTableBody").innerHTML = rowsHtml;
}

function moveTooltip(e) {
  const tooltip = document.getElementById("chartTooltip");
  const x = Math.min(window.innerWidth - 290, e.clientX + 14);
  const y = Math.max(12, e.clientY - 76);
  tooltip.style.left = `${x}px`;
  tooltip.style.top = `${y}px`;
}

function renderBreakdowns() {
  const seed = state.data.models[0];
  const baseB = seed.stages[0].by_benchmark;
  const sftB = seed.stages[2].by_benchmark;

  const items = [
    { key: "humaneval", name: "HumanEval-MoonBit", total: 154 },
    { key: "mbpp", name: "MBPP-MoonBit", total: 355 },
    { key: "mceval_hard", name: "McEval-Hard-MoonBit", total: 227 },
  ];

  document.getElementById("seedBreakdownBars").innerHTML = items
    .map((it) => {
      const bVal = baseB[it.key].pass_at_1;
      const sVal = sftB[it.key].pass_at_1;
      const sComp = sftB[it.key].compile_at_1;
      const sStrict = sftB[it.key].strict_compile_at_1;
      const delta = (sVal - bVal).toFixed(2);
      return `
        <div>
          <div class="bench-item-head">
            <span class="bench-name">${it.name} <span style="color:var(--text-tertiary);font-weight:500">(${it.total})</span></span>
            <span class="bench-meta">${bVal.toFixed(2)}% → <strong style="color:var(--text-primary)">${sVal.toFixed(2)}%</strong> <span style="color:var(--gem-mint);font-weight:700">(+${delta}pp)</span></span>
          </div>
          <div class="bar-track" style="margin-bottom:5px;height:7px;">
            <div class="bar-fill base" style="width:${Math.max(2, bVal)}%"></div>
          </div>
          <div class="bar-track">
            <div class="bar-fill" style="width:${sVal}%"></div>
          </div>
          <div class="bar-sub-row">
            <span>+SFT compile@1: ${sComp.toFixed(2)}%</span>
            <span>strict_compile@1: ${sStrict.toFixed(2)}%</span>
          </div>
        </div>`;
    })
    .join("");

  document.getElementById("externalRefBars").innerHTML = state.data.external_references
    .map((r) => {
      const label = state.lang === "zh" ? r.label_zh : r.label_en;
      const fillClass =
        r.kind === "ours" ? "" : r.kind === "ref_strong" ? "ref-strong" : r.kind === "baseline" ? "base" : "ref";
      const pctWidth = Math.min(100, (r.mceval_hard / 30) * 100);
      return `
        <div>
          <div class="bench-item-head">
            <span class="bench-name" style="font-size:0.88rem">${label}</span>
            <span class="bench-meta"><strong>${r.mceval_hard.toFixed(2)}%</strong></span>
          </div>
          <div class="bar-track">
            <div class="bar-fill ${fillClass}" style="width:${Math.max(3, pctWidth)}%"></div>
          </div>
          <div class="bar-sub-row">
            <span>${r.model_tag}</span>
            <span>McEval-Hard pass@1</span>
          </div>
        </div>`;
    })
    .join("");
}

function renderCorpusAndQA() {
  document.getElementById("corpusGrid").innerHTML = state.data.corpus.configs
    .map(
      (c) => `
      <div class="corpus-card">
        <div class="corpus-top">
          <span class="corpus-id">${c.id}</span>
          <span class="license-tag">${c.license}</span>
        </div>
        <div class="corpus-metric">${state.lang === "zh" ? c.metric_label_zh : c.metric_label_en}</div>
        <p class="corpus-detail">${state.lang === "zh" ? c.detail_zh : c.detail_en}</p>
        <div class="bar-track" style="height:6px;">
          <div class="bar-fill" style="width:${c.share_pct}%"></div>
        </div>
      </div>`
    )
    .join("");

  document.getElementById("qaGrid").innerHTML = state.data.corpus.qa_gates
    .map(
      (g) => `
      <div class="qa-card">
        <span class="qa-check">✓</span>
        <div>
          <div class="qa-val">${g.value}</div>
          <div class="qa-lbl">${state.lang === "zh" ? g.label_zh : g.label_en}</div>
        </div>
      </div>`
    )
    .join("");
}

function renderPipeline() {
  const steps = [
    {
      num: "STAGE 01",
      title_zh: "Baseline 裸基线",
      title_en: "Baseline Eval",
      body_zh: "两家基座 736 题全量真机摸底（Seed 3.26% · Qwen 2.17%），锁定对照基准。",
      body_en: "Full 736-task native BF16 baselines on both models (Seed 3.26%, Qwen 2.17%).",
      status: "done",
    },
    {
      num: "STAGE 02",
      title_zh: "+CPT 继续预训练",
      title_en: "+CPT Adaptation",
      body_zh: "窗口化 AST-FIM + 通用代码回放（Seed val_ppl 1.347 → 1.278，pass@1 +33% 相对提升）。",
      body_en: "Windowed AST-FIM + general replay (Seed val_ppl 1.347 → 1.278).",
      status: "done",
    },
    {
      num: "STAGE 03",
      title_zh: "+SFT 零警告微调",
      title_en: "+SFT Alignment",
      body_zh: "仅对代码输出算 Loss，Seed 736 题 pass@1 暴涨至 39.95% (+36.69pp)，零警告编译率 60.19%。",
      body_en: "Assistant-masked SFT lifts Seed-Coder pass@1 to 39.95% (+36.69pp), strict_compile 60.19%.",
      status: "done",
    },
    {
      num: "STAGE 04",
      title_zh: "+RLVR (GRPO)",
      title_en: "+RLVR (GRPO)",
      body_zh: "252 道可验证工程题 + 零权限 Wasm 单测实时奖励（Seed-Coder 正在 L4 运行中）。",
      body_en: "252 verifiable multi-file tasks with real Wasm moon test rewards (running live on L4).",
      status: "running",
    },
    {
      num: "STAGE 05",
      title_zh: "去污与双模型汇总",
      title_en: "Audit & Dual Report",
      body_zh: "全量后置查重审计 + Qwen2.5-Coder-7B 全四阶段收官，横向证明语料跨模型泛化力。",
      body_en: "Post-train decontam audit + Qwen2.5-Coder-7B 4-stage run proving cross-family corpus gains.",
      status: "pending",
    },
  ];

  document.getElementById("pipelineStepper").innerHTML = steps
    .map(
      (s) => `
      <article class="step-card ${s.status === "running" ? "is-running" : ""}">
        <span class="step-num">${s.num}</span>
        <h3 class="step-title">${state.lang === "zh" ? s.title_zh : s.title_en}</h3>
        <p class="step-body">${state.lang === "zh" ? s.body_zh : s.body_en}</p>
        <div>${statusChipHTML(s.status)}</div>
      </article>`
    )
    .join("");
}

function renderAll() {
  applyTheme();
  applyI18nStatic();
  renderKPIs();
  renderTabs();
  renderStageChartAndTable();
  renderBreakdowns();
  renderCorpusAndQA();
  renderPipeline();
}

async function init() {
  try {
    const resp = await fetch("./metrics/benchmarks.json", { cache: "no-store" });
    if (resp.ok) {
      state.data = await resp.json();
    }
  } catch {
    // Fallback works cleanly when opened directly via file://
  }

  document.getElementById("langToggle").addEventListener("click", () => {
    state.lang = state.lang === "zh" ? "en" : "zh";
    localStorage.setItem("mbc_lang", state.lang);
    renderAll();
  });

  document.getElementById("themeToggle").addEventListener("click", () => {
    state.theme = state.theme === "dark" ? "light" : "dark";
    localStorage.setItem("mbc_theme", state.theme);
    applyTheme();
  });

  renderAll();
}

init();
