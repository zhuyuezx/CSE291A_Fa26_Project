"""Render index.html (English) and index.zh.html (Chinese) from template.html + core.js.

python build.py   (run from this folder)
"""

import json
from pathlib import Path

HERE = Path(__file__).parent
EN_URL = "https://claude.ai/artifact/3QJeGdPcaEaC45PpxNYQGn"
ZH_URL = "https://claude.ai/artifact/JRensVSn4NeZaypqHwje5s"
TALLY = {"cpu|fixed": {"seed": 48, "p95Better": 33, "p95Worse": 25, "meanBetter": 41},
         "cpu|join": {"seed": 27, "p95Better": 46, "p95Worse": 13, "meanBetter": 56},
         "cpu|leave": {"seed": 41, "p95Better": 41, "p95Worse": 19, "meanBetter": 52},
         "gpu|fixed": {"seed": 25, "p95Better": 34, "p95Worse": 22, "meanBetter": 54},
         "gpu|join": {"seed": 2, "p95Better": 40, "p95Worse": 18, "meanBetter": 58},
         "gpu|leave": {"seed": 18, "p95Better": 35, "p95Worse": 20, "meanBetter": 58},
         "mixed|fixed": {"seed": 55, "p95Better": 32, "p95Worse": 23, "meanBetter": 56},
         "mixed|join": {"seed": 32, "p95Better": 34, "p95Worse": 25, "meanBetter": 58},
         "mixed|leave": {"seed": 32, "p95Better": 40, "p95Worse": 14, "meanBetter": 60}}


def li(items):
    return "".join(f"<li>{x}</li>" for x in items)


EN = {
    "lang": "en", "title": "RO-S Device Routing", "font_extra": "", "font_family_extra": "", "lh": "1.55",
    "h1_lh": "1.02", "h1_ls": "-.045em", "h2_ls": "-.035em", "h2_lh": "1.08",
    "meta_desc": "RO-S: one frozen router for CPU, GPU and mixed LLM fleets. CSE 291A, Fall 2026.",
    "brand": "Device Routing", "nav_label": "Sections", "nav_how": "How it works", "nav_replay": "Replay",
    "nav_evidence": "Evidence", "nav_limits": "Limits", "other_url": ZH_URL, "other_lang": "中文",
    "course": "CSE 291A · Fall 2026",
    "h1": "One router for every fleet.",
    "lede": "Every device serves the same model, so the only questions are where a request runs and in which order. "
            "RO-S predicts each reply's length, plays out a few likely futures to pick a device, then lets a short "
            "request overtake at most one waiting request. One frozen setting runs CPU, GPU and mixed fleets, "
            "including when a device joins or leaves.",
    "fig1": "fresh-seed simulation checks passed", "fig2": "p95 vs ECT on real GPUs, 2,000 requests (separable)",
    "fig3": "the one setting used everywhere",
    "steps_label": "Decision steps",
    "s1t": "Predict the length", "s1d": "From the prompt's embedding. The reply is the same on every device.",
    "s2t": "Estimate finish times", "s2d": "Queued work + prefill + predicted decode, per device.",
    "s3t": "Guard", "s3d": "Keep devices within 25% of the best estimate.",
    "s4t": "Roll out futures", "s4d": "16 sampled futures of the next 20 requests choose the device.",
    "s5t": "Place in the queue", "s5d": "Overtake at most one waiting request, and only if that lowers the cost.",
    "pause": "Pause", "next": "Next decision", "svg_label": "RO-S decision for one request",
    "console_note": "The console runs the real RO-S rules on a toy trace of 60 requests for a mixed fleet (one T4 GPU "
                    "and two CPUs), using measured prefill and decode rates. Request sizes and prediction errors are "
                    "synthetic.",
    "replay_h2": "Same requests, two routers.",
    "replay_p": "ECT sends each request to the device with the earliest estimated finish and never reorders a queue. "
                "RO-S looks ahead to choose the device, then may move a short request one place forward. Pick a "
                "fleet and a scenario, then press play.",
    "fleet": "Fleet", "mixed": "Mixed", "scenario": "Scenario", "fixed": "Fixed", "joins": "Device joins",
    "leaves": "Device leaves", "replay_btn": "Replay", "replay_time": "Replay time",
    "lg_ect": "ECT service", "lg_ros": "RO-S service", "lg_wait": "waiting in queue", "lg_diff": "routed differently",
    "lg_over": "overtook one waiting request", "gantt_label": "Timeline of both routers",
    "replay_note": "Toy traces at about full load, with real per-device rates. Join and leave switch one device on or off "
                   "at request 30 (C3 on the CPU and mixed fleets, L4B on the GPU fleet), matching our physical churn "
                   "protocol.",
    "ev_h2": "RO-S wins every simulated scenario. On real hardware it is never separably beaten.",
    "ev_p": "Each check was written down before its run and used fresh random seeds. RO-S had to beat ECT and "
            "GoodServe in all 13 combinations, beat RO-G, and keep RO-G's tail. It passed on seeds 1129/1151. On real "
            "devices a policy counts as better only if its p95 is lower and the paired 50-request block interval "
            "excludes zero.",
    "dot_h3": "p95 change against ECT, simulation",
    "dot_sub": "Median over 48 cells per row, fresh seeds 1129/1151. ● RO-S &nbsp;○ RO-G (previous method)",
    "phys_h3": "Physical runs on real hardware",
    "phys_sub": "1,000 held-out requests per run (2,000 pooled), Qwen3.5-2B Q4_K_M, llama.cpp. Seconds; best p95 in bold.",
    "col_case": "Run", "col_verdict": "RO-S verdict (block rule)",
    "phys_note": "On the GPU fleet RO-S has the lowest p95, p99 and mean and the highest SLO fraction in every run, and "
                 "no policy is separably better than it anywhere. Its gain over ECT on the fixed fleet (−17.9% pooled) "
                 "exceeds the simulated −8%. On the T4-dominated mixed fleet RO-S ties ECT on p95 (+1.1%, not separable) "
                 "while lowering mean latency and raising the SLO fraction; its p99 there is 5% higher.",
    "pend1": "Mixed fleet: C3 joining and leaving", "pend1b": "Next",
    "pend2": "CPU fleet with RO-S", "pend2b": "Planned",
    "tab_h3": "Full simulation results",
    "tab_sub": "Target cell (load 0.18, bursty; mean of 8 runs) for latency, mean and SLO (share finished within 25 s). "
               "The last column is the median p95 change against ECT over all 48 cells, with cells worse in "
               "parentheses. Seeds 1129/1151. Best p95 in bold.",
    "col_combo": "Fleet and scenario", "col_mean": "mean", "col_slo": "SLO, ECT → RO-S", "col_vs": "RO-S vs ECT",
    "hist_h3": "How we got here",
    "hist_sub": "Every method had a check written before its fresh-seed run. RO-S passed on the third check of the "
                "RO-X series; all three are reported.",
    "col_method": "Method", "col_mech": "Mechanism", "col_seeds": "Seeds", "col_result": "Result",
    "lim_h2": "What we know, and what we don't yet.",
    "lim1": "Solid",
    "lim1_li": li(["RO-S passes all 13 fresh-seed simulation checks. It beats RO-G's p95 in 12 and ties it in one, "
                   "with the same tail, mean latency at 0.75–0.88× ECT and 1–11 points more requests within 25 s.",
                   "On real GPUs RO-S is separably better than ECT on the fixed fleet (−17.9% p95 over 2,000 requests) "
                   "and when L4B leaves (−8.8%), and better than GoodServe in all five comparisons.",
                   "Outputs are hardware-independent under greedy decoding: two different GPUs produced identical text "
                   "for 1,000 of 1,000 prompts.",
                   "One-step scoring rules stall at 5–7% better than ECT. Looking ahead and limited reordering reach "
                   "about half to 70% of the offline-best gap."]),
    "lim2": "Weak spots",
    "lim2_li": li(["RO-S passed on the third fresh-seed check of its series. The two earlier variants failed, and we "
                   "report both.",
                   "With only the T4 and one slow L4 (before L4B joins) RO-S is still slightly behind ECT (p95 76.6 vs "
                   "72.0 s), although well ahead of RO-G (82.3 s).",
                   "On the real mixed fleet RO-S only ties ECT on p95 (simulation predicted −6%), and its p99 is 5% higher.",
                   "The CPU fleet has not been run with RO-S yet, and most runs are a single trace."]),
    "lim3": "Next",
    "lim3_li": li(["The mixed fleet: fixed, plus C3 joining and leaving, with ECT, RO-G, RO-S and GoodServe.",
                   "RO-S on the CPU fleet, and second traces where intervals are still wide.",
                   "RO-S needs router-side waiting lists. The live router already keeps one list per worker, so no "
                   "server change is required."]),
    "rel_h2": "Related work",
    "rel1": "Job size, queue state and future arrivals already guide dispatch, and size-based reordering with aging is "
            "classical. We combine both with guarded look-ahead and hardware-independent length prediction.",
    "rel2": "GPU fleet cost depends on request mix, rate and SLO. We route live requests rather than size the fleet.",
    "rel3": "SLO-aware heterogeneous placement. We compare against its initial placement rule only, without migration.",
    "rel4": "Calibrated stage costs plus a live queue on GPU pools. Our ECT baseline follows the same idea for whole "
            "requests.",
    "footer": "CSE 291A · Fall 2026 course project · Qwen3.5-2B on CPU and GPU fleets",
}
EN_T = {
    "stages": ["Predict the length", "Estimate finish times", "Guard: keep near-best devices",
               "Roll out futures to choose the device", "Place it in the device's waiting list"],
    "meta": "request #{id} · {cls} · decision {n} of {m}",
    "cls": {"chat": "chat", "explain": "explain", "generate": "generate", "document": "document"},
    "prompt": "Prompt {p} tokens", "pred": "predicted reply {l} tokens", "actual": "actual {l} (known only afterwards)",
    "svcOnly": "service time if sent there (s)", "svcWait": "queued work + service = estimated finish (s)",
    "queued": "{s} s queued", "ectPick": "ECT's pick", "pruned": "pruned", "guardLine": "1.25 × best = {s} s",
    "oneCand": "Only {d} survives the guard, so no rollout is needed", "ifSent": "If sent to {d}",
    "oneFuture": "one sampled future: next {h} arrivals placed by ECT", "futCost": "{k} futures · Σ completion² (s²)",
    "meanCost": "mean {v}", "lowest": "lowest",
    "queueOf": "Waiting list of {d} ({t} tok/s)", "optAppend": "Append at the end",
    "optOver": "Go ahead of #{id}", "newDone": "new request done in {s} s", "chosen": "RO-S chooses this",
    "qEmpty": "Nothing is waiting behind the running request.",
    "qLegend": "hatched: running request · grey: waiting requests · mint: the new request",
    "c0": "The predictor reads the prompt's embedding and expects <b>{lh}</b> reply tokens (actual: {l}). Greedy "
          "decoding gives the same reply on every device, so this one number prices the request everywhere.",
    "c1": "Adding each device's queued work gives the estimated finish. ECT stops here and sends it to <em>{d}</em> "
          "({s} s).",
    "c2": "The guard keeps devices whose estimate is at most {s} s: <b>{c}</b>. Anything slower is never considered.",
    "c3one": "Only <b>{d}</b> is left, so the device is settled without a rollout.",
    "c3diff": "Across {k} shared futures (plus the queue-position change from step 5), <b>{p}</b> is cheaper than "
              "<em>{e}</em>: it keeps the faster queue free for the requests likely to arrive next.",
    "c3same": "Across {k} shared futures, <b>{p}</b> is also the cheapest choice, so RO-S keeps ECT's device here.",
    "c4none": "Nothing is waiting on {d}, so the request simply joins the end of the list.",
    "c4over": "The new request is short ({s} s). Going ahead of <b>#{id}</b>, which has waited {a} s, saves more than "
              "it costs, so RO-S moves it one place forward. The running request is never overtaken.",
    "c4keep": "Going ahead of #{id} would cost that request more than it saves, so the new request is appended.",
    "sep": ", ", "play": "Play", "pause": "Pause", "replay": "Replay", "offline": "offline",
    "stMean": "Mean latency", "stP95": "p95 latency", "stMax": "Slowest request",
    "tally": "RO-S routed {d} of {n} requests differently and moved {o} forward. This trace is a typical case where "
             "RO-S helps; across 60 random traces of this fleet and scenario, RO-S had lower p95 in {b}, higher in "
             "{w}, and lower mean latency in {m}.",
    "tip": "#{id} {cls} on {d}: waited {w} s, ran {r} s, latency {e} s",
    "lab": {"g_fixed": "Fixed fleets", "g_fast": "Fastest device joins / leaves (overloaded while it is away)",
            "g_slow": "Slow device joins / leaves (physical protocol)",
            "cpu_fixed": "CPU fixed", "gpu_fixed": "GPU fixed", "mix_fixed": "Mixed fixed",
            "cpu_join": "CPU join", "cpu_leave": "CPU leave", "gpu_join": "GPU join", "gpu_leave": "GPU leave",
            "mix_join": "Mixed join", "mix_leave": "Mixed leave",
            "gpu_sj": "GPU, L4B joins", "gpu_sl": "GPU, L4B leaves", "mix_sj": "Mixed, C3 joins",
            "mix_sl": "Mixed, C3 leaves",
            "ph_pool": "GPU fixed, both traces pooled", "ph_gpu": "GPU fixed, trace 1", "ph_gpu2": "GPU fixed, trace 2",
            "ph_gj": "GPU, L4B joins at 500", "ph_gl": "GPU, L4B leaves at 500", "ph_cpu": "CPU fixed (RO-G only)",
            "v_pool": "better than ECT (−17.9%) and GoodServe (−20.2%)", "v_t1": "better than ECT and GoodServe (−14.8%)",
            "v_t2": "better than GoodServe (−27.8%); −22% vs ECT, n.s.", "v_gj": "better than RO-G (−6.4%) and GoodServe; ties ECT",
            "v_gl": "better than ECT (−8.8%), RO-G and GoodServe (−22%)", "v_cpu": "RO-S not yet run",
            "ph_mix": "Mixed (T4, C2, C3), fixed", "v_mix": "no policy separable; RO-S best mean and SLO, 2nd on p95 (ECT +1.1%, RO-G −8%, GoodServe −8%)"},
    "hist": [["Frozen prior", "one-step score fitted on CPUs", "1009/1013", "no", "fails on the mixed fleet (−1.6% vs ECT)"],
             ["EPI", "ECT + embedding length + progress", "1019/1021", "no", "passes GPU, fails mixed"],
             ["SITA-E", "size intervals per device", "1031/1033", "no", "fails all fleets"],
             ["RO-E", "rollout, no guard", "1039/1049", "no", "mixed −12.9%; CPU p99 +12%"],
             ["RO-G", "rollout + β = 0.25 guard", "1051/1061 · 1087/1091", "ok", "8/9, then 13/13; frozen until RO-S"],
             ["RO-U / RO-UP", "sampled length errors (+ progress)", "1087/1091 · 1103/1109", "no", "ties RO-G / fails slow-device leave"],
             ["RO-P · RO-C · RO-R · RO-V", "progress · tail objective · robust length · learned value", "development only", "no", "tie · worse · mixed · worse"],
             ["RO-S, q = 4", "rollout + unlimited reordering", "1117/1123", "no", "items 1–2 pass 13/13; tail item 8/13"],
             ["RO-S, q = 4, m = 1", "rollout + overtake at most one", "1129/1151", "ok", "passes 13/13, 12/13, 13/13 — final method"]],
}

ZH = dict(EN)
ZH.update({
    "lang": "zh-CN", "title": "RO-S 设备路由", "font_extra": "&family=Noto+Sans+SC:wght@400;500;700;800",
    "font_family_extra": ",'Noto Sans SC','PingFang SC','Microsoft YaHei'", "lh": "1.65",
    "h1_lh": "1.12", "h1_ls": "-.01em", "h2_ls": "-.01em", "h2_lh": "1.2",
    "meta_desc": "RO-S：一个冻结的路由器，覆盖 CPU、GPU 与混合 LLM 集群。CSE 291A，2026 秋。",
    "brand": "设备路由", "nav_label": "章节", "nav_how": "工作原理", "nav_replay": "回放", "nav_evidence": "证据",
    "nav_limits": "局限", "other_url": EN_URL, "other_lang": "English", "course": "CSE 291A · 2026 秋",
    "h1": "一个路由器，<br>覆盖所有集群。",
    "lede": "每台设备运行同一个模型，问题只剩下：请求放在哪台设备上、排在第几位。RO-S 先预测回复长度，再推演几种可能的未来来选设备，"
            "最后允许短请求最多插到一个排队请求前面。同一组冻结参数用于 CPU、GPU 和混合集群，也覆盖设备加入或离开。",
    "fig1": "项全新种子仿真检验全部通过", "fig2": "真机 GPU 上相对 ECT 的 p95，2,000 个请求（可区分）", "fig3": "所有场景只用这一组参数",
    "steps_label": "决策步骤",
    "s1t": "预测回复长度", "s1d": "由 prompt 的 embedding 预测；回复在每台设备上都一样。",
    "s2t": "估计完成时间", "s2d": "每台设备：排队工作 + prefill + 预测的 decode。",
    "s3t": "护栏", "s3d": "只保留估计值在最优 25% 以内的设备。",
    "s4t": "展开未来", "s4d": "对后 20 个请求采样 16 种未来，用来选设备。",
    "s5t": "插入队列", "s5d": "最多插到一个排队请求前面，且只在能降低代价时才插。",
    "pause": "暂停", "next": "下一个决策", "svg_label": "RO-S 对一个请求的决策",
    "console_note": "面板运行的是真实的 RO-S 规则，输入是一条 60 个请求的玩具 trace，集群为混合集群（一块 T4 GPU 加两台 CPU），"
                    "prefill 和 decode 速率取自实测。请求大小和预测误差为合成数据。",
    "replay_h2": "同一批请求，两个路由器。",
    "replay_p": "ECT 把每个请求发给估计最早完成的设备，从不调整队列顺序。RO-S 先前瞻选设备，再可能把短请求往前挪一位。"
                "选择集群和场景，然后点击播放。",
    "fleet": "集群", "mixed": "混合", "scenario": "场景", "fixed": "固定", "joins": "设备加入", "leaves": "设备离开",
    "replay_btn": "重播", "replay_time": "回放时间",
    "lg_ect": "ECT 服务", "lg_ros": "RO-S 服务", "lg_wait": "排队等待", "lg_diff": "两者分配不同",
    "lg_over": "插到了一个排队请求前面", "gantt_label": "两个路由器的时间线",
    "replay_note": "玩具 trace，负载约为满载，每台设备的速率为实测值。加入和离开场景在第 30 个请求时开启或关闭一台设备"
                   "（CPU 和混合集群为 C3，GPU 集群为 L4B），与我们的真机进出协议一致。",
    "ev_h2": "RO-S 在所有仿真场景中胜出；在真机上，没有任何方法在统计上胜过它。",
    "ev_p": "每项检验都在运行前写好标准，并使用全新的随机种子。RO-S 必须在全部 13 个组合中胜过 ECT 和 GoodServe、胜过 RO-G，"
            "并保持 RO-G 的尾部表现。它在种子 1129/1151 上通过。真机上，只有 p95 更低、且配对的 50 请求分块区间不含 0，才算“更好”。",
    "dot_h3": "相对 ECT 的 p95 变化（仿真）",
    "dot_sub": "每行为 48 个单元的中位数，全新种子 1129/1151。● RO-S &nbsp;○ RO-G（上一版方法）",
    "phys_h3": "真机结果",
    "phys_sub": "每次 1,000 个留出请求（合并为 2,000 个），Qwen3.5-2B Q4_K_M，llama.cpp。单位为秒；p95 最优者加粗。",
    "col_case": "测试", "col_verdict": "RO-S 判定（分块规则）",
    "phys_note": "在 GPU 集群的每一组测试中，RO-S 的 p95、p99、均值都最低，25 秒内完成率最高，而且没有任何策略在统计上胜过它。"
                 "固定集群上相对 ECT 的提升（合并后 −17.9%）超过了仿真预测的 −8%。在以 T4 为主的混合集群上，RO-S 的 p95 与 ECT 打平"
                 "（+1.1%，未达显著），但均值更低、SLO 更高；那里它的 p99 高 5%。",
    "pend1": "混合集群：C3 加入和离开", "pend1b": "下一步",
    "pend2": "CPU 集群上的 RO-S", "pend2b": "计划中",
    "tab_h3": "完整仿真结果",
    "tab_sub": "延迟、均值和 SLO（25 秒内完成的比例）取目标单元格（负载 0.18、突发；8 次运行的平均）。最后一列是全部 48 个单元上"
               "相对 ECT 的 p95 中位数变化，括号内为变差的单元数。种子 1129/1151。p95 最优者加粗。",
    "col_combo": "集群与场景", "col_mean": "均值", "col_slo": "SLO，ECT → RO-S", "col_vs": "RO-S 对 ECT",
    "hist_h3": "我们是怎么走到这里的",
    "hist_sub": "每个方法都在全新种子运行前写好检验标准。RO-S 是 RO-X 系列第三次检验才通过的，三次都如实报告。",
    "col_method": "方法", "col_mech": "机制", "col_seeds": "种子", "col_result": "结果",
    "lim_h2": "已经确定的，和尚未确定的。",
    "lim1": "站得住的",
    "lim1_li": li(["RO-S 通过全部 13 项全新种子仿真检验：12 项 p95 胜过 RO-G、1 项持平，尾部与 RO-G 相同，平均延迟为 ECT 的 "
                   "0.75–0.88 倍，25 秒内完成的比例高 1–11 个百分点。",
                   "真机 GPU 上，RO-S 在固定集群（2,000 个请求，p95 −17.9%）和 L4B 离开（−8.8%）两个场景中可区分地胜过 ECT，"
                   "在全部五组对比中都胜过 GoodServe。",
                   "贪心解码下输出与硬件无关：两种不同 GPU 对 1,000 个 prompt 生成的文本完全相同。",
                   "单步打分规则止步于比 ECT 好 5–7%；前瞻加上有限的插队，拿到了离线最优差距的一半到七成。"]),
    "lim2": "薄弱环节",
    "lim2_li": li(["RO-S 是该系列第三次全新种子检验才通过的；前两个变体都失败了，我们都如实报告。",
                   "只有 T4 加一台慢 L4 时（L4B 加入之前），RO-S 仍略逊于 ECT（p95 76.6 对 72.0 秒），但远好于 RO-G（82.3 秒）。",
                   "真机混合集群上，RO-S 的 p95 只与 ECT 打平（仿真预测 −6%），p99 高 5%。",
                   "CPU 集群还没有用 RO-S 测过，多数测试也只有一条 trace。"]),
    "lim3": "下一步",
    "lim3_li": li(["混合集群：固定场景，以及 C3 加入和离开，比较 ECT、RO-G、RO-S 和 GoodServe。",
                   "在 CPU 集群上测 RO-S，并在区间仍然很宽的地方补第二条 trace。",
                   "RO-S 需要 router 侧的等待队列。真机 router 本来就为每台设备维护一个队列，不需要改服务端。"]),
    "rel_h2": "相关工作",
    "rel1": "任务大小、队列状态和未来到达早已用于调度，按大小重排并加老化也是经典做法。我们把两者与带护栏的前瞻、"
            "与硬件无关的长度预测结合起来。",
    "rel2": "GPU 集群成本取决于请求组成、速率和 SLO。我们做的是在线请求路由，而不是集群配置。",
    "rel3": "面向 SLO 的异构放置。我们只与它的初始放置规则比较，不含迁移。",
    "rel4": "在 GPU 池上结合校准的阶段成本与实时队列。我们的 ECT 基线把同样的思路用于整请求路由。",
    "footer": "CSE 291A · 2026 秋课程项目 · Qwen3.5-2B 运行于 CPU 与 GPU 集群",
})
ZH_T = dict(EN_T)
ZH_T.update({
    "stages": ["预测回复长度", "估计完成时间", "护栏：只保留接近最优的设备", "展开未来，选出设备", "放进该设备的等待队列"],
    "meta": "请求 #{id} · {cls} · 第 {n}/{m} 个决策",
    "cls": {"chat": "对话", "explain": "讲解", "generate": "长文生成", "document": "长文档"},
    "prompt": "提示 {p} 个 token", "pred": "预测回复 {l} 个 token", "actual": "实际 {l}（事后才知道）",
    "svcOnly": "若发往该设备的服务时间（秒）", "svcWait": "排队工作 + 服务 = 估计完成时间（秒）",
    "queued": "排队 {s} s", "ectPick": "ECT 的选择", "pruned": "已剪除", "guardLine": "1.25 × 最优 = {s} s",
    "oneCand": "只有 {d} 通过护栏，不需要推演", "ifSent": "若发往 {d}",
    "oneFuture": "一个采样未来：后 {h} 个请求按 ECT 放置", "futCost": "{k} 个未来 · Σ 完成时间²（s²）",
    "meanCost": "均值 {v}", "lowest": "最低",
    "queueOf": "{d} 的等待队列（{t} tok/s）", "optAppend": "排到队尾", "optOver": "插到 #{id} 前面",
    "newDone": "新请求 {s} s 后完成", "chosen": "RO-S 选这个",
    "qEmpty": "正在运行的请求后面没有排队的请求。", "qLegend": "斜线：正在运行 · 灰色：排队中 · 薄荷绿：新请求",
    "c0": "预测器读取 prompt 的 embedding，预计回复 <b>{lh}</b> 个 token（实际 {l}）。贪心解码下每台设备给出的回复相同，"
          "所以这一个数字就能为请求在所有设备上定价。",
    "c1": "加上每台设备已排队的工作，得到估计完成时间。ECT 到这一步就结束，会把请求发给 <em>{d}</em>（{s} 秒）。",
    "c2": "护栏只保留估计值不超过 {s} 秒的设备：<b>{c}</b>。更慢的设备不会被考虑。",
    "c3one": "只剩 <b>{d}</b>，不需要推演就能确定设备。",
    "c3diff": "在 {k} 个共享的未来中（加上第 5 步的排队位置变化），发往 <b>{p}</b> 的代价低于 <em>{e}</em>："
              "这样能把更快的队列留给接下来可能到达的请求。",
    "c3same": "在 {k} 个共享的未来中，<b>{p}</b> 同样是代价最低的选择，所以这里 RO-S 沿用 ECT 的设备。",
    "c4none": "{d} 上没有排队的请求，新请求直接排到队尾。",
    "c4over": "新请求很短（{s} 秒）。插到已等待 {a} 秒的 <b>#{id}</b> 前面，省下的比付出的多，所以 RO-S 把它往前挪一位。"
              "正在运行的请求永远不会被插队。",
    "c4keep": "插到 #{id} 前面会让它付出的比省下的多，所以新请求排到队尾。",
    "sep": "、", "play": "播放", "pause": "暂停", "replay": "重播", "offline": "离线",
    "stMean": "平均延迟", "stP95": "p95 延迟", "stMax": "最慢请求",
    "tally": "RO-S 有 {d}/{n} 个请求的分配与 ECT 不同，并把 {o} 个请求往前挪了一位。这条 trace 是 RO-S 占优的典型情况；"
             "在该集群和场景的 60 条随机 trace 中，RO-S 的 p95 更低的有 {b} 条、更高的有 {w} 条，平均延迟更低的有 {m} 条。",
    "tip": "#{id} {cls}，在 {d}：等待 {w} 秒，运行 {r} 秒，延迟 {e} 秒",
    "lab": {"g_fixed": "固定集群", "g_fast": "最快设备加入 / 离开（它不在时集群过载）", "g_slow": "慢设备加入 / 离开（真机协议）",
            "cpu_fixed": "CPU 固定", "gpu_fixed": "GPU 固定", "mix_fixed": "混合 固定",
            "cpu_join": "CPU 加入", "cpu_leave": "CPU 离开", "gpu_join": "GPU 加入", "gpu_leave": "GPU 离开",
            "mix_join": "混合 加入", "mix_leave": "混合 离开",
            "gpu_sj": "GPU，L4B 加入", "gpu_sl": "GPU，L4B 离开", "mix_sj": "混合，C3 加入", "mix_sl": "混合，C3 离开",
            "ph_pool": "GPU 固定，两条 trace 合并", "ph_gpu": "GPU 固定，trace 1", "ph_gpu2": "GPU 固定，trace 2",
            "ph_gj": "GPU，第 500 个请求时 L4B 加入", "ph_gl": "GPU，第 500 个请求时 L4B 离开", "ph_cpu": "CPU 固定（仅 RO-G）",
            "v_pool": "胜过 ECT（−17.9%）和 GoodServe（−20.2%）", "v_t1": "胜过 ECT 和 GoodServe（−14.8%）",
            "v_t2": "胜过 GoodServe（−27.8%）；对 ECT −22%，未达显著", "v_gj": "胜过 RO-G（−6.4%）和 GoodServe；与 ECT 打平",
            "v_gl": "胜过 ECT（−8.8%）、RO-G 和 GoodServe（−22%）", "v_cpu": "尚未测 RO-S",
            "ph_mix": "混合（T4、C2、C3），固定", "v_mix": "各方法 p95 均分不出高下；RO-S 均值和 SLO 最好，p95 第二（对 ECT +1.1%，对 RO-G、GoodServe 各 −8%）"},
    "hist": [["冻结 prior", "CPU 上拟合的单步打分", "1009/1013", "no", "混合集群不通过（比 ECT 仅好 1.6%）"],
             ["EPI", "ECT + embedding 长度 + 进度", "1019/1021", "no", "GPU 通过，混合不通过"],
             ["SITA-E", "按长度区间分配设备", "1031/1033", "no", "所有集群都不通过"],
             ["RO-E", "推演，不加护栏", "1039/1049", "no", "混合 −12.9%；CPU p99 +12%"],
             ["RO-G", "推演 + β = 0.25 护栏", "1051/1061 · 1087/1091", "ok", "8/9，然后 13/13；在 RO-S 之前是冻结方法"],
             ["RO-U / RO-UP", "采样长度误差（+ 进度）", "1087/1091 · 1103/1109", "no", "与 RO-G 打平 / 慢设备离开不通过"],
             ["RO-P · RO-C · RO-R · RO-V", "进度 · 尾部目标 · 稳健长度 · 学习的价值函数", "仅开发筛选", "no", "打平 · 更差 · 有好有坏 · 更差"],
             ["RO-S，q = 4", "推演 + 不限插队", "1117/1123", "no", "第 ①② 项 13/13；尾部一项 8/13"],
             ["RO-S，q = 4，m = 1", "推演 + 最多插一个", "1129/1151", "ok", "13/13、12/13、13/13 全部通过——最终方法"]],
})


EN["v_title"] = "RO-S in one minute"
EN["v_sub"] = "five components, one decision, the effect"
EN["console_h"] = "Step through real decisions yourself"
EN_T["v"] = {
    "t": ["Five components, one pipeline", "The setting", "① Predict the reply length", "② Estimate finish times · ③ Guard",
          "④ Roll out futures to choose the device", "⑤ Place it in the waiting list", "The effect"],
    "chips": ["Pipeline", "Setting", "Predict", "Estimate + guard", "Roll out", "Queue", "Effect"],
    "nodes": ["New|request", "Length|predictor", "Finish|estimator", "Guard", "Rollout|planner", "Queue|placer", "Device"],
    "subs": ["prompt|arrives", "embedding →|reply tokens", "queued work|+ service", "keep devices|within 25%", "16 futures ×|20 requests",
             "overtake at|most one", "runs the|whole request"],
    "params": "β = 0.25 · K = 16 · H = 20 · q = 4 · m = 1",
    "setting": "Same model everywhere, but decode speed differs 11× and replies range from 5 to 1,000 tokens.",
    "req": "Request #{id}", "ptok": "prompt {p} tokens", "emb": "prompt embedding (frozen model)", "tokens": "predicted reply tokens",
    "same": "Greedy decoding gives the same reply on every device, so one prediction prices all three (actual: {l} tokens).",
    "queued": "{s} s queued", "pruned": "pruned", "guard": "1.25 × best = {s} s",
    "ifSent": "If sent to {d}", "ectPick": "ECT's pick", "future": "one sampled future: next {h} arrivals placed by ECT",
    "futCost": "{k} futures · Σ completion²", "mean": "mean {v}", "lowest": "lowest → chosen",
    "queueOf": "Waiting list of {d} after the device is chosen", "running": "running",
    "qgain": "New request finishes {s} s earlier", "qcost": "#{id} waits {s} s longer (it has waited {a} s)",
    "qkeep": "Overtaking would cost the waiting request more than it saves, so the new request is appended.",
    "aging": "Cost grows with (age + remaining)⁴, so a request that has already waited long is not overtaken.",
    "toy": "This toy trace (60 requests, mixed fleet)", "real": "Real GPUs (T4, L4A, L4B), 2,000 requests", "meanL": "mean",
    "badge1": "−18% p95 vs ECT", "badge1s": "on real GPUs, separable · p99 −40% · best in every GPU run",
    "badge2": "Simulation: passes 13 of 13 fresh-seed checks · 6–23% lower p95 than ECT",
    "caps": [
        "RO-S is a router made of five small parts. Every new request flows through all five, and the whole decision takes about 50–80 ms, mostly the embedding call.",
        "Every device runs the same model, but a T4 GPU decodes about 11× faster than the slowest CPU, and replies range from a few tokens to a thousand. "
        "Where a request runs, and in what order, decides how long it waits.",
        "<b>Length predictor.</b> A small regressor reads the prompt's embedding and predicts how many tokens the reply will have. With greedy decoding the reply "
        "is identical on every device, so prompt ÷ prefill speed + tokens ÷ decode speed gives its service time everywhere.",
        "<b>Finish estimator</b> adds each device's queued work to the new service time. <em>ECT</em> stops here and takes the earliest finish. "
        "<b>Guard</b> keeps only devices within 25% of the best estimate, so prediction errors cannot push work somewhere clearly slower.",
        "<b>Rollout planner.</b> For each surviving device it imagines 16 futures of the next 20 arrivals (drawn from training traffic, placed by ECT) "
        "and adds up squared completion times. The device with the lowest average wins. Here it keeps the faster queue free for what comes next.",
        "<b>Queue placer.</b> Inside the chosen device's waiting list the new request may move ahead of at most one waiting request, and only if that "
        "lowers the cost. The running request is never interrupted, and long-waiting requests are protected.",
        "<b>The effect.</b> On real GPUs RO-S cut p95 latency by 18% against ECT and 20% against GoodServe (2,000 requests, separable), cut p99 by 40%, "
        "and had the best p95, p99, mean and SLO in every GPU run. In simulation it passes all 13 fresh-seed checks."],
}

ZH["v_title"] = "一分钟看懂 RO-S"
ZH["v_sub"] = "五个组件、一次决策、实际效果"
ZH["console_h"] = "自己逐步查看真实的决策"
ZH_T["v"] = {
    "t": ["五个组件，一条流水线", "问题场景", "① 预测回复长度", "② 估计完成时间 · ③ 护栏", "④ 推演未来，选出设备", "⑤ 放进等待队列", "实际效果"],
    "chips": ["流水线", "场景", "长度预测", "估计 + 护栏", "推演", "插队", "效果"],
    "nodes": ["新请求", "长度|预测器", "完成时间|估计器", "护栏", "推演|规划器", "队列|安排器", "设备"],
    "subs": ["prompt|到达", "embedding →|回复长度", "排队工作|+ 服务时间", "只留最优|25% 以内", "16 种未来 ×|20 个请求",
             "最多插到|一个前面", "完整执行|这个请求"],
    "params": "β = 0.25 · K = 16 · H = 20 · q = 4 · m = 1",
    "setting": "每台设备都跑同一个模型，但 decode 速度相差 11 倍，回复长度从 5 到 1,000 个 token 不等。",
    "req": "请求 #{id}", "ptok": "prompt {p} 个 token", "emb": "prompt 的 embedding（冻结模型）", "tokens": "预测的回复 token 数",
    "same": "贪心解码下每台设备生成的回复相同，所以一个预测值就能给三台设备定价（实际：{l} 个 token）。",
    "queued": "排队 {s} s", "pruned": "已剪除", "guard": "1.25 × 最优 = {s} s",
    "ifSent": "若发往 {d}", "ectPick": "ECT 的选择", "future": "一个采样未来：后 {h} 个请求按 ECT 放置",
    "futCost": "{k} 个未来 · Σ 完成时间²", "mean": "均值 {v}", "lowest": "最低 → 选中",
    "queueOf": "选定设备后，{d} 的等待队列", "running": "正在运行",
    "qgain": "新请求提前 {s} 秒完成", "qcost": "#{id} 多等 {s} 秒（它已经等了 {a} 秒）",
    "qkeep": "插队让排队请求付出的比省下的多，所以新请求排到队尾。",
    "aging": "代价按（已等时间 + 剩余时间）的 4 次方增长，等得久的请求不会被插队。",
    "toy": "这条玩具 trace（60 个请求，混合集群）", "real": "真机 GPU（T4、L4A、L4B），2,000 个请求", "meanL": "均值",
    "badge1": "p95 比 ECT 低 18%", "badge1s": "真机 GPU，统计上可区分 · p99 低 40% · 每组 GPU 测试都最好",
    "badge2": "仿真：13 项全新种子检验全部通过 · p95 比 ECT 低 6–23%",
    "caps": [
        "RO-S 由五个小组件组成。每个新请求都依次经过这五步，整个决策大约 50–80 毫秒，主要花在算 embedding 上。",
        "每台设备都运行同一个模型，但 T4 GPU 的 decode 速度大约是最慢 CPU 的 11 倍，回复长度从几个 token 到上千个不等。请求放在哪台设备、排在第几位，决定了它要等多久。",
        "<b>长度预测器</b>：一个小的回归模型读取 prompt 的 embedding，预测回复会有多少个 token。贪心解码下回复在每台设备上都一样，"
        "所以用 prompt ÷ prefill 速度 + token 数 ÷ decode 速度，就能算出它在每台设备上的服务时间。",
        "<b>完成时间估计器</b>把每台设备已排队的工作加上新请求的服务时间。<em>ECT</em> 到这一步就结束，直接选最早完成的设备。"
        "<b>护栏</b>只保留估计值在最优 25% 以内的设备，这样长度预测出错时，也不会把请求推到明显更慢的设备上。",
        "<b>推演规划器</b>：对每台候选设备，想象接下来 20 个请求的 16 种可能未来（从训练流量中抽样，按 ECT 放置），把完成时间的平方加起来，"
        "平均值最低的设备胜出。这里它把更快的队列留给了接下来的请求。",
        "<b>队列安排器</b>：在选中设备的等待队列里，新请求最多可以插到一个排队请求前面，而且只在能降低代价时才插。正在运行的请求永远不会被打断，等得久的请求受保护。",
        "<b>实际效果</b>：真机 GPU 上，RO-S 的 p95 比 ECT 低 18%、比 GoodServe 低 20%（2,000 个请求，统计上可区分），p99 低 40%，"
        "而且每一组 GPU 测试中 p95、p99、均值和 SLO 都最好。仿真中 13 项全新种子检验全部通过。"],
}


EN["main_h3"] = "Main results: every method, every metric (real hardware)"
EN["main_sub"] = ("Recomputed from the raw request logs (compile_main_table.py). Latency in seconds from scheduled arrival to the "
                  "last token; SLO = share finished within 25 s; decision = router decision time p50 / p95 in ms. Best value per "
                  "column in bold. The last column is RO-S's p95 change against that method with the paired 50-request block "
                  "rule.")
ZH["main_h3"] = "主结果表：所有方法 × 所有指标（真机）"
ZH["main_sub"] = ("由原始请求日志重新计算（compile_main_table.py）。延迟单位为秒，从计划到达到最后一个 token；SLO = 25 秒内完成的比例；"
                  "决策 = router 决策时间 p50 / p95（毫秒）。每列最优值加粗。最后一列是 RO-S 相对该方法的 p95 变化及 50 请求分块判定。")
EN_T.update({
    "mainOrder": ["gpu_fixed_pooled", "gpu_fixed_t1", "gpu_join", "gpu_leave", "mixed_fixed", "cpu_fixed"],
    "mainLab": {"gpu_fixed_pooled": "GPU fleet (T4, L4A, L4B), fixed — two traces pooled", "gpu_fixed_t1": "GPU fleet, fixed — trace 1, all methods",
                "gpu_join": "GPU fleet — L4B joins at request 500", "gpu_leave": "GPU fleet — L4B leaves at request 500",
                "mixed_fixed": "Mixed fleet (T4, C2, C3), fixed", "cpu_fixed": "CPU fleet (C1, C2, C3), fixed — run before RO-S existed"},
    "mainN": "{n} requests", "mainMethod": "Method", "mainMean": "mean", "mainSlo": "SLO", "mainDec": "decision ms",
    "mainVs": "RO-S vs this (p95)", "noRos": "RO-S not run",
    "verd": {"RO-S better": "<b>RO-S better</b>", "RO-S worse": "RO-S worse", "n.s.": "not separable"},
    "mainNote": ("Methods with ~750 ms decision p95 include the embedding call for the length predictor (p50 about 50–80 ms). "
                 "CPU fleet: RO-S has not been run yet."),
})
ZH_T.update({
    "mainOrder": EN_T["mainOrder"],
    "mainLab": {"gpu_fixed_pooled": "GPU 集群（T4、L4A、L4B），固定——两条 trace 合并", "gpu_fixed_t1": "GPU 集群，固定——trace 1，全部方法",
                "gpu_join": "GPU 集群——第 500 个请求时 L4B 加入", "gpu_leave": "GPU 集群——第 500 个请求时 L4B 离开",
                "mixed_fixed": "混合集群（T4、C2、C3），固定", "cpu_fixed": "CPU 集群（C1、C2、C3），固定——在 RO-S 出现之前测的"},
    "mainN": "{n} 个请求", "mainMethod": "方法", "mainMean": "均值", "mainSlo": "SLO", "mainDec": "决策 ms",
    "mainVs": "RO-S 对该方法（p95）", "noRos": "未测 RO-S",
    "verd": {"RO-S better": "<b>RO-S 更好</b>", "RO-S worse": "RO-S 更差", "n.s.": "分不出高下"},
    "mainNote": "决策 p95 约 750 毫秒的方法包含长度预测器的 embedding 调用（p50 约 50–80 毫秒）。CPU 集群尚未测 RO-S。",
})


EN.update({"abl_h3": "Ablation: what each component of RO-S contributes (simulation)",
           "abl_sub": "Fresh seeds 1171/1181, all 13 fleet × scenario combinations, 48 cells each. Each value is the median change "
                      "against ECT (ridge estimates); the second column is the median over the 13 combinations, the others pool all "
                      "624 cells. Negative is better.",
           "abl_c0": "Variant", "abl_c1": "What it adds", "abl_c2": "p95 vs ECT", "abl_load": "load",
           "abl_note": "Information alone barely helps (−0.9%); queue placement alone gives −6.4% and guarded rollout alone −7.4%; "
                       "together they give −11.2% with the best tail of any online variant (p99 −7.0%). The guard and the one-overtake "
                       "limit trade a little p95 under heavy churn for a better p99. Gains grow with load. Perfect length prediction "
                       "would add about 5 more points."})
ZH.update({"abl_h3": "消融实验：RO-S 每个组件各贡献多少（仿真）",
           "abl_sub": "全新种子 1171/1181，全部 13 个集群 × 场景组合，每个 48 个单元。数值为相对 ECT（ridge 估计）的中位数变化；"
                      "第二列是 13 个组合的中位数，其余列合并全部 624 个单元。负数表示更好。",
           "abl_c0": "变体", "abl_c1": "新加了什么", "abl_c2": "p95 对 ECT", "abl_load": "负载",
           "abl_note": "只换信息几乎没用（−0.9%）；只加插队得到 −6.4%，只加带护栏的推演得到 −7.4%；两者结合得到 −11.2%，"
                       "并且尾部是所有在线变体中最好的（p99 −7.0%）。护栏和“最多插一个”的限制，用重度进出场景下少量 p95，换来了更好的 p99。"
                       "收益随负载增加而增大。长度预测完全准确的话，还能再好约 5 个百分点。"})
EN_T["abl"] = {"a_gs": ["GoodServe", "external baseline (SLO-aware weakest feasible device)"],
               "a_ecte": ["ECT + embedding", "the embedding length predictor, same one-step rule"],
               "a_ects": ["ECT + queue", "ECT's device plus RO-S queue placement, no rollout"],
               "a_roe": ["RO-E", "rollout over all devices, no guard, FIFO queues"],
               "a_rog": ["RO-G", "rollout + 25% guard, FIFO queues"],
               "a_rosu": ["RO-S, unlimited", "RO-G + queue placement with no overtake limit"],
               "a_ros": ["RO-S", "RO-G + queue placement, overtake at most one (final)"],
               "a_or": ["RO-S, true lengths", "upper bound: RO-S with oracle service times"]}
ZH_T["abl"] = {"a_gs": ["GoodServe", "外部基线（满足 SLO 的最弱设备）"],
               "a_ecte": ["ECT + embedding", "换成 embedding 长度预测，规则仍是单步"],
               "a_ects": ["ECT + 插队", "ECT 选设备，加上 RO-S 的队列安排，不推演"],
               "a_roe": ["RO-E", "对所有设备推演，不加护栏，队列先进先出"],
               "a_rog": ["RO-G", "推演 + 25% 护栏，队列先进先出"],
               "a_rosu": ["RO-S，不限插队", "RO-G + 队列安排，不限插队次数"],
               "a_ros": ["RO-S", "RO-G + 队列安排，最多插一个（最终方法）"],
               "a_or": ["RO-S，真实长度", "上界：RO-S 使用真实服务时间"]}


def render(strings, t, out):
    html = (HERE / "template.html").read_text(encoding="utf-8")
    core = "\n".join(line for line in (HERE / "core.js").read_text(encoding="utf-8").splitlines()
                     if not line.startswith("if(typeof module"))
    # Table as published (old method ids); Phase2/results/main-table.json is the current one.
    main = json.loads((HERE.parent.parent / "Phase2" / "archive" / "old-results" / "main-table.json").read_text(encoding="utf-8"))
    html = html.replace("{{CORE}}", core).replace("{{TALLY}}", json.dumps(TALLY)).replace("{{MAIN}}", json.dumps(main))
    html = html.replace("{{T_JSON}}", json.dumps(t, ensure_ascii=False))
    for k, v in strings.items():
        html = html.replace("{{" + k + "}}", v)
    left = [p for p in html.split("{{")[1:]]
    if left:
        raise ValueError("unfilled placeholders: " + ", ".join(p.split("}}")[0] for p in left))
    (HERE / out).write_text(html, encoding="utf-8")


if __name__ == "__main__":
    render(EN, EN_T, "index.html")
    render(ZH, ZH_T, "index.zh.html")
    print("built index.html and index.zh.html")
