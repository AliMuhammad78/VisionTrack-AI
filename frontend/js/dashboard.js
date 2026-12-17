"use strict";

const $ = id => document.getElementById(id);

const state = {
    run: null,
    image: null,
    points: [],
    confirmed: false,
    busy: false,
    stage: 1,
    modelsReady: false,
    finished: false
};

const canvas = $("gate-canvas");
const ctx = canvas.getContext("2d");

const text = (id, value) => {
    $(id).textContent = value;
};

const base = () =>
    `/api/runs/${encodeURIComponent(state.run.run_id)}`;


/* ==============================
   API COMMUNICATION
============================== */

async function api(url, options = {}) {

    const response = await fetch(url, {
        ...options,
        cache: "no-store"
    });

    let data;

    try {
        data = await response.json();
    } catch {
        throw new Error(
            `Unexpected response (HTTP ${response.status})`
        );
    }

    if (!response.ok) {

        const detail = data.detail;

        throw new Error(
            typeof detail === "string"
                ? detail
                : Array.isArray(detail)
                    ? detail.map(x => x.msg).join("; ")
                    : `HTTP ${response.status}`
        );
    }

    return data;
}


/* ==============================
   NOTIFICATIONS AND WORKFLOW
============================== */

function notice(message, type = "info") {

    const n = $("notice");

    n.hidden = !message;
    n.className = `notice ${type}`;
    n.textContent = message;
}


function stage(n) {

    state.stage = n;

    for (let i = 1; i <= 4; i++) {

        const el = $(`step${i}`);

        el.classList.toggle("active", i === n);
        el.classList.toggle("done", i < n);

        if (i === n) {
            el.setAttribute("aria-current", "step");
        } else {
            el.removeAttribute("aria-current");
        }
    }
}


function controls() {

    const editable =
        !!state.image &&
        !!state.run &&
        !state.busy &&
        !state.finished;

    $("upload-btn").disabled =
        state.busy ||
        !state.modelsReady ||
        !$("model-name").value;

    for (const id of [
        "video-file",
        "camera-name",
        "model-name"
    ]) {
        $(id).disabled = state.busy;
    }

    $("suggest-btn").disabled = !editable;

    $("reset-btn").disabled =
        !editable || !state.points.length;

    $("swap-btn").disabled =
        !editable || state.points.length !== 4;

    $("save-btn").disabled =
        !editable ||
        state.points.length !== 4 ||
        state.confirmed;

    $("process-btn").disabled =
        !editable || !state.confirmed;

    canvas.style.cursor =
        editable ? "crosshair" : "default";

    const label = $("gate-status");

    label.textContent = state.confirmed
        ? "Confirmed"
        : state.points.length === 4
            ? "Review required"
            : state.points.length
                ? "Drawing"
                : "Not set";

    label.classList.toggle(
        "confirmed",
        state.confirmed
    );
}


function setBusy(value) {
    state.busy = value;
    controls();
}


function setLink(id, url) {

    const a = $(id);

    if (url) {

        a.href = url;
        a.classList.remove("disabled");
        a.removeAttribute("aria-disabled");
        a.removeAttribute("tabindex");

    } else {

        a.removeAttribute("href");
        a.classList.add("disabled");
        a.setAttribute("aria-disabled", "true");
        a.tabIndex = -1;
    }
}


/* ==============================
   RESET RESULTS
============================== */

function emptyTable(message) {

    const tr = document.createElement("tr");
    const td = document.createElement("td");

    td.colSpan = 5;
    td.className = "empty-cell";
    td.textContent = message;

    tr.append(td);

    $("events-body").replaceChildren(tr);
}


function clearResults() {

    for (const id of [
        "entries",
        "exits",
        "total",
        "net",
        "donut-total",
        "entry-percent",
        "exit-percent"
    ]) {
        text(id, "—");
    }

    $("donut").style.background = "";

    const video = $("processed-video");

    video.pause();
    video.removeAttribute("src");
    video.load();
    video.hidden = true;

    $("video-empty").hidden = false;

    text(
        "video-note",
        "Video playback is available after processing; not a live stream."
    );

    text(
        "results-caption",
        "Complete a processing session to view results."
    );

    text("event-count", "0 events");

    $("traffic-chart").className = "chart-placeholder";

    text("traffic-chart", "No completed run yet.");

    emptyTable("No results yet.");

    setLink("csv-link", null);
    setLink("video-link", null);
}


/* ==============================
   LOAD AVAILABLE MODELS
============================== */

async function loadModels() {

    try {

        const data = await api("/api/models");

        const select = $("model-name");

        select.replaceChildren();

        const names = {
            pretrained: "Pretrained YOLO26n (default)",
            finetuned: "Fine-tuned YOLO26n (custom)"
        };

        for (const model of data.models) {

            const option = new Option(
                (names[model.id] || model.id) +
                (model.available ? "" : " — unavailable"),
                model.id
            );

            option.disabled = !model.available;

            select.append(option);
        }

        const chosen =
            data.models.find(
                m => m.id === data.default && m.available
            ) ||
            data.models.find(m => m.available);

        select.value = chosen ? chosen.id : "";

        state.modelsReady = !!chosen;

        $("connection").className = "connection online";

        $("connection").innerHTML =
            '<span class="dot"></span> API connected';

        if (!chosen) {
            notice("No available model weights.", "error");
        }

    } catch (err) {

        $("connection").className = "connection offline";

        $("connection").innerHTML =
            '<span class="dot"></span> API unavailable';

        notice(
            `Cannot connect to VisionTrack API: ${err.message}`,
            "error"
        );

    } finally {
        controls();
    }
}


$("model-name").addEventListener("change", () => {

    text(
        "model-hint",
        $("model-name").value === "finetuned"
            ? "Custom model trained on your 306 training images."
            : "Pretrained model is our preferred default based on development results."
    );

    controls();
});


/* ==============================
   GATE DRAWING
============================== */

function draw() {

    if (!state.image) return;

    ctx.drawImage(
        state.image,
        0,
        0,
        canvas.width,
        canvas.height
    );

    const unit = Math.max(
        1,
        Math.min(canvas.width, canvas.height) / 330
    );

    const colors = ["#ff4a4a", "#35e59b"];

    for (let line = 0; line < 2; line++) {

        const a = state.points[line * 2];
        const b = state.points[line * 2 + 1];

        if (!a) continue;

        const xy = p => [
            p[0] * (canvas.width - 1),
            p[1] * (canvas.height - 1)
        ];

        const [x1, y1] = xy(a);

        // Draw completed gate line
        if (b) {

            const [x2, y2] = xy(b);

            ctx.beginPath();
            ctx.moveTo(x1, y1);
            ctx.lineTo(x2, y2);

            ctx.lineCap = "round";

            ctx.strokeStyle = "#152438";
            ctx.lineWidth = 5 * unit;
            ctx.stroke();

            ctx.strokeStyle = colors[line];
            ctx.lineWidth = 3 * unit;
            ctx.stroke();
        }

        // Draw endpoints and labels
        for (const [i, p] of [a, b].entries()) {

            if (!p) continue;

            const [x, y] = xy(p);

            ctx.beginPath();

            ctx.arc(
                x,
                y,
                5 * unit,
                0,
                Math.PI * 2
            );

            ctx.fillStyle = colors[line];
            ctx.fill();

            ctx.strokeStyle = "#152438";
            ctx.lineWidth = 1.5 * unit;
            ctx.stroke();

            ctx.font = `bold ${12 * unit}px system-ui`;
            ctx.textBaseline = "bottom";

            const label = `${line ? "B" : "A"}${i + 1}`;

            const tx = Math.max(
                2 * unit,
                Math.min(
                    x + 7 * unit,
                    canvas.width -
                    ctx.measureText(label).width -
                    2 * unit
                )
            );

            const ty = Math.max(
                15 * unit,
                y - 5 * unit
            );

            ctx.lineWidth = 3 * unit;
            ctx.strokeStyle = "#14273f";

            ctx.strokeText(label, tx, ty);

            ctx.fillStyle = "#ffffff";
            ctx.fillText(label, tx, ty);
        }
    }
}


function applyLines(lines) {

    state.points = lines
        ? lines.flat().map(p => [
            Number(p[0]),
            Number(p[1])
        ])
        : [];

    state.confirmed = false;

    draw();
    controls();
}


function gateHelp() {

    const labels = [
        "Click A1: first point of the outer line.",
        "Click A2: second point of the outer line.",
        "Click B1: first point of the inner line.",
        "Click B2: second point of the inner line.",
        "Review both lines, then confirm. Use Redraw or Swap A/B to correct them."
    ];

    text("gate-help", labels[state.points.length]);
}


/* ==============================
   MANUAL GATE CALIBRATION
============================== */

canvas.addEventListener("click", event => {

    if (
        state.busy ||
        state.finished ||
        !state.image ||
        state.points.length >= 4
    ) {
        return;
    }

    const r = canvas.getBoundingClientRect();

    const x = Math.max(
        0,
        Math.min(
            1,
            ((event.clientX - r.left) / r.width) *
            canvas.width / (canvas.width - 1)
        )
    );

    const y = Math.max(
        0,
        Math.min(
            1,
            ((event.clientY - r.top) / r.height) *
            canvas.height / (canvas.height - 1)
        )
    );

    state.points.push([x, y]);

    state.confirmed = false;

    draw();
    gateHelp();
    controls();
});


$("reset-btn").addEventListener("click", () => {

    applyLines(null);

    stage(2);

    gateHelp();

    text(
        "process-label",
        "Ready after gate confirmation"
    );

    notice(
        "Draw the outer line first, then the inner line."
    );
});


$("swap-btn").addEventListener("click", () => {

    if (state.points.length !== 4) return;

    state.points = [
        ...state.points.slice(2),
        ...state.points.slice(0, 2)
    ];

    state.confirmed = false;

    stage(2);

    draw();
    controls();
    gateHelp();

    text(
        "process-label",
        "Ready after gate confirmation"
    );

    notice(
        "Direction swapped. Confirm the revised gate."
    );
});


/* ==============================
   VIDEO PREVIEW
============================== */

async function loadPreview() {

    const img = new Image();

    img.src = `${base()}/preview`;

    await img.decode();

    state.image = img;

    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;

    $("preview-empty").hidden = true;
    $("preview-wrap").hidden = false;

    draw();

    const gate = await api(`${base()}/gate`);

    applyLines(gate.lines);

    gateHelp();

    notice(
        gate.calibrated
            ? "Saved camera gate loaded. Verify it matches the actual passage, then confirm."
            : "Preview ready. Draw two lines or request an automatic suggestion.",
        "success"
    );
}


/* ==============================
   VIDEO UPLOAD
============================== */

$("upload-form").addEventListener(
    "submit",
    async event => {

        event.preventDefault();

        if (state.busy) return;

        const file = $("video-file").files[0];

        if (!file) return;

        if (
            file.size > 500 * 1024 * 1024 ||
            file.size === 0
        ) {

            notice(
                "Select a non-empty video of at most 500 MB.",
                "error"
            );

            return;
        }

        if (!/\.(mp4|avi|mov|webm)$/i.test(file.name)) {

            notice("Unsupported video format.", "error");

            return;
        }

        const form = new FormData();

        form.append("video", file);

        form.append(
            "model_name",
            $("model-name").value
        );

        form.append(
            "camera_name",
            $("camera-name").value.trim()
        );

        setBusy(true);

        notice("Uploading video...");

        text("upload-btn", "Uploading...");

        try {

            const run = await api("/api/upload", {
                method: "POST",
                body: form
            });

            state.run = run;
            state.image = null;
            state.points = [];
            state.confirmed = false;
            state.finished = false;

            clearResults();

            $("preview-empty").hidden = false;
            $("preview-wrap").hidden = true;
            $("run-card").hidden = false;

            text("run-video", run.video_name);

            text(
                "run-meta",
                `${run.camera_name} · ${run.model_name} · ${run.size_mb} MB`
            );

            text("run-id", run.run_id);

            text(
                "process-label",
                "Ready after gate confirmation"
            );

            text(
                "process-hint",
                "Processing runs on your local GPU. Results appear when it finishes."
            );

            stage(2);

            await loadPreview();

        } catch (err) {

            notice(
                `Upload or preview failed: ${err.message}`,
                "error"
            );

        } finally {

            text("upload-btn", "Upload video");

            setBusy(false);
        }
    }
);


/* ==============================
   AUTOMATIC GATE SUGGESTION
============================== */

$("suggest-btn").addEventListener("click", async () => {

    setBusy(true);

    text("suggest-btn", "Analyzing...");

    notice(
        "Analyzing pedestrian trajectories on the GPU..."
    );

    try {

        const data = await api(
            `${base()}/suggest-gate`,
            { method: "POST" }
        );

        if (data.suggested) {

            applyLines(data.lines);

            stage(2);

            gateHelp();

            text(
                "process-label",
                "Ready after gate confirmation"
            );

            notice(
                "Gate suggested. Confirm only if it covers the intended entrance and the A/B direction is correct."
            );

        } else {

            notice(
                data.message ||
                "No reliable suggestion. Draw the gate manually."
            );
        }

    } catch (err) {

        notice(
            `Suggestion failed: ${err.message}`,
            "error"
        );

    } finally {

        text("suggest-btn", "Suggest gate");

        setBusy(false);
    }
});


/* ==============================
   SAVE CONFIRMED GATE
============================== */

$("save-btn").addEventListener("click", async () => {

    if (state.points.length !== 4) return;

    setBusy(true);

    try {

        const saved = await api(`${base()}/gate`, {

            method: "PUT",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                line_a: state.points.slice(0, 2),
                line_b: state.points.slice(2)
            })
        });

        applyLines(saved.lines);

        state.confirmed = true;

        draw();

        stage(3);

        text(
            "gate-help",
            "Gate confirmed. A → B counts an entry; B → A counts an exit."
        );

        text(
            "process-label",
            "Gate confirmed. Ready to process."
        );

        notice("Gate saved successfully.", "success");

    } catch (err) {

        notice(
            `Gate not saved: ${err.message}`,
            "error"
        );

    } finally {
        setBusy(false);
    }
});


/* ==============================
   PROCESSING STATUS
============================== */

const sleep = ms => new Promise(
    resolve => setTimeout(resolve, ms)
);


async function resolveStatus() {

    let status = await api(base());

    while (status.status === "processing") {

        text(
            "process-label",
            "Processing on GPU..."
        );

        await sleep(2000);

        status = await api(base());
    }

    return status;
}


/* ==============================
   START VIDEO PROCESSING
============================== */

$("process-btn").addEventListener("click", async () => {

    if (!state.confirmed || state.busy) return;

    setBusy(true);

    stage(3);

    text("process-btn", "Processing...");
    text("process-label", "Processing on GPU...");

    notice(
        "Processing video. Keep the server running; longer recordings require more time."
    );

    try {

        let result;

        try {

            result = await api(
                `${base()}/process`,
                { method: "POST" }
            );

        } catch (err) {

            const status = await resolveStatus();

            if (status.status !== "completed") {
                throw new Error(
                    status.error || err.message
                );
            }

            result = status;
        }

        if (result.status !== "completed") {
            throw new Error("Processing did not complete.");
        }

        state.finished = true;

        stage(4);

        text(
            "process-label",
            "Processing completed"
        );

        text(
            "process-hint",
            result.processed_frames != null
                ? `${result.processed_frames} frames processed · ${result.distinct_track_ids} observed track IDs (not unique people)`
                : "Video processing completed successfully."
        );

        await showResults();

        notice(
            "Processing complete. Your video and analytics are ready.",
            "success"
        );

        $("results").scrollIntoView({
            behavior: "smooth",
            block: "start"
        });

    } catch (err) {

        notice(
            `Processing or results error: ${err.message}. Check the server terminal. If the run failed, upload a new session.`,
            "error"
        );

        if (!state.finished) {

            text(
                "process-label",
                "Processing did not complete"
            );

            try {

                const status = await api(base());

                if (
                    status.status === "failed" ||
                    status.status === "processing"
                ) {
                    state.finished = true;
                }

            } catch {
                // Server unavailable
            }
        }

    } finally {

        text(
            "process-btn",
            state.finished
                ? "Session finished"
                : "Start processing"
        );

        setBusy(false);
    }
});


/* ==============================
   DISPLAY ANALYTICS
============================== */

async function showResults() {

    const url = base();

    setLink("csv-link", `${url}/export`);

    setLink("video-link", `${url}/video`);

    const video = $("processed-video");

    video.src = `${url}/video`;

    video.hidden = false;

    $("video-empty").hidden = true;

    const [analytics, events] = await Promise.all([

        api(`${url}/analytics`),

        api(`${url}/events`)
    ]);

    text("entries", analytics.entries);
    text("exits", analytics.exits);

    text("total", analytics.total_crossings);

    text("net", analytics.net_flow);

    text("donut-total", analytics.total_crossings);

    const ep = analytics.distribution.entries_percent;
    const xp = analytics.distribution.exits_percent;

    text("entry-percent", `${ep}%`);
    text("exit-percent", `${xp}%`);

    $("donut").style.background =
        analytics.total_crossings

            ? `conic-gradient(
                var(--entry) 0% ${ep}%,
                var(--exit) ${ep}% 100%
            )`

            : "#e6edf4";

    text(
        "results-caption",
        `${state.run.video_name} · ${state.run.model_name}`
    );

    drawTraffic(
        analytics.traffic_over_time,
        analytics.interval_seconds
    );

    renderEvents(events.events);
}


$("processed-video").addEventListener("error", () => {

    if (
        state.finished &&
        $("processed-video").getAttribute("src")
    ) {

        text(
            "video-note",
            "Video playback unavailable. Check FFmpeg and the server terminal; analytics may still be available."
        );
    }
});


/* ==============================
   CROSSING EVENTS AND SNAPSHOTS
============================== */

function renderEvents(events) {

    text("event-count", `${events.length} events`);

    if (!events.length) {

        emptyTable("No crossing events recorded.");

        return;
    }

    const fragment = document.createDocumentFragment();

    for (const e of events) {

        const tr = document.createElement("tr");

        const type = document.createElement("td");

        const pill = document.createElement("span");

        pill.className = `event-pill ${
            e.event_type === "ENTRY"
                ? "event-entry"
                : "event-exit"
        }`;

        pill.textContent = e.event_type;

        type.append(pill);

        tr.append(type);

        for (const value of [
            e.track_id,
            `${Number(e.video_time_s).toFixed(2)} s`,
            e.frame_number
        ]) {

            const td = document.createElement("td");

            td.textContent = value;

            tr.append(td);
        }

        const td = document.createElement("td");

        if (e.snapshot_url) {

            const a = document.createElement("a");

            const img = document.createElement("img");

            a.href = e.snapshot_url;
            a.target = "_blank";
            a.rel = "noopener";

            a.className = "snapshot-link";

            img.src = e.snapshot_url;

            img.alt =
                `${e.event_type} event, track ${e.track_id}`;

            img.loading = "lazy";
            img.className = "snapshot";

            img.addEventListener("error", () => {
                a.textContent = "Open snapshot";
            });

            a.append(img);

            td.append(a);

        } else {

            td.textContent = "Not available";
        }

        tr.append(td);

        fragment.append(tr);
    }

    $("events-body").replaceChildren(fragment);
}


/* ==============================
   TRAFFIC CHART (SVG)
============================== */

function drawTraffic(buckets, interval) {

    const host = $("traffic-chart");

    host.replaceChildren();

    if (!buckets.length) {

        host.className = "chart-placeholder";

        host.textContent =
            "No crossings recorded in this video.";

        return;
    }

    host.className = "chart-scroll";

    // Include empty intervals between recorded events

    const map = new Map(
        buckets.map(b => [b.start_s, b])
    );

    const maxStart = Math.max(...map.keys());

    const n = Math.floor(maxStart / interval) + 1;

    const aggregate = Math.max(
        1,
        Math.ceil(n / 180)
    );

    const step = interval * aggregate;

    const data = Array.from(
        { length: Math.ceil(n / aggregate) },
        (_, i) => ({
            start_s: i * step,
            entries: 0,
            exits: 0
        })
    );

    for (const b of buckets) {

        const bin = data[
            Math.floor(b.start_s / step)
        ];

        bin.entries += b.entries;
        bin.exits += b.exits;
    }

    const W = Math.max(600, data.length * 18 + 70);

    const H = 205;

    const left = 38;
    const top = 12;
    const bottom = 34;

    const ph = H - top - bottom;
    const pw = W - left - 12;

    const group = pw / data.length;

    const max = Math.max(
        1,
        ...data.flatMap(b => [b.entries, b.exits])
    );

    const tick = Math.max(1, Math.ceil(max / 4));

    const limit = Math.ceil(max / tick) * tick;

    const ns = "http://www.w3.org/2000/svg";

    const svg = document.createElementNS(ns, "svg");

    svg.setAttribute(
        "viewBox",
        `0 0 ${W} ${H}`
    );

    svg.setAttribute("class", "chart-svg");

    svg.style.minWidth = `${Math.min(W, 1800)}px`;

    svg.setAttribute("role", "img");

    svg.setAttribute(
        "aria-label",
        `Entries and exits per ${step} seconds`
    );

    // Helper function for SVG elements

    const add = (tag, attrs, value) => {

        const el = document.createElementNS(ns, tag);

        for (const [k, v] of Object.entries(attrs)) {
            el.setAttribute(k, v);
        }

        if (value !== undefined) {
            el.textContent = value;
        }

        svg.append(el);

        return el;
    };

    // Draw horizontal grid lines

    for (let v = 0; v <= limit; v += tick) {

        const y = top + ph * (1 - v / limit);

        add("line", {
            x1: left,
            y1: y,
            x2: W - 12,
            y2: y,
            stroke: "#dce4ed",
            "stroke-width": 1
        });

        add("text", {
            x: left - 8,
            y: y + 4,
            "text-anchor": "end"
        }, v);
    }

    const bw = Math.min(24, group * 0.29);

    const labelEvery = Math.max(
        1,
        Math.ceil(data.length / 10)
    );

    // Draw entry and exit bars

    data.forEach((b, i) => {

        const x = left + group * (i + 0.5);

        [b.entries, b.exits].forEach((v, j) => {

            const h = ph * v / limit;

            const rect = add("rect", {

                x: x + (j ? 2 : -bw - 2),

                y: top + ph - h,

                width: bw,

                height: h,

                rx: 2,

                fill: j ? "#c34542" : "#087e69"
            });

            const title = document.createElementNS(
                ns,
                "title"
            );

            title.textContent =
                `${b.start_s}–${b.start_s + step}s: ${v} ${j ? "exits" : "entries"}`;

            rect.append(title);
        });

        if (i % labelEvery === 0) {

            add("text", {

                x,

                y: H - 12,

                "text-anchor": "middle"

            }, `${b.start_s}s`);
        }
    });

    host.append(svg);

    const caption = document.createElement("p");

    caption.className = "hint";

    caption.textContent =
        `${step}-second bins through the last recorded event interval. Trailing intervals without crossings are not supplied by the API.`;

    host.append(caption);
}


/* ==============================
   INITIALIZE DASHBOARD
============================== */

clearResults();

stage(1);

loadModels();