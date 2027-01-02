"""Read-only public pool dashboard (stdlib HTML, no external assets)."""
from __future__ import annotations

import base64
import hashlib
import re

DASHBOARD_STYLE = """
:root { color-scheme: dark; --bg:#0f1419; --card:#1a222c; --line:#2c3846; --text:#e8eef4; --muted:#93a4b5; --accent:#6cb6ff; --ok:#3dd68c; --warn:#f0c14d; --bad:#ff7b72; }
* { box-sizing: border-box; }
body { margin:0; font:15px/1.45 system-ui,sans-serif; background:var(--bg); color:var(--text); }
header, main { max-width:1100px; margin:0 auto; padding:20px; }
h1 { margin:0 0 8px; font-size:1.6rem; }
h2 { margin:0 0 12px; font-size:1.1rem; }
p, .muted { color:var(--muted); }
a { color:var(--accent); }
.grid { display:grid; gap:16px; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); }
.card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px; }
.stat { font-size:1.4rem; font-weight:650; }
table { width:100%; border-collapse:collapse; }
th, td { text-align:left; padding:8px 6px; border-bottom:1px solid var(--line); vertical-align:top; }
th { color:var(--muted); font-weight:600; }
.badge { display:inline-block; padding:2px 8px; border-radius:999px; border:1px solid var(--line); margin:0 6px 6px 0; }
.ok { color:var(--ok); } .warn { color:var(--warn); } .bad { color:var(--bad); }
svg { width:100%; height:220px; background:#121820; border-radius:8px; }
.links { display:flex; flex-wrap:wrap; gap:12px; }
.stack { margin-top:16px; }
""".strip()

DASHBOARD_SCRIPT = r"""
(function () {
  var SVG_NS = "http://www.w3.org/2000/svg";
  var POLL_MS = 8000;

  function coordinatorPrefix() {
    var path = window.location.pathname || "/";
    if (path.length > 1 && path.charAt(path.length - 1) === "/") {
      path = path.slice(0, -1);
    }
    if (path === "/dashboard" || path.slice(-10) === "/dashboard") {
      path = path.slice(0, -10);
    }
    if (path === "/" || path === "") {
      return "";
    }
    return path;
  }

  function apiUrl(suffix) {
    return coordinatorPrefix() + suffix;
  }

  function el(tag, attrs, text) {
    var node = document.createElement(tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (key) {
        node.setAttribute(key, attrs[key]);
      });
    }
    if (text !== undefined && text !== null) {
      node.textContent = String(text);
    }
    return node;
  }

  function svgEl(tag, attrs) {
    var node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (key) {
        node.setAttribute(key, attrs[key]);
      });
    }
    return node;
  }

  function clear(node) {
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function fmt(value, digits) {
    if (value === null || value === undefined || value === "") {
      return "n/a";
    }
    var num = Number(value);
    if (!isFinite(num)) {
      return String(value);
    }
    return num.toFixed(digits == null ? 4 : digits);
  }

  function textOrNa(value) {
    if (value === null || value === undefined || value === "") {
      return "n/a";
    }
    return String(value);
  }

  function setText(id, value) {
    var node = document.getElementById(id);
    if (node) {
      node.textContent = textOrNa(value);
    }
  }

  function badgeClass(verdict) {
    var text = String(verdict || "").toUpperCase();
    if (text === "PASS" || text === "OK" || text === "ACCEPT") {
      return "badge ok";
    }
    if (text === "SUSPECT" || text === "FAIL" || text === "REJECT") {
      return "badge bad";
    }
    return "badge warn";
  }

  function getJson(suffix) {
    return fetch(apiUrl(suffix), {
      method: "GET",
      credentials: "omit",
      cache: "no-store",
      headers: { Accept: "application/json" }
    }).then(function (resp) {
      if (!resp.ok) {
        throw new Error("request failed");
      }
      return resp.json();
    });
  }

  function renderSummary(status) {
    var active = status.active_rounds || [];
    var recent = status.recent_rounds || [];
    var latest = recent.length ? recent[0] : null;
    setText("stat-credits", status.total_diloco_credits);
    setText("stat-active", active.length);
    setText("stat-rounds", recent.length);
    setText("stat-model", latest ? latest.model_id : status.model_id);
    setText("stat-campaign", latest ? latest.campaign_id : "n/a");
    setText("stat-round", latest ? ("#" + latest.round_id + " / idx " + latest.round_index) : "n/a");
    setText("stat-status", latest ? latest.status : "n/a");
    setText("stat-loss", latest ? fmt(latest.global_val_loss) : "n/a");
    setText("updated", new Date().toISOString());
  }

  function renderRounds(status) {
    var body = document.getElementById("rounds-body");
    clear(body);
    var rows = status.recent_rounds || [];
    if (!rows.length) {
      var empty = el("tr");
      var cell = el("td", { colspan: "8" }, "No DiLoCo rounds yet.");
      empty.appendChild(cell);
      body.appendChild(empty);
      return;
    }
    rows.forEach(function (row) {
      var tr = el("tr");
      [
        row.round_id,
        row.campaign_id,
        row.round_index,
        row.status,
        row.model_id,
        String(row.accepted_participants) + "/" + String(row.min_participants),
        fmt(row.global_val_loss),
        textOrNa(row.loss_source)
      ].forEach(function (value) {
        tr.appendChild(el("td", null, value));
      });
      body.appendChild(tr);
    });
  }

  function renderVerify(status) {
    var host = document.getElementById("verify-panel");
    clear(host);
    var rows = status.recent_rounds || [];
    var latest = rows.length ? rows[0] : null;
    if (!latest) {
      host.appendChild(el("p", { class: "muted" }, "No verification fields yet."));
      return;
    }
    var fields = [
      ["verify_verdict", latest.verify_verdict],
      ["round_confidence", latest.round_confidence == null ? null : fmt(latest.round_confidence, 3)],
      ["noise_floor", latest.noise_floor == null ? null : fmt(latest.noise_floor, 4)],
      ["loss_source", latest.loss_source],
      ["regression", latest.regression]
    ];
    fields.forEach(function (pair) {
      var span = el("span", { class: badgeClass(pair[0] === "verify_verdict" ? pair[1] : "") }, pair[0] + ": " + textOrNa(pair[1]));
      host.appendChild(span);
    });
  }

  function renderChart(status) {
    var svg = document.getElementById("loss-chart");
    clear(svg);
    var points = (status.global_val_loss_progression || []).filter(function (point) {
      return point && isFinite(Number(point.global_val_loss));
    });
    var width = 640;
    var height = 220;
    var pad = 28;
    svg.setAttribute("viewBox", "0 0 " + width + " " + height);
    svg.appendChild(svgEl("rect", { x: "0", y: "0", width: String(width), height: String(height), fill: "#121820" }));
    if (points.length < 1) {
      var label = svgEl("text", { x: "24", y: "36", fill: "#93a4b5" });
      label.textContent = "No global_val_loss points yet.";
      svg.appendChild(label);
      return;
    }
    var ys = points.map(function (point) { return Number(point.global_val_loss); });
    var minY = Math.min.apply(null, ys);
    var maxY = Math.max.apply(null, ys);
    if (maxY - minY < 1e-9) {
      maxY = minY + 1;
    }
    function xAt(i) {
      if (points.length === 1) {
        return width / 2;
      }
      return pad + (i * (width - pad * 2)) / (points.length - 1);
    }
    function yAt(v) {
      return height - pad - ((v - minY) / (maxY - minY)) * (height - pad * 2);
    }
    var d = points.map(function (point, i) {
      return (i ? "L" : "M") + xAt(i).toFixed(1) + " " + yAt(Number(point.global_val_loss)).toFixed(1);
    }).join(" ");
    svg.appendChild(svgEl("path", { d: d, fill: "none", stroke: "#6cb6ff", "stroke-width": "2" }));
    points.forEach(function (point, i) {
      svg.appendChild(svgEl("circle", {
        cx: xAt(i).toFixed(1),
        cy: yAt(Number(point.global_val_loss)).toFixed(1),
        r: "3",
        fill: "#3dd68c"
      }));
    });
    var minLabel = svgEl("text", { x: "8", y: String(height - 8), fill: "#93a4b5", "font-size": "11" });
    minLabel.textContent = fmt(minY);
    var maxLabel = svgEl("text", { x: "8", y: "16", fill: "#93a4b5", "font-size": "11" });
    maxLabel.textContent = fmt(maxY);
    svg.appendChild(minLabel);
    svg.appendChild(maxLabel);
  }

  function renderEval(status) {
    var counts = (status && status.counts) || {};
    setText("stat-eval-mode", status && status.eval_bounty_mode);
    setText("stat-eval-open", counts.OPEN);
    setText("stat-eval-ok", counts.CONSENSUS_OK);
    setText("stat-eval-credits", status && status.eval_credits);
    setText("stat-eval-shadow", status && status.shadow_credits_pending);
    var body = document.getElementById("eval-body");
    if (!body) {
      return;
    }
    clear(body);
    var rows = (status && status.recent_tasks) || [];
    if (!rows.length) {
      var empty = el("tr");
      empty.appendChild(el("td", { colspan: "6" }, "No eval bounty tasks yet."));
      body.appendChild(empty);
      return;
    }
    rows.forEach(function (row) {
      var tr = el("tr");
      [
        row.task_id,
        row.track,
        row.rubric_kind,
        row.status,
        textOrNa(row.verdict),
        row.valid_submissions
      ].forEach(function (value) {
        tr.appendChild(el("td", null, value));
      });
      body.appendChild(tr);
    });
  }

  function renderWorkers(pool) {
    var body = document.getElementById("workers-body");
    clear(body);
    var workers = (pool && pool.workers) || [];
    var total = 0;
    workers.forEach(function (worker) {
      total += Number(worker.credited_units || 0);
    });
    if (!workers.length) {
      var empty = el("tr");
      empty.appendChild(el("td", { colspan: "6" }, "No registered workers."));
      body.appendChild(empty);
      setText("stat-workers", 0);
      return;
    }
    workers.slice().sort(function (a, b) {
      return Number(b.credited_units || 0) - Number(a.credited_units || 0);
    }).forEach(function (worker) {
      var credited = Number(worker.credited_units || 0);
      var share = total > 0 ? ((credited / total) * 100).toFixed(1) + "%" : "0.0%";
      var tr = el("tr");
      [
        worker.worker_id,
        worker.operator,
        worker.gpu_name,
        credited,
        share,
        worker.vram_gb
      ].forEach(function (value) {
        tr.appendChild(el("td", null, textOrNa(value)));
      });
      body.appendChild(tr);
    });
    setText("stat-workers", workers.length);
  }

  function joinList(value) {
    if (!value) {
      return "n/a";
    }
    if (Object.prototype.toString.call(value) === "[object Array]") {
      return value.length ? value.join(", ") : "n/a";
    }
    return String(value);
  }

  function fillEmpty(body, cols, message) {
    var empty = el("tr");
    empty.appendChild(el("td", { colspan: String(cols) }, message));
    body.appendChild(empty);
  }

  function renderInference(status) {
    var gpus = (status && status.online_gpus) || [];
    setText("stat-infer-gpus", gpus.length);
    setText("stat-infer-models", joinList(status && status.models));
    setText("stat-infer-price", status && status.price_per_1k_wei);
    var body = document.getElementById("infer-body");
    if (!body) {
      return;
    }
    clear(body);
    if (!gpus.length) {
      fillEmpty(body, 5, "No online inference GPUs.");
      return;
    }
    gpus.forEach(function (gpu) {
      var tr = el("tr");
      [gpu.device_id, gpu.gpu_model, joinList(gpu.models), gpu.price_per_1k_wei, gpu.state].forEach(function (value) {
        tr.appendChild(el("td", null, textOrNa(value)));
      });
      body.appendChild(tr);
    });
  }

  function renderFederation(status) {
    var body = document.getElementById("fed-body");
    if (!body) {
      return;
    }
    clear(body);
    var peers = ((status && status.federation) || {}).peers || [];
    if (!peers.length) {
      fillEmpty(body, 5, "No federated peer routers.");
      return;
    }
    peers.forEach(function (peer) {
      var tr = el("tr");
      [peer.router_id, joinList(peer.models), peer.online_workers, peer.avg_latency_ms, peer.status].forEach(function (value) {
        tr.appendChild(el("td", null, textOrNa(value)));
      });
      body.appendChild(tr);
    });
  }

  function renderEscrow(status) {
    setText("stat-escrow-addr", status && status.escrow_contract);
    setText("stat-escrow-chain", status && status.chain_id);
    setText("stat-escrow-tvl", status && status.tvl_wei);
    setText("stat-escrow-channels", status && status.tracked_channels);
  }

  function showError(message) {
    var node = document.getElementById("load-error");
    if (node) {
      node.textContent = message ? String(message) : "";
    }
  }

  function refresh() {
    showError("");
    Promise.all([
      getJson("/api/v1/diloco/status"),
      getJson("/api/v1/pool"),
      getJson("/api/v1/eval/status"),
      getJson("/api/v1/inference/status"),
      getJson("/api/v1/escrow/status")
    ]).then(function (rows) {
      renderSummary(rows[0]);
      renderRounds(rows[0]);
      renderVerify(rows[0]);
      renderChart(rows[0]);
      renderWorkers(rows[1]);
      renderEval(rows[2]);
      renderInference(rows[3]);
      renderFederation(rows[3]);
      renderEscrow(rows[4]);
    }).catch(function () {
      showError("Unable to load public pool status.");
    });
  }

  refresh();
  window.setInterval(refresh, POLL_MS);
})();
""".strip()


def _csp_hash(block: str) -> str:
    digest = hashlib.sha256(block.encode("utf-8")).digest()
    return "sha256-" + base64.b64encode(digest).decode("ascii")


def _extract_inline(html: str, tag: str) -> str:
    match = re.search(rf"<{tag}>(.*?)</{tag}>", html, flags=re.DOTALL)
    if not match:
        raise RuntimeError(f"dashboard is missing an inline {tag} block")
    return match.group(1)


DASHBOARD_HTML = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>SCDO Autoresearch Pool Dashboard</title>
  <style>
{DASHBOARD_STYLE}
  </style>
</head>
<body>
  <header>
    <h1>SCDO Autoresearch Pool</h1>
    <p>Read-only live view of DiLoCo rounds, validation loss, worker credits, coordinator verification, the eval bounty track, federated inference routers, and on-chain compute escrow. This page never submits transactions or admin actions.</p>
    <p class="links">
      <a href="https://github.com/SCDO-MEL/scdo-autoresearch-pool" rel="noopener noreferrer">GitHub repository</a>
      <a href="https://scdoscan.io/address/0x976f49FC6BEFc4ceEFEF501c8eBBD72C93e1f87B" rel="noopener noreferrer">PoolContributionRegistry on SCDO Shard0</a>
      <a href="https://scdoscan.io/" rel="noopener noreferrer">scdoscan.io</a>
    </p>
    <p class="muted">Updated <span id="updated">n/a</span> · <span id="load-error" class="bad"></span></p>
  </header>
  <main>
    <section class="grid">
      <div class="card"><div class="muted">DiLoCo credits</div><div class="stat" id="stat-credits">n/a</div></div>
      <div class="card"><div class="muted">Active rounds</div><div class="stat" id="stat-active">n/a</div></div>
      <div class="card"><div class="muted">Recent rounds</div><div class="stat" id="stat-rounds">n/a</div></div>
      <div class="card"><div class="muted">Workers</div><div class="stat" id="stat-workers">n/a</div></div>
      <div class="card"><div class="muted">Latest campaign</div><div class="stat" id="stat-campaign">n/a</div></div>
      <div class="card"><div class="muted">Latest round</div><div class="stat" id="stat-round">n/a</div></div>
      <div class="card"><div class="muted">Round status</div><div class="stat" id="stat-status">n/a</div></div>
      <div class="card"><div class="muted">global_val_loss</div><div class="stat" id="stat-loss">n/a</div></div>
    </section>
    <section class="card stack">
      <h2>Campaign model</h2>
      <p id="stat-model">n/a</p>
    </section>
    <section class="card stack">
      <h2>global_val_loss convergence</h2>
      <svg id="loss-chart" role="img" aria-label="global_val_loss curve"></svg>
    </section>
    <section class="card stack">
      <h2>PR #41 coordinator verification</h2>
      <div id="verify-panel"></div>
    </section>
    <section class="card stack">
      <h2>Round status</h2>
      <table>
        <thead>
          <tr><th>Round</th><th>Campaign</th><th>Index</th><th>Status</th><th>Model</th><th>Accepted</th><th>Loss</th><th>loss_source</th></tr>
        </thead>
        <tbody id="rounds-body"></tbody>
      </table>
    </section>
    <section class="card stack">
      <h2>Eval Bounty Track</h2>
      <p class="muted">Mode <span id="stat-eval-mode">n/a</span> · open <span id="stat-eval-open">n/a</span> · consensus <span id="stat-eval-ok">n/a</span> · EVAL credits <span id="stat-eval-credits">n/a</span> · shadow pending <span id="stat-eval-shadow">n/a</span></p>
      <table>
        <thead>
          <tr><th>Task</th><th>Track</th><th>Rubric</th><th>Status</th><th>Verdict</th><th>Valid</th></tr>
        </thead>
        <tbody id="eval-body"></tbody>
      </table>
    </section>
    <section class="card stack">
      <h2>v2.0 Compute Pool &amp; Federation</h2>
      <p>
        <span class="badge">GET /v1/models</span>
        <span class="badge">POST /v1/chat/completions</span>
      </p>
      <p class="muted">Online inference GPUs <span id="stat-infer-gpus">n/a</span> · advertised models <span id="stat-infer-models">n/a</span> · price per 1k wei <span id="stat-infer-price">n/a</span></p>
      <table>
        <thead>
          <tr><th>device_id</th><th>gpu_model</th><th>models</th><th>price_per_1k_wei</th><th>state</th></tr>
        </thead>
        <tbody id="infer-body"></tbody>
      </table>
      <h2 class="stack">Federated Peer Routers</h2>
      <table>
        <thead>
          <tr><th>router_id</th><th>models</th><th>online_workers</th><th>avg_latency_ms</th><th>status</th></tr>
        </thead>
        <tbody id="fed-body"></tbody>
      </table>
      <h2 class="stack">On-Chain Escrow</h2>
      <p class="muted">SCDOComputeEscrow <span id="stat-escrow-addr">n/a</span> · chainId <span id="stat-escrow-chain">5680</span> · TVL wei <span id="stat-escrow-tvl">n/a</span> · tracked voucher channels <span id="stat-escrow-channels">n/a</span></p>
    </section>
    <section class="card stack">
      <h2>Worker leaderboard and credit share</h2>
      <table>
        <thead>
          <tr><th>worker_id</th><th>operator</th><th>gpu_name</th><th>Credits</th><th>Share</th><th>VRAM GB</th></tr>
        </thead>
        <tbody id="workers-body"></tbody>
      </table>
    </section>
  </main>
  <script>
{DASHBOARD_SCRIPT}
  </script>
</body>
</html>
"""

# CSP hashes cover the exact bytes between the inline tags, including the
# newlines that wrap the style and script bodies in DASHBOARD_HTML.
_STYLE_BLOCK = _extract_inline(DASHBOARD_HTML, "style")
_SCRIPT_BLOCK = _extract_inline(DASHBOARD_HTML, "script")
DASHBOARD_CSP = (
    "default-src 'none'; "
    f"script-src '{_csp_hash(_SCRIPT_BLOCK)}'; "
    f"style-src '{_csp_hash(_STYLE_BLOCK)}'; "
    "connect-src 'self'; "
    "img-src 'self' data:; "
    "frame-ancestors 'none'"
)
