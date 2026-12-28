# PZA's Kenshi Motion Lab - Interactive WebGL2 3D Studio & Local Workbench Server (`motionlab serve`).
# 100% Zero-CDN, offline-capable HTML5 + WebGL2 3D skinned viewport, A/B ghosting, sword-arc trails,
# Cascadeur-style CoM/ZMP/support-polygon physics gizmos, bone heatmap, timeline scrubber & telemetry charts.
# Author: PZA. Licence: GPLv3 or later.
"""Self-contained interactive 3D WebGL2 Studio generator and optional local HTTP workbench server."""
import base64, http.server, json, os, socketserver, tempfile, urllib.parse
import numpy as np
from . import balance, combat_eval, footskate, gltf, grip, hinge, mathx as mx, reference


def extract_clip_telemetry(model, clip_obj=None, glb_bytes=None):
    """Extract per-frame physics & combat telemetry JSON for the WebGL2 3D Studio gizmos & charts."""
    if glb_bytes is not None and model is None:
        model = gltf.load_glb(glb_bytes)
    sk = model.skeleton
    if sk is None:
        return {}
    if clip_obj is None and glb_bytes is not None:
        from . import bake
        rc = gltf.read_clips(glb_bytes)
        if not rc:
            return {}
        cname, chans = next(iter(rc.items()))
        length = max((float(c["times"][-1]) for c in chans.values() if len(c.get("times", ()))), default=1.0)
        n_f = max(4, int(round(length * 30.0)) + 1)
        ts = np.linspace(0.0, length, n_f)
        nb = len(sk.names)
        Q = np.zeros((n_f, nb, 4))
        T_arr = np.zeros((n_f, nb, 3))
        S_arr = np.ones((n_f, nb, 3))
        for fi, tt in enumerate(ts):
            mats = bake.sample_read_clip(sk, chans, float(tt))
            for bi, M in enumerate(mats):
                T_arr[fi, bi], Q[fi, bi], S_arr[fi, bi] = mx.decompose(M)
        clip_obj = bake.Clip(cname, ts, {bi: {"r": Q[:, bi], "t": T_arr[:, bi], "s": S_arr[:, bi]} for bi in range(nb)})

    if clip_obj is None:
        return {}

    bal = balance.compute_com_and_zmp(clip_obj, sk)
    ro = reference.roles(sk)
    hinges_tbl = hinge.hinges_from_table()
    hinge_err = {}
    for hr, (hax, _, _) in hinges_tbl.items():
        if hr in ro:
            off_d, _ = hinge.off_axis(clip_obj, sk, ro[hr], hax)
            hinge_err[sk.names[ro[hr]]] = [round(float(x), 2) for x in off_d]

    prop_idx = sk.names.index(grip.PROP) if grip.PROP in sk.names else -1
    tech = combat_eval.classify_combat_clip(clip_obj, sk)
    out = {
        "clip": clip_obj.name,
        "times": [round(float(t), 4) for t in clip_obj.times],
        "prop_bone_index": prop_idx,
        "technique": tech,
        "hinge_off_deg": hinge_err,
    }
    if bal is not None:
        out["floor_y"] = round(float(bal["floor_y"]), 4)
        out["com"] = [[round(float(x), 4) for x in row] for row in bal["com"]]
        out["zmp"] = [[round(float(x), 4) for x in row] for row in bal["zmp"]]
        out["zmp_outside_m"] = [round(float(x), 4) for x in bal["zmp_outside_m"]]
        out["grounded"] = [bool(x) for x in bal["grounded"]]
        out["support"] = [[[round(float(c), 4) for c in pt] for pt in poly] for poly in bal["support_polys"]]
    return out


def extract_all_clips_telemetry(glb_bytes):
    """Extract `{clip_name: telemetry_dict}` for EVERY clip inside `glb_bytes` so switching clips
    in the 3D Studio updates CoM, ZMP, 8-leg/biped support polygons, and technique stats instantaneously.
    """
    if not glb_bytes:
        return {}
    from . import bake
    model = gltf.load_glb(glb_bytes)
    sk = model.skeleton
    if sk is None:
        return {}
    rc = gltf.read_clips(glb_bytes)
    out = {}
    nb = len(sk.names)
    for cname, chans in rc.items():
        length = max((float(c["times"][-1]) for c in chans.values() if len(c.get("times", ()))), default=1.0)
        n_f = max(4, int(round(length * 30.0)) + 1)
        ts = np.linspace(0.0, length, n_f)
        Q = np.zeros((n_f, nb, 4))
        T_arr = np.zeros((n_f, nb, 3))
        S_arr = np.ones((n_f, nb, 3))
        for fi, tt in enumerate(ts):
            mats = bake.sample_read_clip(sk, chans, float(tt))
            for bi, M in enumerate(mats):
                T_arr[fi, bi], Q[fi, bi], S_arr[fi, bi] = mx.decompose(M)
        clip_obj = bake.Clip(cname, ts, {bi: {"r": Q[:, bi], "t": T_arr[:, bi], "s": S_arr[:, bi]} for bi in range(nb)})
        out[cname] = extract_clip_telemetry(model, clip_obj=clip_obj)
    return out


def build_interactive_studio_html(title="PZA MotionLab 3D Studio", primary_glb_bytes=None, compare_glb_bytes=None,
                                  telemetry=None, telemetry_by_clip=None, scene_list=None,
                                  legacy_sections_html="", live_api=False):
    """Return a 100% self-contained, zero-CDN HTML5 + WebGL2 3D animation workbench page."""
    b64_a = base64.b64encode(primary_glb_bytes).decode("ascii") if primary_glb_bytes else ""
    b64_b = base64.b64encode(compare_glb_bytes).decode("ascii") if compare_glb_bytes else ""
    if telemetry_by_clip is None and primary_glb_bytes:
        try:
            telemetry_by_clip = extract_all_clips_telemetry(primary_glb_bytes)
        except Exception:
            telemetry_by_clip = {}
    if not telemetry_by_clip and telemetry:
        cname = telemetry.get("clip", "clip")
        telemetry_by_clip = {cname: telemetry}
    tel_map_json = json.dumps(telemetry_by_clip or {}, separators=(",", ":"))
    scenes_json = json.dumps(scene_list or [], separators=(",", ":"))
    api_flag = "true" if live_api else "false"

    return STUDIO_WEBGL_TEMPLATE.replace("{{TITLE}}", title) \
        .replace("{{GLB_A_B64}}", b64_a) \
        .replace("{{GLB_B_B64}}", b64_b) \
        .replace("{{TELEMETRY_MAP_JSON}}", tel_map_json) \
        .replace("{{SCENES_JSON}}", scenes_json) \
        .replace("{{LIVE_API}}", api_flag) \
        .replace("{{LEGACY_SECTIONS}}", legacy_sections_html or "")


MAX_POST_BYTES = 64 * 1024 * 1024      # the largest request body the studio reads (a .glb in base64 fits many times)
MAX_DRAIN_BYTES = 1024 * 1024          # a refused body up to this size is read and dropped, so the refusal arrives
_LOOPBACK = ("127.0.0.1", "localhost", "[::1]", "::1")


def _host_names(bind_host):
    names = set(_LOOPBACK)
    if bind_host and bind_host not in ("", "0.0.0.0", "::"):
        names.add(str(bind_host).lower())
    return names


def request_allowed(method, headers, port, bind_host="127.0.0.1"):
    """May this request use the studio? Returns (True, 200, "") or (False, http status, reason).

    The studio listens on this PC only, but a web page open in the same browser can still send it requests. So:
      - Host must name this server (127.0.0.1, localhost or [::1], with our port): a page that points its own name at
        127.0.0.1 (DNS rebinding) is turned away;
      - Origin, when the browser sends one, must be this server: another site's page cannot start a job;
      - Sec-Fetch-Site: cross-site is turned away (a link or an image on another site calling /api/...);
      - a POST needs a Content-Length of at most MAX_POST_BYTES.
    A request with no Origin (the command line, a script) is taken as local."""
    names = _host_names(bind_host)
    get = lambda k: (headers.get(k) or "").strip()
    host = get("Host").lower()
    h_name, _, h_port = host.rpartition(":") if (":" in host and not host.endswith("]")) else (host, "", "")
    if not host or h_name not in names or (h_port and h_port != str(port)) or (not h_port and int(port) != 80):
        return False, 403, "host_not_allowed"
    origin = get("Origin").lower()
    if origin:
        ok_origins = {"http://%s:%s" % (n if n != "::1" else "[::1]", port) for n in names}
        if origin not in ok_origins:
            return False, 403, "origin_not_allowed"
    if get("Sec-Fetch-Site").lower() == "cross-site":
        return False, 403, "cross_site_not_allowed"
    if method == "POST":
        try:
            ln = int(get("Content-Length"))
        except ValueError:
            return False, 411, "content_length_required"
        if ln < 0:
            return False, 400, "bad_content_length"
        if ln > MAX_POST_BYTES:
            return False, 413, "body_too_large"
    return True, 200, ""


def serve_studio(port=8765, glb_path=None, compare_glb_path=None, scenes=None, host="127.0.0.1"):
    """Run a local HTTP server hosting the interactive WebGL2 3D Studio + multi-scene creature/combat switcher.

    `scenes`: optional list of `(label, primary_glb_path, optional_compare_glb_path)` tuples.
    """
    with build_studio_server(port, glb_path, compare_glb_path, scenes, host) as httpd:
        print(f"[MotionLab Studio] Live 3D WebGL2 Workbench serving at http://{host}:{httpd.server_address[1]}")
        httpd.serve_forever()


def build_studio_server(port=8765, glb_path=None, compare_glb_path=None, scenes=None, host="127.0.0.1"):
    """The studio's HTTP server, bound but not yet serving (serve_studio runs it; port 0 takes any free port)."""
    from . import auto as auto_mod, modpack

    catalog = []
    if scenes:
        for entry in scenes:
            lbl = entry[0]
            pa = entry[1]
            pb = entry[2] if len(entry) > 2 else None
            if pa and os.path.isfile(pa):
                raw_a = open(pa, "rb").read()
                raw_b = open(pb, "rb").read() if (pb and os.path.isfile(pb)) else None
                catalog.append({
                    "id": str(len(catalog)),
                    "label": lbl,
                    "glb_a": raw_a,
                    "glb_b": raw_b,
                    "telemetry_by_clip": extract_all_clips_telemetry(raw_a),
                })

    init_a = open(glb_path, "rb").read() if (glb_path and os.path.isfile(glb_path)) else (catalog[0]["glb_a"] if catalog else None)
    init_b = open(compare_glb_path, "rb").read() if (compare_glb_path and os.path.isfile(compare_glb_path)) else (catalog[0]["glb_b"] if catalog else None)
    init_tel = catalog[0]["telemetry_by_clip"] if (catalog and not glb_path) else (extract_all_clips_telemetry(init_a) if init_a else {})

    state = {
        "glb_a": init_a,
        "glb_b": init_b,
        "telemetry_by_clip": init_tel,
    }
    scene_meta = [{"id": c["id"], "label": c["label"]} for c in catalog]

    class Handler(http.server.BaseHTTPRequestHandler):
        timeout = 30                    # a connection that stops sending does not hold the studio up

        def log_message(self, fmt, *args):
            pass

        def _send_json(self, code, obj):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _allowed(self, method):
            ok, code, why = request_allowed(method, self.headers, self.server.server_address[1], host)
            if not ok:
                self.close_connection = True
                # A small refused body is read and thrown away: closing with bytes unread makes Windows reset the
                # connection, and the caller may lose the answer. A large one is never read.
                try:
                    ln = int(self.headers.get("Content-Length") or 0)
                    if 0 < ln <= MAX_DRAIN_BYTES:
                        self.rfile.read(ln)
                except (ValueError, OSError):
                    pass
                self._send_json(code, {"ok": False, "error": why})
            return ok

        def do_GET(self):
            if not self._allowed("GET"):
                return
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path in ("/", "/index.html", "/studio.html"):
                html_str = build_interactive_studio_html(
                    title="PZA MotionLab 3D Studio (Live Workbench)",
                    primary_glb_bytes=state["glb_a"],
                    compare_glb_bytes=state["glb_b"],
                    telemetry_by_clip=state["telemetry_by_clip"],
                    scene_list=scene_meta,
                    live_api=True,
                )
                raw = html_str.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if parsed.path == "/api/health":
                self._send_json(200, {"ok": True, "service": "pza-motionlab-studio", "version": "0.4.0", "scenes": scene_meta})
                return
            if parsed.path == "/api/scene":
                qs = urllib.parse.parse_qs(parsed.query)
                sid = (qs.get("id") or ["0"])[0]
                match = next((c for c in catalog if c["id"] == sid), None)
                if not match:
                    self._send_json(404, {"ok": False, "error": "scene_not_found"})
                    return
                state["glb_a"] = match["glb_a"]
                state["glb_b"] = match["glb_b"]
                state["telemetry_by_clip"] = match["telemetry_by_clip"]
                self._send_json(200, {
                    "ok": True,
                    "label": match["label"],
                    "glb_a_b64": base64.b64encode(match["glb_a"]).decode("ascii"),
                    "glb_b_b64": base64.b64encode(match["glb_b"]).decode("ascii") if match["glb_b"] else "",
                    "telemetry_by_clip": match["telemetry_by_clip"],
                })
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self):
            if not self._allowed("POST"):
                return
            parsed = urllib.parse.urlparse(self.path)
            ln = int(self.headers.get("Content-Length"))
            try:
                body = json.loads(self.rfile.read(ln).decode("utf-8")) if ln > 0 else {}
                if not isinstance(body, dict):
                    raise ValueError("the body must be a JSON object")
            except (ValueError, UnicodeDecodeError) as e:
                self._send_json(400, {"ok": False, "error": "bad_json: " + str(e)})
                return
            try:
                if parsed.path == "/api/telemetry":
                    glb_raw = base64.b64decode(body["glb_b64"])
                    tmap = extract_all_clips_telemetry(glb_raw)
                    self._send_json(200, {"ok": True, "telemetry_by_clip": tmap})
                    return
                if parsed.path == "/api/synthesize":
                    with tempfile.TemporaryDirectory(prefix="ml_studio_") as td:
                        sp = os.path.join(td, "move.move.json")
                        with open(sp, "w", encoding="utf-8") as f:
                            json.dump(body["spec"], f)
                        rep = auto_mod.run_auto(
                            sp, td, race=body.get("race", "human_male"),
                            pace={"kind": body["pace"]} if body.get("pace") else None,
                            apply_balance=bool(body.get("balance", True)),
                            cloud_mode=True,
                        )
                        out_bytes = open(rep["outputs"]["glb"], "rb").read()
                        state["glb_a"] = out_bytes
                        tmap = extract_all_clips_telemetry(out_bytes)
                        state["telemetry_by_clip"] = tmap
                        self._send_json(200, {
                            "ok": True,
                            "glb_b64": base64.b64encode(out_bytes).decode("ascii"),
                            "report": rep,
                            "telemetry_by_clip": tmap,
                        })
                        return
                if parsed.path == "/api/package_mod":
                    glb_raw = base64.b64decode(body["glb_b64"]) if body.get("glb_b64") else state["glb_a"]
                    if not glb_raw:
                        raise ValueError("No active .glb loaded")
                    summary, _, zip_bytes = modpack.package_playable_mod(
                        glb_raw, out_dir=None, mod_name=body.get("mod_name", "PZAMotionMod"),
                        weapon_kind=body.get("weapon_kind", "katana"), make_zip=True,
                    )
                    self._send_json(200, {
                        "ok": True,
                        "summary": summary,
                        "zip_b64": base64.b64encode(zip_bytes).decode("ascii"),
                    })
                    return
            except Exception as e:
                self._send_json(400, {"ok": False, "error": str(e)})
                return
            self._send_json(404, {"error": "unknown_endpoint"})

    return socketserver.TCPServer((host, int(port)), Handler)


STUDIO_WEBGL_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{{TITLE}}</title>
<style>
:root{
  --bg:#121417;--panel:#1a1d23;--card:#21252d;--line:#303642;--fg:#eef2f7;--muted:#9aa3b2;
  --accent:#f07946;--cyan:#39d2c0;--green:#3ddc84;--amber:#f5b041;--red:#ff5252;--ghost:#7c8cff;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:13.5px/1.45 system-ui,-apple-system,Segoe UI,sans-serif}
header{display:flex;align-items:center;justify-content:space-between;padding:10px 18px;background:var(--panel);border-bottom:1px solid var(--line)}
.brand{display:flex;align-items:center;gap:10px;font-weight:700;font-size:16px;letter-spacing:.2px}
.badge{font-size:11px;padding:2px 8px;border-radius:99px;background:rgba(240,121,70,.16);color:var(--accent);border:1px solid rgba(240,121,70,.4)}
.workbench{display:grid;grid-template-columns:1fr 340px;min-height:620px;border-bottom:1px solid var(--line)}
@media(max-width:960px){.workbench{grid-template-columns:1fr}}
.viewport-wrap{position:relative;background:radial-gradient(circle at 50% 38%,#242934 0%,#121418 78%);display:flex;flex-direction:column;min-height:540px}
canvas#gl{width:100%;flex:1;display:block;cursor:grab}
canvas#gl:active{cursor:grabbing}
.hud-top{position:absolute;top:12px;left:12px;right:12px;display:flex;justify-content:space-between;pointer-events:none;gap:8px;flex-wrap:wrap}
.pill-bar{display:flex;gap:6px;pointer-events:auto;flex-wrap:wrap}
button,select{background:var(--card);color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:5px 10px;font:12.5px system-ui,sans-serif;cursor:pointer;transition:.12s}
button:hover,select:hover{border-color:var(--accent)}
button.active{background:rgba(240,121,70,.2);border-color:var(--accent);color:#fff}
.timeline{background:var(--panel);border-top:1px solid var(--line);padding:10px 14px;display:flex;flex-direction:column;gap:8px}
.scrubber-row{display:flex;align-items:center;gap:10px}
input[type=range]{flex:1;accent-color:var(--accent);cursor:pointer}
.time-readout{font-variant-numeric:tabular-nums;color:var(--muted);min-width:128px;text-align:right;font-size:12px}
.sidebar{background:var(--panel);border-left:1px solid var(--line);padding:14px;overflow-y:auto;max-height:760px;display:flex;flex-direction:column;gap:12px}
.box{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:11px}
.box h3{margin:0 0 8px;font-size:12px;text-transform:uppercase;letter-spacing:.6px;color:var(--muted)}
.kv{display:flex;justify-content:space-between;padding:3px 0;font-size:12.5px;border-bottom:1px solid rgba(255,255,255,.04)}
.kv:last-child{border-bottom:none}
.kv span:last-child{font-variant-numeric:tabular-nums;font-weight:600}
.dropzone{border:1.5px dashed var(--line);border-radius:8px;padding:12px;text-align:center;color:var(--muted);font-size:12px;cursor:pointer}
.dropzone.drag{border-color:var(--cyan);color:var(--cyan);background:rgba(57,210,192,.08)}
canvas.spark{width:100%;height:72px;background:#161920;border-radius:6px;display:block;margin-top:6px}
.legend{display:flex;gap:10px;flex-wrap:wrap;font-size:11.5px;color:var(--muted)}
.sw{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:4px}
.legacy-wrap{max-width:1160px;margin:0 auto;padding:20px}
.legacy-wrap section{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;margin:0 0 18px}
.legacy-wrap table{border-collapse:collapse;width:100%;margin:0 0 12px}
.legacy-wrap td,.legacy-wrap th{padding:5px 8px;border-bottom:1px solid var(--line);text-align:left}
.legacy-wrap .dot{display:inline-block;width:11px;height:11px;border-radius:50%}
.legacy-wrap .dot.green{background:var(--green)}.legacy-wrap .dot.amber{background:var(--amber)}.legacy-wrap .dot.red{background:var(--red)}
.legacy-wrap .charts{display:grid;grid-template-columns:repeat(auto-fill,minmax(270px,1fr));gap:10px}
.legacy-wrap svg{width:100%;height:auto;background:#15181e;border-radius:6px}
.legacy-wrap .axis{stroke:var(--line)}.legacy-wrap polyline{fill:none;stroke-width:2}
.legacy-wrap .ours{stroke:var(--accent)}.legacy-wrap .ref{stroke:#7d8594;stroke-dasharray:4 3}
.legacy-wrap .lbl{fill:var(--fg);font-size:11px}.legacy-wrap .tick{fill:var(--muted);font-size:9px}
textarea{width:100%;background:#14171d;color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:7px;font:11.5px ui-monospace,Consolas,monospace;resize:vertical}
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>PZA's Kenshi Motion Lab</span>
    <span class="badge">3D WebGL2 Studio · Pure Offline Engine</span>
  </div>
  <div class="legend">
    <span><i class="sw" style="background:var(--green)"></i>1-DOF Hinge / Clean</span>
    <span><i class="sw" style="background:var(--cyan)"></i>CoM &amp; Support Polygon</span>
    <span><i class="sw" style="background:var(--accent)"></i>ZMP &amp; Blade Ribbon</span>
    <span><i class="sw" style="background:var(--ghost)"></i>A/B Ghost Compare</span>
  </div>
</header>

<div class="workbench">
  <div class="viewport-wrap" id="dropTarget">
    <div class="hud-top">
      <div class="pill-bar">
        <select id="sceneSelect" title="Switch Creature / Character Scene" style="display:none;border-color:var(--accent);font-weight:600"></select>
        <select id="clipSelect" title="Active Animation Clip"></select>
        <button id="btnMesh" class="active">Mesh</button>
        <button id="btnBones" class="active">Skeleton Heatmap</button>
        <button id="btnPhysics" class="active">CoM / ZMP / Support</button>
        <button id="btnTrail" class="active">Strike Ribbon</button>
        <button id="btnGhost" class="active">A/B Ghost</button>
      </div>
      <div class="pill-bar">
        <button data-cam="38,16">3/4</button>
        <button data-cam="90,8">Side</button>
        <button data-cam="0,10">Front</button>
        <button data-cam="0,85">Top</button>
      </div>
    </div>
    <canvas id="gl"></canvas>
    <div class="timeline">
      <div class="scrubber-row">
        <button id="btnPlay">Pause</button>
        <button id="btnPrev" title="Previous Frame">&lt;</button>
        <button id="btnNext" title="Next Frame">&gt;</button>
        <input type="range" id="scrubber" min="0" max="1000" value="0">
        <select id="speedSelect">
          <option value="0.1">0.1x</option>
          <option value="0.25">0.25x</option>
          <option value="0.5">0.5x</option>
          <option value="1" selected>1.0x</option>
        </select>
        <span class="time-readout" id="timeReadout">0.00s / 0.00s (F0)</span>
      </div>
    </div>
  </div>

  <aside class="sidebar">
    <div class="dropzone" id="dropZone">
      Drop any <b>.glb</b> here to inspect in 3D (Shift+Drop = load as A/B Ghost reference)
      <input type="file" id="fileInput" accept=".glb" style="display:none">
    </div>

    <div class="box">
      <h3>Live Frame Telemetry</h3>
      <div class="kv"><span>Model / Bones</span><span id="stBones">-</span></div>
      <div class="kv"><span>Triangles</span><span id="stTris">-</span></div>
      <div class="kv"><span>Combat Technique</span><span id="stTech">-</span></div>
      <div class="kv"><span>Hit Moment &amp; Reach</span><span id="stHit">-</span></div>
      <div class="kv"><span>ZMP Outside Support</span><span id="stZmp">-</span></div>
      <div class="kv"><span>Worst Hinge Off-Axis</span><span id="stHinge">-</span></div>
    </div>

    <div class="box">
      <h3>ZMP Balance &amp; Hinge Error</h3>
      <canvas class="spark" id="chartZmp" width="300" height="72"></canvas>
    </div>

    <div class="box" id="livePanel" style="display:none">
      <h3>Live Server Workbench</h3>
      <div style="display:flex;gap:6px;margin-bottom:6px">
        <button id="btnPackMod" style="flex:1">Download Playable Mod (.zip)</button>
      </div>
      <div id="liveStatus" style="font-size:11.5px;color:var(--muted)">Connected to local MotionLab server.</div>
    </div>
  </aside>
</div>

<div class="legacy-wrap">{{LEGACY_SECTIONS}}</div>

<script>
"use strict";
const B64_A = "{{GLB_A_B64}}";
const B64_B = "{{GLB_B_B64}}";
let TELEMETRY_BY_CLIP = {{TELEMETRY_MAP_JSON}};
let TELEMETRY = {};
const SCENES_LIST = {{SCENES_JSON}};
const LIVE_API = {{LIVE_API}};

if (LIVE_API) document.getElementById("livePanel").style.display = "block";
const sceneSelect = document.getElementById("sceneSelect");
if (LIVE_API && SCENES_LIST.length > 0) {
  sceneSelect.style.display = "inline-block";
  for (const s of SCENES_LIST) {
    const opt = document.createElement("option");
    opt.value = s.id; opt.textContent = s.label;
    sceneSelect.appendChild(opt);
  }
  sceneSelect.onchange = async e => {
    const res = await fetch("/api/scene?id=" + encodeURIComponent(e.target.value)).then(r=>r.json()).catch(()=>null);
    if (res && res.ok) {
      TELEMETRY_BY_CLIP = res.telemetry_by_clip || {};
      sceneB = res.glb_b_b64 ? parseGLB(b64ToBuf(res.glb_b_b64)) : null;
      loadPrimaryBuffer(b64ToBuf(res.glb_a_b64));
    }
  };
}

function b64ToBuf(b64) {
  if (!b64) return null;
  const bin = atob(b64), u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  return u8.buffer;
}

// Minimal pure-JS math (vec3, quat xyzw, mat4 column-major)
function qNorm(q){const l=Math.hypot(q[0],q[1],q[2],q[3])||1;return [q[0]/l,q[1]/l,q[2]/l,q[3]/l];}
function qSlerp(a,b,t){
  let d=a[0]*b[0]+a[1]*b[1]+a[2]*b[2]+a[3]*b[3];
  let bx=b[0],by=b[1],bz=b[2],bw=b[3];
  if(d<0){d=-d;bx=-bx;by=-by;bz=-bz;bw=-bw;}
  if(d>0.9995) return qNorm([a[0]+t*(bx-a[0]),a[1]+t*(by-a[1]),a[2]+t*(bz-a[2]),a[3]+t*(bw-a[3])]);
  const th=Math.acos(Math.min(1,d)), st=Math.sin(th), wa=Math.sin((1-t)*th)/st, wb=Math.sin(t*th)/st;
  return [a[0]*wa+bx*wb,a[1]*wa+by*wb,a[2]*wa+bz*wb,a[3]*wa+bw*wb];
}
function trsMat4(t,q,s){
  const [x,y,z,w]=q, x2=x+x,y2=y+y,z2=z+z;
  const xx=x*x2,xy=x*y2,xz=x*z2,yy=y*y2,yz=y*z2,zz=z*z2,wx=w*x2,wy=w*y2,wz=w*z2;
  const sx=s[0],sy=s[1],sz=s[2];
  return new Float32Array([
    (1-(yy+zz))*sx, (xy+wz)*sx, (xz-wy)*sx, 0,
    (xy-wz)*sy, (1-(xx+zz))*sy, (yz+wx)*sy, 0,
    (xz+wy)*sz, (yz-wx)*sz, (1-(xx+yy))*sz, 0,
    t[0], t[1], t[2], 1
  ]);
}
function mulMat4(A,B){
  const C=new Float32Array(16);
  for(let c=0;c<4;c++)for(let r=0;r<4;r++)
    C[c*4+r]=A[0*4+r]*B[c*4+0]+A[1*4+r]*B[c*4+1]+A[2*4+r]*B[c*4+2]+A[3*4+r]*B[c*4+3];
  return C;
}
function perspMat4(fovY,asp,n,f){
  const t=1/Math.tan(fovY/2), nf=1/(n-f);
  return new Float32Array([t/asp,0,0,0, 0,t,0,0, 0,0,(f+n)*nf,-1, 0,0,2*f*n*nf,0]);
}
function lookAtMat4(e,c,u){
  let zx=e[0]-c[0],zy=e[1]-c[1],zz=e[2]-c[2],zl=Math.hypot(zx,zy,zz)||1;zx/=zl;zy/=zl;zz/=zl;
  let xx=u[1]*zz-u[2]*zy,xy=u[2]*zx-u[0]*zz,xz=u[0]*zy-u[1]*zx,xl=Math.hypot(xx,xy,xz)||1;xx/=xl;xy/=xl;xz/=xl;
  const yx=zy*xz-zz*xy,yy=zz*xx-zx*xz,yz=zx*xy-zy*xx;
  return new Float32Array([xx,yx,zx,0, xy,yy,zy,0, xz,yz,zz,0, -(xx*e[0]+xy*e[1]+xz*e[2]),-(yx*e[0]+yy*e[1]+yz*e[2]),-(zx*e[0]+zy*e[1]+zz*e[2]),1]);
}

// Pure-JS glTF 2.0 binary (.glb) loader
function parseGLB(buf) {
  const dv = new DataView(buf);
  if (dv.getUint32(0, true) !== 0x46546C67) throw new Error("Not a valid GLB");
  const total = dv.getUint32(8, true);
  let p = 12, js = null, binOff = 0, binLen = 0;
  while (p + 8 <= total) {
    const ln = dv.getUint32(p, true), tp = dv.getUint32(p + 4, true); p += 8;
    if (tp === 0x4E4F534A) js = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, p, ln)));
    else if (tp === 0x004E4942) { binOff = p; binLen = ln; }
    p += (ln + 3) & ~3;
  }
  const NC = {SCALAR:1,VEC2:2,VEC3:3,VEC4:4,MAT4:16};
  function readAcc(idx) {
    const a = js.accessors[idx], bv = js.bufferViews[a.bufferView];
    const n = NC[a.type], cnt = a.count;
    const off = binOff + (bv.byteOffset || 0) + (a.byteOffset || 0);
    const ct = a.componentType;
    const bpe = ct===5126?4:ct===5125?4:ct===5123?2:ct===5122?2:1;
    const stride = bv.byteStride || (n * bpe);
    const out = (ct===5125||ct===5123||ct===5121) && !a.normalized ? new Uint32Array(cnt * n) : new Float32Array(cnt * n);
    for (let i = 0; i < cnt; i++) {
      const base = off + i * stride;
      for (let k = 0; k < n; k++) {
        const q = base + k * bpe;
        let v = ct===5126 ? dv.getFloat32(q,true) : ct===5125 ? dv.getUint32(q,true) : ct===5123 ? dv.getUint16(q,true) : ct===5121 ? dv.getUint8(q) : dv.getInt16(q,true);
        if (a.normalized) v /= (ct===5123?65535:255);
        out[i*n+k] = v;
      }
    }
    return out;
  }
  const nodes = (js.nodes || []).map((nd, i) => ({
    name: nd.name || ("node_" + i),
    t: nd.translation ? nd.translation.slice() : [0,0,0],
    r: nd.rotation ? nd.rotation.slice() : [0,0,0,1],
    s: nd.scale ? nd.scale.slice() : [1,1,1],
    tailWorld: (nd.extras && nd.extras.motionlab_tail) ? nd.extras.motionlab_tail.slice() : null,
    tailLen: 0,
    children: nd.children || [],
    parent: -1
  }));
  nodes.forEach((n, i) => n.children.forEach(c => nodes[c].parent = i));
  // Topo order + rest world matrices so leaf bones know their exact tail length along local +Y
  const order = [], seen = new Set();
  function visit(i){ if(seen.has(i))return; if(nodes[i].parent>=0)visit(nodes[i].parent); seen.add(i); order.push(i); }
  for(let i=0;i<nodes.length;i++) visit(i);
  const Wrest = new Array(nodes.length);
  for(const ni of order){
    const nd = nodes[ni], L = trsMat4(nd.t, nd.r, nd.s);
    Wrest[ni] = nd.parent >= 0 ? mulMat4(Wrest[nd.parent], L) : L;
  }
  for(let i=0;i<nodes.length;i++){
    const nd = nodes[i], hx = Wrest[i][12], hy = Wrest[i][13], hz = Wrest[i][14];
    if(nd.tailWorld){
      nd.tailLen = Math.hypot(nd.tailWorld[0]-hx, nd.tailWorld[1]-hy, nd.tailWorld[2]-hz);
    }
  }

  const mNodeIdx = (js.nodes||[]).findIndex(n => n.mesh !== undefined && n.skin !== undefined);
  const pickIdx = mNodeIdx >= 0 ? mNodeIdx : (js.nodes||[]).findIndex(n => n.mesh !== undefined);
  let posList=[], nrmList=[], uvList=[], colList=[], jntList=[], wgtList=[], idxList=[], vBase=0;
  const posAccBase = new Map();
  let baseColor = [0.78, 0.72, 0.64], texBlobUrl = null;
  if (pickIdx >= 0) {
    const mesh = js.meshes[js.nodes[pickIdx].mesh];
    for (const prim of mesh.primitives) {
      if ((prim.mode ?? 4) !== 4) continue;
      const pAcc = prim.attributes.POSITION;
      let primBase = posAccBase.get(pAcc);
      let nv = 0;
      if (primBase === undefined) {
        primBase = vBase;
        posAccBase.set(pAcc, primBase);
        const P = readAcc(pAcc);
        nv = P.length / 3;
        const N = prim.attributes.NORMAL !== undefined ? readAcc(prim.attributes.NORMAL) : new Float32Array(nv*3);
        const UV = prim.attributes.TEXCOORD_0 !== undefined ? readAcc(prim.attributes.TEXCOORD_0) : new Float32Array(nv*2);
        let C = null;
        if (prim.attributes.COLOR_0 !== undefined) {
          const rawC = readAcc(prim.attributes.COLOR_0);
          if (rawC.length === nv * 4) {
            C = new Float32Array(nv * 3);
            for (let k = 0; k < nv; k++) { C[k*3]=rawC[k*4]; C[k*3+1]=rawC[k*4+1]; C[k*3+2]=rawC[k*4+2]; }
          } else C = new Float32Array(rawC);
        } else {
          C = new Float32Array(nv * 3); C.fill(1.0);
        }
        const J = prim.attributes.JOINTS_0 !== undefined ? readAcc(prim.attributes.JOINTS_0) : new Uint32Array(nv*4);
        const W = prim.attributes.WEIGHTS_0 !== undefined ? readAcc(prim.attributes.WEIGHTS_0) : new Float32Array(nv*4);
        posList.push(P); nrmList.push(N); uvList.push(UV); colList.push(C); jntList.push(J); wgtList.push(W);
        vBase += nv;
      } else {
        nv = js.accessors[pAcc].count;
      }
      const I = prim.indices !== undefined ? readAcc(prim.indices) : Uint32Array.from({length:nv},(_,k)=>k);
      const shifted = new Uint32Array(I.length);
      for(let k=0;k<I.length;k++) shifted[k] = I[k] + primBase;
      idxList.push(shifted);
      if (prim.material !== undefined && js.materials && js.materials[prim.material]) {
        const pbr = js.materials[prim.material].pbrMetallicRoughness || {};
        if (pbr.baseColorFactor) baseColor = [pbr.baseColorFactor[0], pbr.baseColorFactor[1], pbr.baseColorFactor[2]];
        if (!texBlobUrl && pbr.baseColorTexture && js.textures && js.images) {
          const ti = js.textures[pbr.baseColorTexture.index];
          const im = ti && js.images[ti.source];
          if (im && im.bufferView !== undefined) {
            const bv = js.bufferViews[im.bufferView];
            const bytes = new Uint8Array(buf, binOff + (bv.byteOffset || 0), bv.byteLength);
            texBlobUrl = URL.createObjectURL(new Blob([bytes], {type: im.mimeType || "image/png"}));
          }
        }
      }
    }
  }
  function cat(arrs, Ctor){ const n=arrs.reduce((s,a)=>s+a.length,0), o=new Ctor(n); let p=0; for(const a of arrs){o.set(a,p);p+=a.length;} return o; }
  const pos = cat(posList, Float32Array), nrm = cat(nrmList, Float32Array), uvs = cat(uvList, Float32Array), vcol = cat(colList, Float32Array);
  const jnt = cat(jntList, Uint32Array), wgt = cat(wgtList, Float32Array), tris = cat(idxList, Uint32Array);

  let joints = [], ibm = [];
  if (pickIdx >= 0 && js.nodes[pickIdx].skin !== undefined) {
    const sk = js.skins[js.nodes[pickIdx].skin];
    joints = sk.joints;
    const rawIbm = sk.inverseBindMatrices !== undefined ? readAcc(sk.inverseBindMatrices) : null;
    for (let j = 0; j < joints.length; j++) {
      ibm.push(rawIbm ? rawIbm.subarray(j*16, j*16+16) : new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]));
    }
  }
  const clips = {};
  for (const an of (js.animations || [])) {
    const chs = {};
    let maxT = 0;
    for (const ch of an.channels) {
      const sm = an.samplers[ch.sampler], nd = ch.target.node, path = ch.target.path;
      const t = readAcc(sm.input), v = readAcc(sm.output);
      if (t.length && t[t.length-1] > maxT) maxT = t[t.length-1];
      if (!chs[nd]) chs[nd] = {};
      chs[nd][path] = {t, v};
    }
    clips[an.name || "clip"] = {length: maxT, channels: chs};
  }
  // Compute full 3D bounds so horizontal creatures (spiders, serpents) center & frame accurately
  let minX=1e9, maxX=-1e9, minY=1e9, maxY=-1e9, minZ=1e9, maxZ=-1e9;
  for(let i=0;i<pos.length;i+=3){
    if(pos[i]<minX)minX=pos[i]; if(pos[i]>maxX)maxX=pos[i];
    if(pos[i+1]<minY)minY=pos[i+1]; if(pos[i+1]>maxY)maxY=pos[i+1];
    if(pos[i+2]<minZ)minZ=pos[i+2]; if(pos[i+2]>maxZ)maxZ=pos[i+2];
  }
  const height = (maxY > minY) ? (maxY - minY) : 1.0;
  const span = (maxX > minX) ? Math.hypot(maxX - minX, height, maxZ - minZ) : 2.0;
  const center = [(minX+maxX)*0.5 || 0, (minY+maxY)*0.45 || 0.5, (minZ+maxZ)*0.5 || 0];
  let hasWeapon = false, weaponMinY = 0.0, weaponMaxY = 0.95;
  const propNodeIdx = nodes.findIndex(nd => nd.name === "Bip01 Prop2");
  const propW = propNodeIdx >= 0 ? Wrest[propNodeIdx] : null;
  let wMin = 1e9, wMax = -1e9;
  for (let i = 0, nvAll = vcol.length / 3; i < nvAll; i++) {
    if (vcol[i*3+2] - vcol[i*3] > 0.10) {
      hasWeapon = true;
      if (propW) {
        const dx = pos[i*3] - propW[12], dy = pos[i*3+1] - propW[13], dz = pos[i*3+2] - propW[14];
        const along = dx * propW[4] + dy * propW[5] + dz * propW[6];
        if (along < wMin) wMin = along;
        if (along > wMax) wMax = along;
      }
    }
  }
  if (hasWeapon && wMax > wMin) { weaponMinY = wMin; weaponMaxY = wMax; }
  const scObj = {nodes, order, joints, ibm, pos, nrm, uvs, vcol, jnt, wgt, tris, clips, baseColor, height, span, center,
                 hasWeapon, weaponMinY, weaponMaxY,
                 glTex: null, hasTex: false, skinnedPos: new Float32Array(pos), skinnedNrm: new Float32Array(nrm)};
  if (texBlobUrl && gl) {
    const img = new Image();
    img.onload = () => {
      const tx = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tx);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      scObj.glTex = tx; scObj.hasTex = true;
      URL.revokeObjectURL(texBlobUrl);
    };
    img.src = texBlobUrl;
  }
  return scObj;
}

function sampleScene(sc, clipName, timeS) {
  const N = sc.nodes.length;
  const W = new Array(N);
  const clip = clipName && sc.clips[clipName] ? sc.clips[clipName] : null;
  for (const ni of sc.order) {
    const nd = sc.nodes[ni];
    let t = nd.t, r = nd.r, s = nd.s;
    const ch = clip ? clip.channels[ni] : null;
    if (ch) {
      if (ch.translation) t = sampleVec(ch.translation, timeS, 3);
      if (ch.rotation) r = sampleQuat(ch.rotation, timeS);
      if (ch.scale) s = sampleVec(ch.scale, timeS, 3);
    }
    const L = trsMat4(t, r, s);
    W[ni] = nd.parent >= 0 ? mulMat4(W[nd.parent], L) : L;
  }
  if (sc.joints.length > 0 && sc.pos.length > 0) {
    const M = sc.joints.map((ji, k) => mulMat4(W[ji], sc.ibm[k]));
    const P = sc.pos, Nr = sc.nrm, J = sc.jnt, Wg = sc.wgt, outP = sc.skinnedPos, outN = sc.skinnedNrm;
    const nv = P.length / 3;
    for (let i = 0; i < nv; i++) {
      const i3 = i*3, i4 = i*4;
      const px=P[i3], py=P[i3+1], pz=P[i3+2], nx=Nr[i3], ny=Nr[i3+1], nz=Nr[i3+2];
      let ox=0,oy=0,oz=0, onx=0,ony=0,onz=0, ws=0;
      for (let k = 0; k < 4; k++) {
        const w = Wg[i4+k]; if (w <= 1e-6) continue;
        ws += w; const m = M[J[i4+k]];
        ox += w * (m[0]*px + m[4]*py + m[8]*pz + m[12]);
        oy += w * (m[1]*px + m[5]*py + m[9]*pz + m[13]);
        oz += w * (m[2]*px + m[6]*py + m[10]*pz + m[14]);
        onx += w * (m[0]*nx + m[4]*ny + m[8]*nz);
        ony += w * (m[1]*nx + m[5]*ny + m[9]*nz);
        onz += w * (m[2]*nx + m[6]*ny + m[10]*nz);
      }
      if (ws <= 1e-6) { ox=px; oy=py; oz=pz; onx=nx; ony=ny; onz=nz; }
      const nl = Math.hypot(onx,ony,onz)||1;
      outP[i3]=ox; outP[i3+1]=oy; outP[i3+2]=oz;
      outN[i3]=onx/nl; outN[i3+1]=ony/nl; outN[i3+2]=onz/nl;
    }
  }
  return W;
}

function findSpan(ts, t) {
  if (ts.length <= 1 || t <= ts[0]) return [0, 0, 0];
  const last = ts.length - 1;
  if (t >= ts[last]) return [last, last, 0];
  let lo = 0, hi = last;
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (ts[mid] <= t) lo = mid; else hi = mid; }
  return [lo, hi, (t - ts[lo]) / Math.max(1e-8, ts[hi] - ts[lo])];
}
function sampleVec(tr, t, k) {
  const [i0, i1, u] = findSpan(tr.t, t), v = tr.v, o = new Array(k);
  for (let c = 0; c < k; c++) o[c] = v[i0*k+c]*(1-u) + v[i1*k+c]*u;
  return o;
}
function sampleQuat(tr, t) {
  const [i0, i1, u] = findSpan(tr.t, t), v = tr.v;
  return qSlerp([v[i0*4],v[i0*4+1],v[i0*4+2],v[i0*4+3]], [v[i1*4],v[i1*4+1],v[i1*4+2],v[i1*4+3]], u);
}

// WebGL2 Renderer
const canvas = document.getElementById("gl");
const gl = canvas.getContext("webgl2", {antialias: true, alpha: false});
function compileProg(vsSrc, fsSrc) {
  const s = (t, src) => { const sh = gl.createShader(t); gl.shaderSource(sh, src); gl.compileShader(sh); if(!gl.getShaderParameter(sh,gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh)); return sh; };
  const p = gl.createProgram(); gl.attachShader(p, s(gl.VERTEX_SHADER, vsSrc)); gl.attachShader(p, s(gl.FRAGMENT_SHADER, fsSrc)); gl.linkProgram(p); return p;
}

const meshProg = gl ? compileProg(`#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNrm;
layout(location=2) in vec2 aUv;
layout(location=3) in vec3 aCol;
uniform mat4 uVP;
uniform vec3 uOffset;
out vec3 vNrm; out vec3 vPos; out vec2 vUv; out vec3 vCol;
void main(){
  vec3 wp = aPos + uOffset;
  vPos = wp; vNrm = aNrm; vUv = aUv; vCol = aCol;
  gl_Position = uVP * vec4(wp, 1.0);
}`, `#version 300 es
precision highp float;
in vec3 vNrm; in vec3 vPos; in vec2 vUv; in vec3 vCol;
uniform vec3 uEye; uniform vec3 uColor; uniform float uAlpha; uniform float uHeight;
uniform int uHasTex; uniform sampler2D uTex;
out vec4 fragColor;
void main(){
  vec3 N = normalize(vNrm);
  vec3 V = normalize(uEye - vPos);
  if (dot(N, V) < 0.0) N = -N;
  float isMetal = step(0.10, vCol.b - vCol.r);
  vec3 albedo = mix(uColor * vCol, vCol, isMetal);
  if (uHasTex == 1 && isMetal < 0.5) albedo = uColor * texture(uTex, vUv).rgb * vCol;
  else if (isMetal < 0.5) {
    float groundAo = smoothstep(-0.02, 0.28 * max(uHeight, 0.35), vPos.y);
    albedo *= (0.76 + 0.24 * groundAo);
  }
  vec3 Lkey = normalize(vec3(0.48, 0.82, 0.55));
  vec3 Lfill = normalize(vec3(-0.65, 0.25, 0.40));
  vec3 Lrim = normalize(vec3(-0.45, 0.52, -0.75));
  float key = max(dot(N, Lkey), 0.0);
  float fill = max(dot(N, Lfill), 0.0);
  float hemi = 0.5 + 0.5 * N.y;
  float rim = pow(1.0 - max(dot(N, V), 0.0), 2.5) * max(dot(N, Lrim), 0.0);
  vec3 H = normalize(Lkey + V);
  float spec = mix(pow(max(dot(N, H), 0.0), 34.0) * 0.24, pow(max(dot(N, H), 0.0), 60.0) * 0.62, isMetal);
  vec3 specCol = mix(vec3(0.96,0.90,0.82), vec3(0.92,0.96,1.0), isMetal);
  vec3 lit = albedo * (0.20 + 0.16 * hemi + 0.70 * key + 0.14 * fill)
           + specCol*spec + vec3(0.35,0.58,0.82)*rim*(0.44 + 0.26 * isMetal);
  fragColor = vec4(lit, uAlpha);
}`) : null;

const lineProg = gl ? compileProg(`#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec4 aCol;
uniform mat4 uVP;
out vec4 vCol;
void main(){ vCol = aCol; gl_Position = uVP * vec4(aPos, 1.0); gl_PointSize = 5.5; }`,
`#version 300 es
precision highp float;
in vec4 vCol; out vec4 fragColor;
void main(){ fragColor = vCol; }`) : null;

let sceneA = null, sceneB = null, activeClip = "", curTime = 0, playing = true;
let camYaw = 38, camPitch = 16, camDist = 4.2, camTarget = [0, 0.9, 0];
let showMesh = true, showBones = true, showPhysics = true, showTrail = true, showGhost = true;
let ribbonTrail = []; // [{base, tip}] for weapon blades
let fistTrail = [];   // [{lh, le, rh, re, lf, rf}] for unarmed boxing/kick strikes

const vaoMesh = gl ? gl.createVertexArray() : null;
const bufPos = gl ? gl.createBuffer() : null, bufNrm = gl ? gl.createBuffer() : null, bufUv = gl ? gl.createBuffer() : null, bufCol = gl ? gl.createBuffer() : null, bufIdx = gl ? gl.createBuffer() : null;
const vaoLine = gl ? gl.createVertexArray() : null, bufLine = gl ? gl.createBuffer() : null;

function bindToggle(id, getter, setter) {
  const b = document.getElementById(id);
  b.onclick = () => { setter(!getter()); b.classList.toggle("active", getter()); };
}
bindToggle("btnMesh", ()=>showMesh, v=>showMesh=v);
bindToggle("btnBones", ()=>showBones, v=>showBones=v);
bindToggle("btnPhysics", ()=>showPhysics, v=>showPhysics=v);
bindToggle("btnTrail", ()=>showTrail, v=>showTrail=v);
bindToggle("btnGhost", ()=>showGhost, v=>showGhost=v);

document.querySelectorAll("[data-cam]").forEach(btn => {
  btn.onclick = () => { const [y,p] = btn.dataset.cam.split(",").map(Number); camYaw = y; camPitch = p; };
});

// Mouse orbit + zoom + pan
let dragMode = 0, lx = 0, ly = 0;
canvas.addEventListener("mousedown", e => { dragMode = e.button === 2 || e.shiftKey ? 2 : 1; lx = e.clientX; ly = e.clientY; });
window.addEventListener("mouseup", () => dragMode = 0);
canvas.addEventListener("contextmenu", e => e.preventDefault());
window.addEventListener("mousemove", e => {
  if (!dragMode) return;
  const dx = e.clientX - lx, dy = e.clientY - ly; lx = e.clientX; ly = e.clientY;
  if (dragMode === 1) { camYaw -= dx * 0.45; camPitch = Math.max(-25, Math.min(88, camPitch + dy * 0.35)); }
  else { camTarget[1] += dy * 0.004 * camDist; }
});
canvas.addEventListener("wheel", e => { e.preventDefault(); camDist = Math.max(0.6, Math.min(25, camDist * (1 + e.deltaY * 0.001))); }, {passive:false});

function loadPrimaryBuffer(buf) {
  sceneA = parseGLB(buf);
  camTarget = sceneA.center.slice();
  camDist = Math.max(1.6, sceneA.span * 1.45, sceneA.height * 2.25);
  const sel = document.getElementById("clipSelect");
  sel.innerHTML = "";
  const names = Object.keys(sceneA.clips);
  const pref = names.includes("walk") ? "walk" : (names[0] || "");
  for (const nm of (names.length ? names : ["(rest pose)"])) {
    const opt = document.createElement("option"); opt.value = nm; opt.textContent = nm;
    if (nm === pref) opt.selected = true;
    sel.appendChild(opt);
  }
  activeClip = pref;
  TELEMETRY = (TELEMETRY_BY_CLIP && TELEMETRY_BY_CLIP[activeClip]) || TELEMETRY_BY_CLIP[names[0]] || {};
  curTime = 0; ribbonTrail = []; fistTrail = [];
  document.getElementById("stBones").textContent = `${sceneA.joints.length} bones`;
  document.getElementById("stTris").textContent = `${(sceneA.tris.length/3)|0} tris`;
  updateTelemetryLabels();
}

function updateTelemetryLabels() {
  TELEMETRY = (TELEMETRY_BY_CLIP && TELEMETRY_BY_CLIP[activeClip]) || TELEMETRY || {};
  const tech = (TELEMETRY && TELEMETRY.technique) || {};
  document.getElementById("stTech").textContent = tech.cat ? `${tech.cat} · ${tech.direction_name || "strike"}` : (tech.dodge ? "dodge" : "-");
  document.getElementById("stHit").textContent = tech.hit_time_s !== undefined ? `${tech.hit_time_s}s · ${tech.reach}m (${tech.peak_speed_m_s||0} m/s)` : "-";
}

document.getElementById("clipSelect").onchange = e => { activeClip = e.target.value; curTime = 0; ribbonTrail = []; fistTrail = []; updateTelemetryLabels(); };
const btnPlay = document.getElementById("btnPlay");
btnPlay.onclick = () => { playing = !playing; btnPlay.textContent = playing ? "Pause" : "Play"; };
const scrubber = document.getElementById("scrubber");
scrubber.oninput = () => {
  if (!sceneA || !sceneA.clips[activeClip]) return;
  playing = false; btnPlay.textContent = "Play";
  curTime = (scrubber.value / 1000) * sceneA.clips[activeClip].length;
  ribbonTrail = []; fistTrail = [];
};
document.getElementById("btnPrev").onclick = () => { playing = false; btnPlay.textContent = "Play"; curTime = Math.max(0, curTime - 1/30); };
document.getElementById("btnNext").onclick = () => {
  playing = false; btnPlay.textContent = "Play";
  const L = (sceneA && sceneA.clips[activeClip]) ? sceneA.clips[activeClip].length : 1;
  curTime = Math.min(L, curTime + 1/30);
};
window.addEventListener("keydown", e => { if (e.code === "Space" && e.target.tagName !== "TEXTAREA") { e.preventDefault(); btnPlay.click(); } });

// Drag & Drop .glb support
const dz = document.getElementById("dropZone"), fi = document.getElementById("fileInput");
dz.onclick = () => fi.click();
fi.onchange = async e => { if (e.target.files[0]) loadPrimaryBuffer(await e.target.files[0].arrayBuffer()); };
for (const el of [dz, document.getElementById("dropTarget")]) {
  el.addEventListener("dragover", e => { e.preventDefault(); dz.classList.add("drag"); });
  el.addEventListener("dragleave", () => dz.classList.remove("drag"));
  el.addEventListener("drop", async e => {
    e.preventDefault(); dz.classList.remove("drag");
    const f = e.dataTransfer.files[0];
    if (!f) return;
    const buf = await f.arrayBuffer();
    if (e.shiftKey) sceneB = parseGLB(buf);
    else {
      loadPrimaryBuffer(buf);
      if (LIVE_API) {
        const u8 = new Uint8Array(buf); let bin = "";
        for (let i = 0; i < u8.length; i += 8192) bin += String.fromCharCode.apply(null, u8.subarray(i, i + 8192));
        const res = await fetch("/api/telemetry", {method:"POST", body:JSON.stringify({glb_b64: btoa(bin)})}).then(r=>r.json()).catch(()=>null);
        if (res && res.ok) { TELEMETRY_BY_CLIP = res.telemetry_by_clip || {}; updateTelemetryLabels(); }
      }
    }
  });
}

if (LIVE_API) {
  document.getElementById("btnPackMod").onclick = async () => {
    const st = document.getElementById("liveStatus");
    st.textContent = "Packaging playable Kenshi/Meitou mod...";
    const res = await fetch("/api/package_mod", {method:"POST", body:JSON.stringify({mod_name:"PZAMotionStudioMod"})}).then(r=>r.json());
    if (res && res.ok) {
      const a = document.createElement("a");
      a.href = "data:application/zip;base64," + res.zip_b64;
      a.download = "PZAMotionStudioMod.zip";
      a.click();
      st.textContent = `Exported ${res.summary.mod_name}.zip (${res.summary.files.length} files)`;
    } else st.textContent = "Error: " + (res ? res.error : "failed");
  };
}

function drawMeshScene(sc, vp, eye, color, alpha, offset=[0,0,0], allowTex=true) {
  if (!sc || !sc.tris.length) return;
  gl.useProgram(meshProg);
  gl.bindVertexArray(vaoMesh);
  gl.bindBuffer(gl.ARRAY_BUFFER, bufPos); gl.bufferData(gl.ARRAY_BUFFER, sc.skinnedPos, gl.DYNAMIC_DRAW);
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, bufNrm); gl.bufferData(gl.ARRAY_BUFFER, sc.skinnedNrm, gl.DYNAMIC_DRAW);
  gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, bufUv); gl.bufferData(gl.ARRAY_BUFFER, sc.uvs, gl.DYNAMIC_DRAW);
  gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, bufCol); gl.bufferData(gl.ARRAY_BUFFER, sc.vcol, gl.DYNAMIC_DRAW);
  gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 3, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, bufIdx); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, sc.tris, gl.DYNAMIC_DRAW);
  gl.uniformMatrix4fv(gl.getUniformLocation(meshProg, "uVP"), false, vp);
  gl.uniform3fv(gl.getUniformLocation(meshProg, "uEye"), eye);
  gl.uniform3fv(gl.getUniformLocation(meshProg, "uColor"), color);
  gl.uniform3fv(gl.getUniformLocation(meshProg, "uOffset"), offset);
  gl.uniform1f(gl.getUniformLocation(meshProg, "uAlpha"), alpha);
  gl.uniform1f(gl.getUniformLocation(meshProg, "uHeight"), sc.height || 1.0);
  const useTx = (allowTex && sc.hasTex && sc.glTex) ? 1 : 0;
  gl.uniform1i(gl.getUniformLocation(meshProg, "uHasTex"), useTx);
  if (useTx) {
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, sc.glTex);
    gl.uniform1i(gl.getUniformLocation(meshProg, "uTex"), 0);
  }
  if (alpha < 0.99) { gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); }
  gl.drawElements(gl.TRIANGLES, sc.tris.length, gl.UNSIGNED_INT, 0);
  if (alpha < 0.99) gl.disable(gl.BLEND);
}

function pushPoint(arr, a, col) {
  arr.push(a[0],a[1],a[2], col[0],col[1],col[2],col[3]);
}

function pushLine(arr, a, b, col) {
  arr.push(a[0],a[1],a[2], col[0],col[1],col[2],col[3], b[0],b[1],b[2], col[0],col[1],col[2],col[3]);
}
function pushTri(arr, a, b, c, col) {
  arr.push(
    a[0],a[1],a[2],col[0],col[1],col[2],col[3],
    b[0],b[1],b[2],col[0],col[1],col[2],col[3],
    c[0],c[1],c[2],col[0],col[1],col[2],col[3]
  );
}

function drawSparkline(frameIdx, totalFrames) {
  const cv = document.getElementById("chartZmp");
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  const zmp = (TELEMETRY && TELEMETRY.zmp_outside_m) || [];
  if (zmp.length > 1) {
    const mx = Math.max(0.15, ...zmp);
    ctx.strokeStyle = "#39d2c0"; ctx.lineWidth = 1.8; ctx.beginPath();
    for (let i = 0; i < zmp.length; i++) {
      const x = (i / (zmp.length - 1)) * (W - 8) + 4;
      const y = H - 6 - (zmp[i] / mx) * (H - 14);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }
  if (totalFrames > 1) {
    const px = (frameIdx / (totalFrames - 1)) * (W - 8) + 4;
    ctx.strokeStyle = "#f07946"; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(px, 2); ctx.lineTo(px, H - 2); ctx.stroke();
  }
}

let lastNow = performance.now();
function tick(now) {
  const dt = Math.min(0.1, (now - lastNow) / 1000); lastNow = now;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const cw = Math.max(1, (canvas.clientWidth * dpr) | 0), ch = Math.max(1, (canvas.clientHeight * dpr) | 0);
  if (canvas.width !== cw || canvas.height !== ch) { canvas.width = cw; canvas.height = ch; }

  if (gl) {
    gl.viewport(0, 0, cw, ch);
    gl.clearColor(0.08, 0.09, 0.11, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);

    const yr = camYaw * Math.PI / 180, pr = camPitch * Math.PI / 180;
    const eye = [
      camTarget[0] + Math.sin(yr) * Math.cos(pr) * camDist,
      camTarget[1] + Math.sin(pr) * camDist,
      camTarget[2] + Math.cos(yr) * Math.cos(pr) * camDist
    ];
    const vp = mulMat4(perspMat4(36 * Math.PI / 180, cw / ch, 0.05, 80.0), lookAtMat4(eye, camTarget, [0,1,0]));

    // 1. Metric 0.5m Floor Grid
    const lines = [], ribbonTris = [], jointPts = [];
    const floorY = (TELEMETRY && TELEMETRY.floor_y !== undefined) ? TELEMETRY.floor_y : 0.0;
    for (let g = -6; g <= 6; g++) {
      const v = g * 0.5, c = g === 0 ? [0.34,0.39,0.48,0.85] : [0.20,0.23,0.29,0.55];
      pushLine(lines, [v, floorY, -3], [v, floorY, 3], c);
      pushLine(lines, [-3, floorY, v], [3, floorY, v], c);
    }

    if (sceneA) {
      const clipObj = sceneA.clips[activeClip];
      const L = clipObj ? Math.max(0.001, clipObj.length) : 1.0;
      if (playing && clipObj) {
        const spd = parseFloat(document.getElementById("speedSelect").value || "1");
        curTime += dt * spd;
        if (curTime > L) { curTime = curTime % L; ribbonTrail = []; fistTrail = []; }
      }
      scrubber.value = Math.round((curTime / L) * 1000);
      const telTimes = (TELEMETRY && TELEMETRY.times) || [];
      const totalF = telTimes.length || Math.max(2, Math.round(L * 30) + 1);
      const fIdx = Math.min(totalF - 1, Math.max(0, Math.round((curTime / L) * (totalF - 1))));
      document.getElementById("timeReadout").textContent = `${curTime.toFixed(2)}s / ${L.toFixed(2)}s (F${fIdx})`;
      drawSparkline(fIdx, totalF);

      const WA = sampleScene(sceneA, activeClip, curTime);
      if (showMesh) drawMeshScene(sceneA, vp, eye, sceneA.baseColor, 1.0, [0,0,0], true);

      if (sceneB && showGhost) {
        const bClip = sceneB.clips[activeClip] ? activeClip : Object.keys(sceneB.clips)[0];
        sampleScene(sceneB, bClip, curTime);
        drawMeshScene(sceneB, vp, eye, [0.48, 0.56, 1.0], 0.36, [0,0,0], false);
      }

      // Weapon-arc 3D ribbon trail (armed scenes) OR dual-fist & kick strike ribbons (unarmed boxing/martial arts)
      const propJoint = sceneA.joints.findIndex(ji => sceneA.nodes[ji].name === "Bip01 Prop2");
      const techCat = (TELEMETRY && TELEMETRY.technique && TELEMETRY.technique.cat) || "";
      const isUnarmedClip = !sceneA.hasWeapon && (techCat === "unarmed" || /unarmed|boxing|kickboxing|jab|cross|punch|flurry|exchange|kick|knockdown|walk|run|idle|roll|jump/i.test(activeClip));
      if (!isUnarmedClip && propJoint >= 0) {
        const M = WA[sceneA.joints[propJoint]];
        const tipLen = sceneA.hasWeapon ? Math.max(0.65, sceneA.weaponMaxY) : 0.95;
        const baseOff = (sceneA.hasWeapon && tipLen > 1.25) ? 0.62 : 0.0;
        const base = [M[12] + M[4]*baseOff, M[13] + M[5]*baseOff, M[14] + M[6]*baseOff];
        const tip = [M[12] + M[4]*tipLen, M[13] + M[5]*tipLen, M[14] + M[6]*tipLen];
        if (playing || ribbonTrail.length === 0) {
          ribbonTrail.push({base, tip});
          if (ribbonTrail.length > 14) ribbonTrail.shift();
        }
        if (showTrail) {
          pushLine(lines, base, tip, [1.0, 0.88, 0.55, 1.0]);
          for (let k = 1; k < ribbonTrail.length; k++) {
            const a0 = ribbonTrail[k-1], a1 = ribbonTrail[k];
            const al = (k / ribbonTrail.length) * 0.42;
            pushTri(ribbonTris, a0.base, a0.tip, a1.tip, [0.96, 0.48, 0.24, al]);
            pushTri(ribbonTris, a0.base, a1.tip, a1.base, [0.96, 0.48, 0.24, al]);
          }
        }
      } else if (isUnarmedClip) {
        const findNodePos = nm => {
          const j = sceneA.joints.findIndex(ji => sceneA.nodes[ji].name === nm);
          if (j < 0) return null;
          const M = WA[sceneA.joints[j]];
          return [M[12], M[13], M[14]];
        };
        const lh = findNodePos("Bip01 L Hand"), le = findNodePos("Bip01 L Forearm");
        const rh = findNodePos("Bip01 R Hand"), re = findNodePos("Bip01 R Forearm");
        const lf = findNodePos("Bip01 L Foot"), lt = findNodePos("Bip01 L Toe0");
        const rf = findNodePos("Bip01 R Foot"), rt = findNodePos("Bip01 R Toe0");
        if (lh && rh && (playing || fistTrail.length === 0)) {
          const fistTip = (h, e) => {
            if (!e) return [h[0], h[1] + 0.06, h[2]];
            const dx = h[0]-e[0], dy = h[1]-e[1], dz = h[2]-e[2], l = Math.hypot(dx,dy,dz)||1;
            return [h[0] + (dx/l)*0.09, h[1] + (dy/l)*0.09, h[2] + (dz/l)*0.09];
          };
          fistTrail.push({
            lh, lt_h: fistTip(lh, le),
            rh, rt_h: fistTip(rh, re),
            lf, lt_f: lt || (lf && [lf[0], lf[1]+0.08, lf[2]]),
            rf, rt_f: rt || (rf && [rf[0], rf[1]+0.08, rf[2]])
          });
          if (fistTrail.length > 13) fistTrail.shift();
        }
        if (showTrail && fistTrail.length > 1) {
          for (let k = 1; k < fistTrail.length; k++) {
            const a0 = fistTrail[k-1], a1 = fistTrail[k], u = k / fistTrail.length;
            const dL = Math.hypot(a1.lt_h[0]-a0.lt_h[0], a1.lt_h[1]-a0.lt_h[1], a1.lt_h[2]-a0.lt_h[2]);
            const dR = Math.hypot(a1.rt_h[0]-a0.rt_h[0], a1.rt_h[1]-a0.rt_h[1], a1.rt_h[2]-a0.rt_h[2]);
            if (dL > 0.012) {
              const al = Math.min(0.46, u * dL * 5.5);
              pushTri(ribbonTris, a0.lh, a0.lt_h, a1.lt_h, [0.22, 0.84, 0.96, al]);
              pushTri(ribbonTris, a0.lh, a1.lt_h, a1.lh, [0.22, 0.84, 0.96, al]);
              pushLine(lines, a0.lt_h, a1.lt_h, [0.45, 0.94, 1.0, Math.min(0.9, al*2)]);
            }
            if (dR > 0.012) {
              const al = Math.min(0.48, u * dR * 5.5);
              pushTri(ribbonTris, a0.rh, a0.rt_h, a1.rt_h, [0.96, 0.48, 0.24, al]);
              pushTri(ribbonTris, a0.rh, a1.rt_h, a1.rh, [0.96, 0.48, 0.24, al]);
              pushLine(lines, a0.rt_h, a1.rt_h, [1.0, 0.78, 0.42, Math.min(0.9, al*2)]);
            }
            for (const [f0, t0, f1, t1] of [[a0.lf, a0.lt_f, a1.lf, a1.lt_f], [a0.rf, a0.rt_f, a1.rf, a1.rt_f]]) {
              if (f0 && t0 && f1 && t1 && f1[1] > floorY + 0.22) {
                const dF = Math.hypot(t1[0]-t0[0], t1[1]-t0[1], t1[2]-t0[2]);
                if (dF > 0.018) {
                  const al = Math.min(0.48, u * dF * 5.0);
                  pushTri(ribbonTris, f0, t0, t1, [0.98, 0.78, 0.26, al]);
                  pushTri(ribbonTris, f0, t1, f1, [0.98, 0.78, 0.26, al]);
                }
              }
            }
          }
        }
      }

      // Clean Anatomical Skeleton Heatmap Overlay (full leaf bone tips + subtle socket links, no root-floor spike)
      let worstH = 0;
      const hMap = (TELEMETRY && TELEMETRY.hinge_off_deg) || {};
      const jointSet = new Set(sceneA.joints);
      for (const ji of sceneA.joints) {
        const nd = sceneA.nodes[ji];
        if (nd.name === "root" || nd.name === "Bip01" || nd.name.includes("Footsteps")) continue;
        const herr = (hMap[nd.name] && hMap[nd.name][fIdx]) || 0;
        if (herr > worstH) worstH = herr;
        if (!showBones) continue;
        const M = WA[ji];
        const pHead = [M[12], M[13], M[14]];
        const col = herr > 2.0 ? [1.0,0.32,0.32,0.95] : herr > 0.5 ? [0.96,0.69,0.25,0.95] : [0.26,0.88,0.54,0.92];
        pushPoint(jointPts, pHead, col);
        const jointKids = nd.children.filter(ci => jointSet.has(ci) && !sceneA.nodes[ci].name.includes("Prop"));
        if (jointKids.length === 1) {
          const kc = jointKids[0];
          const pChild = [WA[kc][12], WA[kc][13], WA[kc][14]];
          pushLine(lines, pHead, pChild, col);
        } else if (nd.tailLen > 1e-4) {
          const pTail = [pHead[0] + M[4]*nd.tailLen, pHead[1] + M[5]*nd.tailLen, pHead[2] + M[6]*nd.tailLen];
          pushLine(lines, pHead, pTail, col);
          if (jointKids.length === 0) pushPoint(jointPts, pTail, [0.39, 0.92, 0.78, 0.9]);
          for (const kc of jointKids) {
            const pChild = [WA[kc][12], WA[kc][13], WA[kc][14]];
            pushLine(lines, pHead, pChild, [0.26, 0.72, 0.62, 0.28]);
          }
        } else {
          for (const kc of jointKids) {
            const pChild = [WA[kc][12], WA[kc][13], WA[kc][14]];
            pushLine(lines, pHead, pChild, jointKids.length > 2 ? [0.26, 0.72, 0.62, 0.34] : col);
          }
        }
      }
      document.getElementById("stHinge").textContent = `${worstH.toFixed(2)}°`;

      // Cascadeur-style CoM, ZMP & Convex-Hull Support Polygon Gizmos
      if (TELEMETRY && TELEMETRY.com && TELEMETRY.com[fIdx]) {
        const com = TELEMETRY.com[fIdx], zmp = TELEMETRY.zmp[fIdx], zOut = TELEMETRY.zmp_outside_m[fIdx] || 0;
        document.getElementById("stZmp").textContent = `${(zOut*100).toFixed(1)} cm`;
        if (showPhysics) {
          const comGround = [com[0], floorY + 0.005, com[2]];
          pushLine(lines, com, comGround, [0.22, 0.82, 0.75, 0.85]);
          const r = 0.045;
          pushLine(lines, [com[0]-r,com[1],com[2]], [com[0]+r,com[1],com[2]], [0.22,0.82,0.75,1]);
          pushLine(lines, [com[0],com[1]-r,com[2]], [com[0],com[1]+r,com[2]], [0.22,0.82,0.75,1]);
          pushLine(lines, [com[0],com[1],com[2]-r], [com[0],com[1],com[2]+r], [0.22,0.82,0.75,1]);
          if (zmp) {
            const zCol = zOut > 0.04 ? [1.0,0.32,0.32,1] : [0.94,0.47,0.27,1];
            pushLine(lines, [zmp[0]-0.045,floorY+0.008,zmp[1]], [zmp[0]+0.045,floorY+0.008,zmp[1]], zCol);
            pushLine(lines, [zmp[0],floorY+0.008,zmp[1]-0.045], [zmp[0],floorY+0.008,zmp[1]+0.045], zCol);
          }
          const sup = (TELEMETRY.support && TELEMETRY.support[fIdx]) || [];
          if (sup.length >= 3) {
            const p0 = [sup[0][0], floorY + 0.003, sup[0][1]];
            for (let i = 1; i + 1 < sup.length; i++) {
              pushTri(ribbonTris, p0, [sup[i][0], floorY + 0.003, sup[i][1]], [sup[i+1][0], floorY + 0.003, sup[i+1][1]], [0.22, 0.82, 0.75, 0.09]);
            }
          }
          for (let i = 0; i < sup.length; i++) {
            const a = [sup[i][0], floorY + 0.006, sup[i][1]];
            const b = [sup[(i+1)%sup.length][0], floorY + 0.006, sup[(i+1)%sup.length][1]];
            if (sup.length >= 2) pushLine(lines, a, b, [0.22, 0.82, 0.75, 0.82]);
            pushPoint(jointPts, a, [0.22, 0.90, 0.82, 0.95]);
          }
        }
      }
    }

    // Draw Ribbon Trail / Support Fill + Gizmo Lines + Joint Markers
    gl.useProgram(lineProg);
    gl.bindVertexArray(vaoLine);
    gl.uniformMatrix4fv(gl.getUniformLocation(lineProg, "uVP"), false, vp);
    gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    if (ribbonTris.length) {
      gl.bindBuffer(gl.ARRAY_BUFFER, bufLine); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(ribbonTris), gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
      gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 28, 12);
      gl.drawArrays(gl.TRIANGLES, 0, ribbonTris.length / 7);
    }
    if (lines.length) {
      gl.disable(gl.DEPTH_TEST);
      gl.bindBuffer(gl.ARRAY_BUFFER, bufLine); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(lines), gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
      gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 28, 12);
      gl.drawArrays(gl.LINES, 0, lines.length / 7);
      if (jointPts.length) {
        gl.bindBuffer(gl.ARRAY_BUFFER, bufLine); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(jointPts), gl.DYNAMIC_DRAW);
        gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
        gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 28, 12);
        gl.drawArrays(gl.POINTS, 0, jointPts.length / 7);
      }
      gl.enable(gl.DEPTH_TEST);
    }
    gl.disable(gl.BLEND);
  }
  requestAnimationFrame(tick);
}

const initA = b64ToBuf(B64_A), initB = b64ToBuf(B64_B);
if (initB) sceneB = parseGLB(initB);
if (initA) loadPrimaryBuffer(initA);
requestAnimationFrame(tick);
</script>
</body>
</html>
"""
