#!/usr/bin/env python3
# AX-M1 arbiter: the AX-M1 is single-tenant, so PixArt (txt2img) and SD1.5
# (img2img/edit) cannot run at once. This tiny always-on service (NOT on the
# AX-M1) scales the k8s deployments to hand the card to whichever the user picks.
#   /acquire/pixart  -> scale sd-resident 0 (wait gone), scale pixart 1 (wait ready)
#   /acquire/sd      -> scale pixart 0 (wait gone), scale sd-resident 1 (wait ready)
#   /status          -> current ready/replicas of both
# down-FIRST-wait-then-up prevents double-occupancy of the device.
import time, json, threading, urllib.request, ssl
from flask import Flask, jsonify

API = "https://kubernetes.default.svc"
SA = "/var/run/secrets/kubernetes.io/serviceaccount"
TOK = open(SA + "/token").read().strip()
CTX = ssl.create_default_context(cafile=SA + "/ca.crt")
HDR = {"Authorization": "Bearer " + TOK}
TARGETS = {"pixart": ("pixart", "pixart"), "sd": ("stable-diffusion", "sd-resident")}
LOCK = threading.Lock()


def _api(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    h = dict(HDR)
    if method == "PATCH":
        h["Content-Type"] = "application/merge-patch+json"
    req = urllib.request.Request(API + path, data=data, headers=h, method=method)
    with urllib.request.urlopen(req, context=CTX, timeout=20) as r:
        return json.load(r)


def dep(ns, name):
    return _api("GET", "/apis/apps/v1/namespaces/%s/deployments/%s" % (ns, name))


def scale(ns, name, n):
    _api("PATCH", "/apis/apps/v1/namespaces/%s/deployments/%s/scale" % (ns, name),
         {"spec": {"replicas": n}})


def selector(ns, name):
    ml = dep(ns, name)["spec"]["selector"]["matchLabels"]
    return ",".join("%s=%s" % (k, v) for k, v in ml.items())


def pods_gone(ns, sel, timeout=150):
    t = time.time()
    while time.time() - t < timeout:
        p = _api("GET", "/api/v1/namespaces/%s/pods?labelSelector=%s" % (ns, sel))
        if len(p.get("items", [])) == 0:
            return True
        time.sleep(2)
    return False


def ready(ns, name, timeout=180):
    t = time.time()
    while time.time() - t < timeout:
        if dep(ns, name).get("status", {}).get("readyReplicas", 0) >= 1:
            return True
        time.sleep(2)
    return False


app = Flask(__name__)


@app.route("/status")
def status():
    out = {}
    for k, (ns, nm) in TARGETS.items():
        s = dep(ns, nm).get("status", {})
        out[k] = {"ready": s.get("readyReplicas", 0), "replicas": s.get("replicas", 0)}
    return jsonify(out)


@app.route("/acquire/<who>", methods=["GET", "POST"])
def acquire(who):
    if who not in TARGETS:
        return jsonify({"error": "unknown target"}), 400
    with LOCK:
        want_ns, want = TARGETS[who]
        other = "sd" if who == "pixart" else "pixart"
        oth_ns, oth = TARGETS[other]
        if dep(want_ns, want).get("status", {}).get("readyReplicas", 0) >= 1:
            return jsonify({"acquired": who, "swapped": False, "ready": True})
        sel = selector(oth_ns, oth)
        scale(oth_ns, oth, 0)
        gone = pods_gone(oth_ns, sel)
        scale(want_ns, want, 1)
        ok = ready(want_ns, want)
        return jsonify({"acquired": who, "swapped": True, "freed_other": gone, "ready": ok})


@app.route("/health")
def health():
    return jsonify({"ok": True})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8900, threaded=True)
