#!/usr/bin/env python3
"""End-to-end integration test against a RUNNING ComfyUI server.

  1. Validates examples/ben3_image_workflow.json against /object_info
     (node classes exist, widget counts/order, link types).
  2. Converts that UI workflow to an API prompt and queues it via /prompt.
  3. Waits for completion, downloads the produced images and sanity-checks them.

Usage:
    python tests/integration_test.py --base-url http://127.0.0.1:8188

The ComfyUI server must have ComfyUI-BEN3 installed (custom_nodes/) and its
input/ directory must contain the image referenced by the workflow
(default: example.png, which ships with ComfyUI).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WORKFLOW = os.path.join(ROOT, "examples", "ben3_image_workflow.json")
WIDGET_TYPES = {"INT", "FLOAT", "STRING", "BOOLEAN"}


def log(msg):
    print(f"[integration] {msg}", flush=True)


def http_json(url, payload=None):
    if payload is None:
        with urllib.request.urlopen(url, timeout=120) as r:
            return json.loads(r.read().decode())
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode())


def is_widget(spec):
    t = spec[0]
    return isinstance(t, list) or t in WIDGET_TYPES


def has_upload_widget(spec):
    return (
        isinstance(spec[0], list)
        and len(spec) > 1
        and isinstance(spec[1], dict)
        and bool(spec[1].get("image_upload"))
    )


def ordered_inputs(info):
    req = info.get("input", {}).get("required", {}) or {}
    opt = info.get("input", {}).get("optional", {}) or {}
    return list(req.items()) + list(opt.items())


def validate_workflow(wf, object_info):
    """Check the UI workflow graph against the server's node specs."""
    errors = []
    nodes = {n["id"]: n for n in wf["nodes"]}
    links = {l[0]: l for l in wf["links"]}

    for node in wf["nodes"]:
        ntype = node["type"]
        if ntype not in object_info:
            errors.append(f"node {node['id']}: unknown class {ntype}")
            continue
        info = object_info[ntype]
        specs = ordered_inputs(info)
        widget_specs = [(k, v) for k, v in specs if is_widget(v)]
        expected_widgets = len(widget_specs) + sum(has_upload_widget(v) for _, v in widget_specs)
        values = node.get("widgets_values") or []
        if len(values) != expected_widgets:
            errors.append(
                f"node {node['id']} ({ntype}): {len(values)} widgets_values, expected {expected_widgets}"
            )
        # link inputs, in slot order (non-widget inputs only)
        link_specs = [(k, v) for k, v in specs if not is_widget(v)]
        declared_inputs = node.get("inputs", []) or []
        if len(declared_inputs) != len(link_specs):
            errors.append(
                f"node {node['id']} ({ntype}): {len(declared_inputs)} input slots, expected {len(link_specs)}"
            )
        for slot, (iname, ispec) in enumerate(link_specs):
            if slot >= len(declared_inputs):
                break
            decl = declared_inputs[slot]
            if decl["name"] != iname:
                errors.append(f"node {node['id']} slot {slot}: named {decl['name']}, expected {iname}")
            link_id = decl.get("link")
            if link_id is None:
                if iname in (info.get("input", {}).get("required", {}) or {}):
                    errors.append(f"node {node['id']}: required input {iname} not linked")
                continue
            if link_id not in links:
                errors.append(f"node {node['id']}: dangling link {link_id}")
                continue
            _, src, src_slot, dst, dst_slot, ltype = links[link_id]
            if dst != node["id"] or dst_slot != slot:
                errors.append(f"link {link_id}: target mismatch for node {node['id']} slot {slot}")
            src_type = nodes[src]["type"]
            outs = object_info[src_type]["output"]
            if src_slot >= len(outs) or outs[src_slot] != ltype:
                errors.append(f"link {link_id}: source type {outs[src_slot:src_slot+1]} != {ltype}")
            if ispec[0] != ltype:
                errors.append(f"link {link_id}: type {ltype} into {ntype}.{iname} expects {ispec[0]}")
    return errors


def workflow_to_prompt(wf, object_info):
    """Convert the UI workflow to an API-format prompt (widget order per object_info)."""
    nodes = {n["id"]: n for n in wf["nodes"]}
    links = {l[0]: l for l in wf["links"]}
    prompt = {}
    for node in wf["nodes"]:
        info = object_info[node["type"]]
        values = list(node.get("widgets_values") or [])
        inputs = {}
        wi = 0
        declared = {d["name"]: d for d in node.get("inputs", []) or []}
        for iname, ispec in ordered_inputs(info):
            if is_widget(ispec):
                if wi >= len(values):
                    raise ValueError(f"node {node['id']}: ran out of widgets_values at {iname}")
                inputs[iname] = values[wi]
                wi += 1
                if has_upload_widget(ispec):
                    wi += 1  # skip the UI-only upload button value
            else:
                link_id = declared.get(iname, {}).get("link")
                if link_id is not None:
                    _, src, src_slot, _, _, _ = links[link_id]
                    inputs[iname] = [str(src), src_slot]
        prompt[str(node["id"])] = {"class_type": node["type"], "inputs": inputs}
    return prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8188")
    ap.add_argument("--out", default=os.path.join(HERE, "output"))
    ap.add_argument("--timeout", type=int, default=900)
    args = ap.parse_args()
    base = args.base_url.rstrip("/")
    os.makedirs(args.out, exist_ok=True)

    object_info = http_json(f"{base}/object_info")
    for cls in ("BEN3ModelLoader", "BEN3RemoveBackground"):
        if cls not in object_info:
            log(f"FAIL: {cls} not registered on server — is ComfyUI-BEN3 installed?")
            return 1
    log("BEN3 nodes registered on server")

    with open(WORKFLOW, encoding="utf-8") as f:
        wf = json.load(f)
    errors = validate_workflow(wf, object_info)
    if errors:
        for e in errors:
            log(f"WORKFLOW ERROR: {e}")
        return 1
    log(f"example workflow validates against /object_info ({len(wf['nodes'])} nodes)")

    prompt = workflow_to_prompt(wf, object_info)
    resp = http_json(f"{base}/prompt", {"prompt": prompt})
    if "error" in resp:
        log(f"FAIL: server rejected prompt: {resp}")
        return 1
    pid = resp["prompt_id"]
    log(f"queued prompt {pid}")

    t0 = time.time()
    hist = None
    while time.time() - t0 < args.timeout:
        h = http_json(f"{base}/history/{pid}")
        if pid in h:
            hist = h[pid]
            break
        time.sleep(2)
    if hist is None:
        log("FAIL: timed out waiting for prompt")
        return 1
    status = hist.get("status", {})
    if not status.get("completed", False):
        log(f"FAIL: prompt did not complete: {json.dumps(status)[:2000]}")
        for nid, out in (hist.get("outputs") or {}).items():
            log(f"  node {nid} outputs: {json.dumps(out)[:500]}")
        return 1
    log(f"prompt completed in {time.time() - t0:.1f}s")

    executed = {nid for nid in (hist.get("outputs") or {})}
    saved = []
    for nid, out in (hist.get("outputs") or {}).items():
        for img in out.get("images", []):
            q = urllib.parse.urlencode(
                {"filename": img["filename"], "subfolder": img.get("subfolder", ""), "type": img["type"]}
            )
            with urllib.request.urlopen(f"{base}/view?{q}", timeout=60) as r:
                data = r.read()
            dest = os.path.join(args.out, f"integration_{nid}_{img['filename']}")
            with open(dest, "wb") as f:
                f.write(data)
            saved.append(dest)
            log(f"saved {dest} ({len(data)} bytes)")
    if not saved:
        log("FAIL: no images produced")
        return 1

    from PIL import Image
    for path in saved:
        with Image.open(path) as im:
            im.load()
            if im.width < 8 or im.height < 8:
                log(f"FAIL: suspicious image size {im.size} for {path}")
                return 1
    log(f"INTEGRATION TEST PASSED ({len(saved)} images, nodes executed: {sorted(executed)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
