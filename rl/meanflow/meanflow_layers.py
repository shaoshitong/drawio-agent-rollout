"""Native cell paints in SVG order. Gold and answer get separate front-to-back alpha maps."""

import io, os, re, json, base64
from pathlib import Path
from urllib.parse import unquote
from xml.etree import ElementTree as ET
import numpy as np
from PIL import Image
import sys
from meanflow_io import CPU_PYTHON, CACHE, SETTINGS, write, sha, dump
from meanflow_score_config import path_of, verify_assets
import meanflow_pdd_input as guard
from drawio.runtime import editor, official

assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Use an isolated CPU renderer"
assert os.path.samefile(sys.executable, CPU_PYTHON)
if (CPU_PYTHON.parent.parent / "pyvenv.cfg").is_file():
    assert Path(sys.prefix).resolve() == CPU_PYTHON.parent.parent.resolve()
assert Path(editor.__file__).resolve().parent == Path(official.__file__).resolve().parent
assert sha(editor.NATIVE.encode()) == "649f4995daf80e3a633af7fe7b2a95303ee4ba0dc4a3deec67805bf5adb40d1a"
editor.WAR = official.WAR = path_of(SETTINGS["war"])
editor.CHROME = official.CHROME = str(path_of(SETTINGS["chrome"]))
verify_assets()


def validate(text):
    def image(m):
        if m[1].startswith("png"):
            with Image.open(io.BytesIO(base64.b64decode(m[2], validate=True))) as im:
                assert im.format == "PNG" and im.width * im.height < 32000000
                im.verify()
        else:
            svg = unquote(m[2])
            assert "<!" not in svg and "<?" not in svg
            for x in ET.fromstring(svg).iter():
                assert x.tag.rsplit("}", 1)[-1] in ("svg", "g", "path", "polygon", "rect", "line")
                assert set(x.attrib) <= set(
                    (
                        "width",
                        "height",
                        "viewBox",
                        "d",
                        "stroke",
                        "fill",
                        "stroke-width",
                        "points",
                        "x",
                        "y",
                        "x1",
                        "y1",
                        "x2",
                        "y2",
                    )
                )
                assert all(
                    "url" not in v.lower() and ":" not in v and "(" not in v for v in x.attrib.values()
                )
        return ""

    guard.native_only(re.sub(r"image=data:image/(png(?:%3Bbase64)?|svg\+xml),([^;]+);?", image, text))


# Keep nested cells separate. Only the cell's own paint is shown. No reflow or change of camera.
PREPARE = r"""() => {
const root=document.querySelector('body > svg');
document.body.style.background='transparent';
root.style.background='transparent';
// Remove only the editor-created page backdrop, never an authored cell.
for(const bg of root.querySelectorAll(':scope > rect[width="100%"][height="100%"]')){
 if(bg.hasAttribute('data-cell-id')||bg.getAttribute('fill').toLowerCase()!=='#ffffff')throw Error('unverified backdrop');
 bg.style.display='none';
}
const cells=[...root.querySelectorAll('g[data-cell-id]')];
const parts=[];
for (const cell of cells){
  const children=[...cell.children].filter(n=>!n.hasAttribute('data-cell-id'));
  let last=null;
  for(const n of children){
    const text=n.matches('text,foreignObject')||!!n.querySelector('text,foreignObject');
    if(!last||last.text!==text){
      last={id:cell.dataset.cellId,text,nodes:[]};parts.push(last);
    }
    last.nodes.push(n);
  }
}
const paints=parts.map(p=>p.nodes);
if(paints.flat().some(n=>n.querySelector('g[data-cell-id]')))throw Error('nested paint wrapper');
// A native solid fill and border are independent of pixel alignment.
// Read the resolved SVG paint, never infer colour from user XML.
const paintBasis=(nodes,part)=>{
  if(part.text)return null;
  const tree=nodes.flatMap(n=>[n,...n.querySelectorAll('*')]);
  const paths=tree.filter(n=>n.localName!=='g');
  if(paths.length!==1||!['rect','ellipse','circle','path','polygon'].includes(paths[0].localName))return null;
  const node=paths[0];
  for(let p=node;p&&p!==root;p=p.parentElement){
    const a=getComputedStyle(p);
    if(a.filter!=='none'||a.maskImage!=='none'||Number(a.opacity)!==1||a.mixBlendMode!=='normal')return null;
  }
  const a=getComputedStyle(node),out=[];
  for(const key of ['fill','stroke']){
    const opacity=Number(a[key+'Opacity']);
    const raw=a[key];
    if(raw==='none'||opacity===0||key==='stroke'&&parseFloat(a.strokeWidth)===0)continue;
    const match=/^rgb\((\d+),\s*(\d+),\s*(\d+)\)$/.exec(raw);
    if(!match||!(opacity>0&&opacity<=1))return null;
    const rgb=match.slice(1).map(Number);
    if(out.length&&out[0][0].every((c,i)=>c===rgb[i])){
      if(opacity!==out[0][1])return null;
    }else out.push([rgb,opacity]);
  }
  return out;
};
// Geometric values from the resolved SVG. The raw XML flags need not
// describe the shape the browser draws. Only inspect a cell's own paint.
const outline=(nodes,part)=>{
  if(part.text)return [0,0];
  const shapes=nodes.flatMap(n=>[n,...n.querySelectorAll('rect,path,line,polyline,polygon,ellipse,circle')]);
  let rx=0, gap=0, biggest=0;
  for(const n of shapes){
    if(!['rect','path','line','polyline','polygon','ellipse','circle'].includes(n.localName))continue;
    const a=getComputedStyle(n);
    const stroked=a.stroke!=='none'&&parseFloat(a.strokeWidth)>0&&Number(a.strokeOpacity)>0;
    if((a.fill==='none'||Number(a.fillOpacity)===0)&&!stroked)continue;
    if(n.localName==='rect'){
      const w=n.width.baseVal.value,h=n.height.baseVal.value;
      let x=n.rx.baseVal.value,y=n.ry.baseVal.value;
      if(!n.hasAttribute('rx'))x=y;
      if(!n.hasAttribute('ry'))y=x;
      if(w>0&&h>0&&w*h>biggest){
        biggest=w*h;
        // Invariant to scale and quarter turns. The square is the
        // fraction occupied by the four radius boxes of the corners.
        rx=x>0&&y>0?Math.sqrt(Math.min(1,2*x/w)*Math.min(1,2*y/h)):0;
      }
    }
    if(!stroked||a.strokeDasharray==='none')continue;
    const seq=a.strokeDasharray.trim().split(/[\s,]+/).map(v=>parseFloat(v));
    if(!seq.length||seq.some(v=>!Number.isFinite(v)||v<0))continue;
    const period=seq.reduce((x,y)=>x+y,0);
    if(!period)continue;
    // An odd-length SVG dash list repeats itself with inverted parity.
    const fraction=seq.length%2?0.5:seq.reduce((t,v,i)=>t+(i%2?v:0),0)/period;
    gap=Math.max(gap,Math.min(1,fraction));
  }
  return [rx,gap];
};
const bounds=paints.map((nodes,i)=>{
  const rects=nodes.flatMap(n=>[n,...n.querySelectorAll('foreignObject *')]).map(n=>n.getBoundingClientRect());
  if(!rects.length)return null;
  // Layout bounds omit SVG stroke ink. A detached outer ring may never hit
  // a tight crop's border. Use the actual projected CSS stroke before hiding cells.
  const wideStroke = el => {
    if (!(el instanceof SVGGraphicsElement)) return false;
    const cs=getComputedStyle(el);
    if (cs.stroke==='none' || cs.visibility==='hidden' || cs.display==='none') return false;
    const a=parseFloat(cs.strokeWidth);
    const m=el.getScreenCTM();
    if (!Number.isFinite(a) || !m) return true;
    const scale=cs.vectorEffect==='non-scaling-stroke' ? 1 :
      Math.max(Math.hypot(m.a,m.c),Math.hypot(m.b,m.d));
    return a*scale/2 >= 13;
  };
  const full=nodes.some(n=>wideStroke(n) || Array.from(n.querySelectorAll('path,rect,circle,ellipse,line,polyline,polygon,text,use')).some(wideStroke));
  if (full) return {id:parts[i].id,text:parts[i].text,basis:paintBasis(nodes,parts[i]),outline:outline(nodes,parts[i]),x:0,y:0,width:root.clientWidth,height:root.clientHeight};
  const l=Math.max(0,Math.floor(Math.min(...rects.map(r=>r.left)))-14);
  const t=Math.max(0,Math.floor(Math.min(...rects.map(r=>r.top)))-14);
  const r=Math.min(root.clientWidth,Math.ceil(Math.max(...rects.map(r=>r.right)))+14);
  const b=Math.min(root.clientHeight,Math.ceil(Math.max(...rects.map(r=>r.bottom)))+14);
  return {id:parts[i].id,text:parts[i].text,basis:paintBasis(nodes,parts[i]),outline:outline(nodes,parts[i]),x:l,y:t,width:r-l,height:b-t};
});
for(const node of paints.flat())node.style.display='none';
let last=[];
window.showPaint=i=>{
  for(const n of last)n.style.display='none';
  last=paints[i];for(const n of last)n.style.removeProperty('display');
};
return bounds;
}"""


def rgba(b):
    with Image.open(io.BytesIO(b)) as im:
        return np.array(im.convert("RGBA"))


def _chromium_mae(paints, pixels, rgb):
    # The pinned editor uses an opaque white page with premultiplied 8-bit source-over.
    # PNG exposes straight RGBA. Recover each premultiplied channel before compositing.
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("unexpected native RGB")
    h, w = rgb.shape[:2]
    out = np.full(rgb.shape, 255, np.uint8)
    for (_, x, y), rgba8 in zip(paints, pixels, strict=True):
        if rgba8.ndim != 3 or rgba8.dtype != np.uint8 or rgba8.shape[2] != 4:
            raise ValueError("unexpected paint channel")
        ph, pw = rgba8.shape[:2]
        if not (0 <= x < x + pw <= w and 0 <= y < y + ph <= h):
            raise ValueError("paint extends beyond the page")
        for off in range(0, ph, 128):
            part = rgba8[off : off + 128].astype(np.int32)
            view = out[y + off : y + off + len(part), x : x + pw]
            alpha = part[:, :, 3:4]
            pm = (part[:, :, :3] * alpha + 127) // 255
            composed = pm + ((view.astype(np.int32) * (256 - alpha)) >> 8)
            if composed.max() > 255 or composed.min() < 0:
                raise ValueError("invalid premultiplied colour")
            view[:] = composed
    return float(np.abs(out.astype(np.int16) - rgb.astype(np.int16)).mean(dtype=np.float64))


def layer_pack(runtime, xml, frame, *, _full_viewport=False):
    if frame.get("target"):
        from meanflow_d5_gold import validate_gold

        validate_gold(xml)
    else:
        validate(xml)
    r = runtime.renderer
    cfg = {
        "xml": sha(xml.encode()),
        "frame": frame,
        "chrome": runtime.metadata["chromium"],
        "war": editor.WAR_SHA,
        "aa": "disable-lcd-text",
        "native": sha(editor.NATIVE.encode()),
        "assets": SETTINGS["browser_sha256"],
        "engine": sha(Path(__file__).read_bytes()),
    }
    dest = CACHE / ("meanflow_" + sha(dump(cfg).encode()) + ".npz")
    if frame.get("target") and dest.exists():
        with np.load(dest, allow_pickle=False) as z:
            meta = json.loads(z["meta"].item())
            assert meta["cfg"] == cfg
            return meta, [z[f"p{i}"] for i in range(len(meta["paints"]))], z["rgb"]
    from meanflow_paper import validate_snapshot

    snap = runtime.call("snapshot", xml)
    validate_snapshot(snap)
    out = runtime.render(xml, frame)
    assert not out.unresolved and not r.blocked and out.transform["view_translate"] == [0, 0], (
        "native dependencies",
        len(out.unresolved),
        len(r.blocked),
        [i[:55] for i in out.unresolved[:3]],
    )
    rgb = np.array(out.image)
    page = r.render_page
    bounds = page.evaluate(PREPARE)
    if _full_viewport:
        width, height = frame["dimensions"]
        for b in bounds:
            if b:
                b.update(x=0, y=0, width=width, height=height)
    cdp = page.context.new_cdp_session(page)
    cdp.send("Emulation.setDefaultBackgroundColorOverride", {"color": {"r": 0, "g": 0, "b": 0, "a": 0}})
    paints = []
    bases = []
    outlines = []
    pixels = []
    w, h = frame["dimensions"]
    try:
        for i, b in enumerate(bounds):
            if not b or b["width"] <= 0 or b["height"] <= 0:
                continue
            page.evaluate("i=>window.showPaint(i)", i)
            x, y = b["x"], b["y"]

            def capture(x, y, W, H):
                reply = cdp.send(
                    "Page.captureScreenshot",
                    dict(
                        format="png",
                        clip=dict(x=x, y=y, width=W, height=H, scale=1),
                        captureBeyondViewport=True,
                        optimizeForSpeed=True,
                    ),
                )
                return rgba(base64.b64decode(reply["data"]))

            arr = capture(x, y, b["width"], b["height"])
            m = arr[:, :, 3]
            if (
                (x and m[:, 0].any())
                or (y and m[0].any())
                or (x + b["width"] < w and m[:, -1].any())
                or (y + b["height"] < h and m[-1].any())
            ):
                x = y = 0
                arr = capture(0, 0, w, h)
            yy, xx = np.nonzero(arr[:, :, 3])
            if not len(yy):
                continue
            l, t = int(xx.min()), int(yy.min())
            bases.append(b["basis"])
            outlines.append(b["outline"])
            paints.append([[b["id"], b["text"]], x + l, y + t])
            pixels.append(arr[t : yy.max() + 1, l : xx.max() + 1].copy())
    finally:
        cdp.send("Emulation.setDefaultBackgroundColorOverride", {})
        cdp.detach()
    for cell in snap["cells"]:
        cell.pop("raw_style", None)
    meta = {
        "cfg": cfg,
        "bases": bases,
        "outlines": outlines,
        "paints": paints,
        "cells": snap["cells"],
        "transform": out.transform,
    }
    # Pixel-level compositing check. Detect omitted nested paints, clipping or an opaque backdrop.
    composite = np.full(rgb.shape, 255, np.float32)
    for (_, x, y), p in zip(paints, pixels, strict=True):
        view = composite[y : y + len(p), x : x + p.shape[1]]
        view += (p[:, :, :3] - view) * (p[:, :, 3:4].astype(np.float32) / 255)
    mae = float(np.abs(composite - rgb).mean())
    meta["mae"] = mae
    print("LAYERS", len(paints), len(snap["cells"]), round(mae, 5), flush=True)
    if not np.isfinite(mae):
        raise ValueError(("non-finite layer reconstruction", mae))
    if mae > 0.65:
        if not _full_viewport:
            print("LAYER_FULL_VIEWPORT_RETRY", cfg["xml"], mae, flush=True)
            return layer_pack(runtime, xml, frame, _full_viewport=True)
        # Validate the same full images under the browser's fixed rounding rule.
        # Only diagnostics change. The original RGBA arrays and native RGB feed the scorer.
        mae8 = _chromium_mae(paints, pixels, rgb)
        print("LAYER_PM8_CHECK", cfg["xml"], mae, mae8, flush=True)
        if not np.isfinite(mae8) or mae8 > 0.65:
            raise ValueError(("layer reconstruction", mae, mae8))
        meta.update(mae_float=mae, mae=mae8, compositing="chromium-pm8")
    if not frame.get("target"):
        return meta, pixels, rgb
    buf = io.BytesIO()
    np.savez_compressed(buf, meta=dump(meta), rgb=rgb, **{f"p{i}": v for i, v in enumerate(pixels)})
    write(dest, buf.getvalue())
    return meta, pixels, rgb


def frame(w, h, s=1, x=0, y=0):
    return dict(bounds=[x, y, w, h], scale=float(s), dimensions=[int(round(w * s)), int(round(h * s))])
