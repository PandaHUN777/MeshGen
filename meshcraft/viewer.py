"""Self-contained HTML viewer: a model embedded as base64 GLB, Three.js inlined (offline by default) or from a CDN."""
from __future__ import annotations

import base64
import json
from functools import lru_cache
from html import escape
from pathlib import Path

from .mesh import Mesh

_VENDOR = Path(__file__).parent / "web" / "vendor" / "three"

TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{title} · MeshCraft</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
html,body{{margin:0;height:100%;background:#24201c;color:#efe4c8;font:14px system-ui,sans-serif}}
#info{{position:fixed;left:14px;top:12px;pointer-events:none}}
#info b{{font-size:17px}} #info span{{opacity:.7}}
</style>
{importmap}
</head><body>
<div id="info"><b>{title}</b><br><span>{tris} triangles · drag to orbit · scroll to zoom</span></div>
<script type="module">
{imports}
const r=new THREE.WebGLRenderer({{antialias:true}});r.setPixelRatio(devicePixelRatio);
r.setSize(innerWidth,innerHeight);document.body.appendChild(r.domElement);
const s=new THREE.Scene();s.background=new THREE.Color(0x24201c);
const c=new THREE.PerspectiveCamera(35,innerWidth/innerHeight,0.01,100);
s.add(new THREE.HemisphereLight(0xfff4e0,0x403020,1.6));
const d=new THREE.DirectionalLight(0xffffff,2.2);d.position.set(-2,3,3);s.add(d);
const g=new THREE.GridHelper(4,40,0x6a5a48,0x3a3028);s.add(g);
const clock=new THREE.Clock();let mixer=null;
// minimal spherical orbit: pointer drag rotates, wheel zooms, no network or extra modules
let theta=0,phi=1.2,dist=3;const tgt=new THREE.Vector3(),sph=new THREE.Spherical();
function place(){{sph.set(dist,phi,theta);c.position.setFromSpherical(sph).add(tgt);c.lookAt(tgt);}}
let drag=null;
r.domElement.addEventListener('pointerdown',e=>{{drag={{x:e.clientX,y:e.clientY}};r.domElement.setPointerCapture(e.pointerId);}});
r.domElement.addEventListener('pointermove',e=>{{if(!drag)return;
  theta-=(e.clientX-drag.x)*0.005;
  phi=Math.max(0.05,Math.min(Math.PI-0.05,phi-(e.clientY-drag.y)*0.005));
  drag={{x:e.clientX,y:e.clientY}};place();}});
r.domElement.addEventListener('pointerup',()=>{{drag=null;}});
r.domElement.addEventListener('pointercancel',()=>{{drag=null;}});
r.domElement.addEventListener('wheel',e=>{{e.preventDefault();
  dist=Math.max(1e-3,Math.min(dist*Math.exp(e.deltaY*0.001),1e6));place();}},{{passive:false}});
const bin=Uint8Array.from(atob("{b64}"),ch=>ch.charCodeAt(0)).buffer;
new GLTFLoader().parse(bin,'',gl=>{{
  gl.scene.traverse(m=>{{if(m.isMesh){{m.material.vertexColors=true;}}}});
  s.add(gl.scene);
  if(gl.animations.length){{mixer=new THREE.AnimationMixer(gl.scene);mixer.clipAction(gl.animations[0]).play();}}
  const b=new THREE.Box3().setFromObject(gl.scene),z=b.getSize(new THREE.Vector3()),m=b.getCenter(new THREE.Vector3());
  tgt.copy(m);dist=Math.max(z.x,z.y,z.z,1e-3)*2.7;
  c.near=dist/100;c.far=dist*20;c.updateProjectionMatrix();place();
}});
addEventListener('resize',()=>{{c.aspect=innerWidth/innerHeight;c.updateProjectionMatrix();r.setSize(innerWidth,innerHeight);}});
(function f(){{requestAnimationFrame(f);if(mixer)mixer.update(clock.getDelta());r.render(s,c);}})();
</script></body></html>
"""

_CDN_IMPORTS = """import * as THREE from 'https://unpkg.com/three@0.170.0/build/three.module.js';
import {GLTFLoader} from 'https://unpkg.com/three@0.170.0/examples/jsm/loaders/GLTFLoader.js';"""

_OFFLINE_IMPORTS = """import * as THREE from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';"""

VENDOR_FILES = {
    "three": "three.module.js",
    "three/addons/loaders/GLTFLoader.js": "addons/loaders/GLTFLoader.js",
    "three/addons/utils/BufferGeometryUtils.js": "addons/utils/BufferGeometryUtils.js",
}


def _data_url(source: str) -> str:
    return "data:text/javascript;base64," + base64.b64encode(source.encode("utf-8")).decode("ascii")


@lru_cache(maxsize=1)
def _vendor_importmap() -> str:
    """Import map that points Three.js and its addons at the vendored files, inlined as data URLs.

    Modules loaded from data: URLs cannot resolve relative imports, so the loader's relative
    BufferGeometryUtils import is rewritten to a bare specifier that the import map resolves.
    """
    sources = {name: (_VENDOR / rel).read_text(encoding="utf-8") for name, rel in VENDOR_FILES.items()}
    loader = sources["three/addons/loaders/GLTFLoader.js"]
    sources["three/addons/loaders/GLTFLoader.js"] = loader.replace(
        "../utils/BufferGeometryUtils.js", "three/addons/utils/BufferGeometryUtils.js"
    )
    imports = {name: _data_url(src) for name, src in sources.items()}
    return json.dumps({"imports": imports})


def html(m: Mesh, path, title="model", *, glb=None, offline=True) -> Path:
    """Write a single-file HTML viewer for ``m`` and return its path.

    ``offline=True`` (the default) inlines the vendored Three.js r170 modules, so the page makes
    zero network requests. ``offline=False`` falls back to fetching Three.js from unpkg.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    b64 = base64.b64encode(m.to_glb() if glb is None else glb).decode()
    if offline:
        importmap = f'<script type="importmap">{_vendor_importmap()}</script>'
        imports = _OFFLINE_IMPORTS
    else:
        importmap = ""
        imports = _CDN_IMPORTS
    path.write_text(
        TEMPLATE.format(title=escape(str(title)), tris=f"{len(m.f):,}", b64=b64, importmap=importmap, imports=imports),
        encoding="utf-8",
    )
    return path
