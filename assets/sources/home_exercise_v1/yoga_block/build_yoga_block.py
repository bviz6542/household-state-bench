"""Self-made rounded yoga block, metres/Y-up. No website CAD code is used."""
from pathlib import Path
import hashlib
import json
import struct

import numpy as np


ROOT = Path(__file__).resolve().parent


def save_json(name, value):
    (ROOT/name).write_text(json.dumps(value, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    half = np.asarray([.115, .0375, .075])
    radius = .008
    inner = half-radius
    positions, normals = [], []
    for axis in range(3):
        other = [i for i in range(3) if i != axis]
        grids = [np.unique(np.r_[np.linspace(-half[i], half[i], 13), -inner[i], inner[i]])
                 for i in other]
        for sign in (-1, 1):
            points, ns = {}, {}
            for a, u in enumerate(grids[0]):
                for b, v in enumerate(grids[1]):
                    p = np.zeros(3)
                    p[axis] = sign*half[axis]
                    p[other] = [u, v]
                    core = np.clip(p, -inner, inner)
                    n = p-core
                    n /= np.linalg.norm(n)
                    q = core+radius*n
                    q[1] += half[1]  # bottom on local Y=0
                    points[a, b], ns[a, b] = q, n
            for a in range(len(grids[0])-1):
                for b in range(len(grids[1])-1):
                    for keys in (((a,b),(a+1,b),(a+1,b+1)),
                                 ((a,b),(a+1,b+1),(a,b+1))):
                        v = [points[k] for k in keys]
                        n = [ns[k] for k in keys]
                        if np.dot(np.cross(v[1]-v[0], v[2]-v[0]), np.mean(n,axis=0)) < 0:
                            v[1],v[2] = v[2],v[1]
                            n[1],n[2] = n[2],n[1]
                        positions.extend(v)
                        normals.extend(n)
    positions, normals = np.asarray(positions,dtype="<f4"),np.asarray(normals,dtype="<f4")
    binary = positions.tobytes()+normals.tobytes()
    gltf = {"asset":{"version":"2.0","generator":"HRI project self-made rounded yoga block"},
            "scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],
            "meshes":[{"name":"ProceduralYogaBlock","primitives":[{"attributes":{"POSITION":0,"NORMAL":1},"material":0}]}],
            "materials":[{"name":"LavenderEVAStyle","pbrMetallicRoughness":{"baseColorFactor":[.45,.34,.68,1],"metallicFactor":0,"roughnessFactor":.88}}],
            "buffers":[{"byteLength":len(binary)}],
            "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":positions.nbytes},
                           {"buffer":0,"byteOffset":positions.nbytes,"byteLength":normals.nbytes}],
            "accessors":[{"bufferView":0,"componentType":5126,"count":len(positions),"type":"VEC3","min":positions.min(0).tolist(),"max":positions.max(0).tolist()},
                         {"bufferView":1,"componentType":5126,"count":len(normals),"type":"VEC3"}]}
    text=json.dumps(gltf,separators=(",",":")).encode()
    text+=b" "*(-len(text)%4)
    binary+=b"\0"*(-len(binary)%4)
    mesh=ROOT/"yoga_block.glb"
    mesh.write_bytes(struct.pack("<III",0x46546c67,2,12+8+len(text)+8+len(binary))
                     +struct.pack("<II",len(text),0x4e4f534a)+text
                     +struct.pack("<II",len(binary),0x004e4942)+binary)
    save_json("yoga_block.object_config.json",{
        "render_asset":"yoga_block.glb","collision_asset":"yoga_block.glb",
        "up":[0,1,0],"front":[0,0,-1],"requires_lighting":True,
        "mass":.18,"margin":.001,"scale":[1,1,1]})
    (ROOT/"LICENSE.txt").write_text(
        "Self-made generic rounded yoga-block geometry for the HRI project.\n"
        "No third-party mesh, texture, CAD script, or branded product was copied.\n"
        "Generated geometry: CC0-1.0 dedication.\n"
        "https://creativecommons.org/publicdomain/zero/1.0/\n",encoding="utf-8")
    extents=(positions.max(0)-positions.min(0)).tolist()
    receipt={"source_type":"procedural_original","downloaded_original":False,
             "source_search":{"candidate_page":"https://kernelcad.com/catalog/sports/yoga-block/",
                              "advertised_model_url":"https://kernelcad.com/catalog/sports/yoga-block/yoga-block.glb",
                              "download_status":"HTTP 404; no model bytes acquired; bounded search ended",
                              "preserved_page":"source_page.html","preserved_page_sha256":sha(ROOT/"source_page.html")},
             "design":{"length_x_m":.23,"height_y_m":.075,"depth_z_m":.15,"rounded_edge_radius_m":radius,
                       "mass_kg":.18,"mass_basis":"Chosen foam-style simulation parameter, not a measurement"},
             "bounds":{"min_xyz_m":positions.min(0).tolist(),"max_xyz_m":positions.max(0).tolist(),"extents_xyz_m":extents},
             "units":"metres","up_axis":"Y","triangles":len(positions)//3,
             "external_dependencies":[],"mesh_sha256":sha(mesh),
             "config_sha256":sha(ROOT/"yoga_block.object_config.json"),"license":"CC0-1.0 (generated geometry)",
             "native_import_tested":False,"physical_foam_deformation_simulated":False,
             "builder":"build_yoga_block.py","builder_sha256":sha(Path(__file__))}
    save_json("receipt.json",receipt)
    save_json("summary.json",{"stage":"complete_cpu_preparation","assets":[{
        "key":"yoga_block","label_ko":"요가블록 (직접 제작)","mesh":"yoga_block.glb",
        "object_config":"yoga_block.object_config.json","preview":None,"extents_xyz_m":extents,
        "source_url":None,"source_type":"procedural_original","license":"CC0-1.0",
        "receipt":"receipt.json"}],"notes":["Self-made rounded 23 x 15 x 7.5 cm block, not a downloaded scan.",
        "The advertised CC0 model download returned HTTP404; source-page evidence is retained.",
        "CPU geometry preparation only; native import/grasp/foam-contact validation is separate."]})
    print(json.dumps({"stage":"complete_cpu_preparation","extents_xyz_m":extents,"triangles":len(positions)//3,"mesh_sha256":sha(mesh)}))


if __name__ == "__main__":
    main()
