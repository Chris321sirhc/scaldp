"""CPU/software-GL title illustration, restyled from the 2026-10-13 report."""
import argparse
from pathlib import Path
import numpy as np
import mujoco
from PIL import Image
from scaldp.reporting.thesis import style
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--native", type=Path, required=True, help="unitree_rl_mjlab checkout")
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
XML_DIR = str(args.native.resolve() / "src/assets/robots/unitree_go2/xmls")
args.out.mkdir(parents=True, exist_ok=True)
OUT = str(args.out)
src = open(f"{XML_DIR}/scene_go2.xml").read()
src = src.replace('meshdir="assets"', f'meshdir="{XML_DIR}/assets"')
# viser-like look: light background, light grid floor
src = src.replace('rgb1="0 0 0" rgb2="0 0 0"', f'rgb1="{style.xml_colour(style.SURFACE)}" rgb2="{style.xml_colour(style.SURFACE)}"')
src = src.replace('rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3" markrgb="0.8 0.8 0.8"', f'rgb1="{style.xml_colour(style.SURFACE)}" rgb2="{style.xml_colour(style.SURFACE)}" markrgb="{style.xml_colour(style.GRID)}"')
src = src.replace('reflectance="0.2"', 'reflectance="0"')
src = src.replace('<light pos="1 0 3.5" dir="0 0 -1" directional="true"/>', f'<light pos="-1 2 4" dir="0.3 -0.4 -1" directional="true" diffuse="{" ".join(map(str, style.SCENE_LIGHT))}" castshadow="false"/>')
src = src.replace('<global azimuth="-140" elevation="-20"/>', '<global azimuth="-140" elevation="-20" offwidth="1600" offheight="1000"/>')
src = src.replace('<rgba haze="0.15 0.25 0.35 1"/>', f'<rgba haze="{style.xml_colour(style.SURFACE, alpha=True)}"/><quality shadowsize="4096"/>')
src = src.replace('<headlight diffuse="0.6 0.6 0.6" ambient="0.1 0.1 0.1"', f'<headlight diffuse="{" ".join(map(str, style.SCENE_HEADLIGHT))}" ambient="{" ".join(map(str, style.SCENE_AMBIENT))}"')
# depth camera from scaldp depth_env_cfg (policy-architectures D-3): base_link pos (0.35,0,0.1), quat (0.6472,0.2848,-0.2848,-0.6472), fovy 58
src = src.replace('<site name="imu"', '<camera name="front_depth" pos="0.35 0 0.1" quat="0.6472 0.2848 -0.2848 -0.6472" fovy="58" resolution="87 58"/>\n      <site name="imu"', 1)
# schematic stairs ahead of the robot (illustrative geometry)
steps = []
# pyramid stairs: step width 0.3 m, height 0.05-0.23 m by difficulty (terrain_cfgs.py:22-23); 0.12 m shown
for i in range(6):
    h = 0.12 * (i + 1)
    x = 0.9 + 0.3 * i
    steps.append(f'<geom type="box" pos="{x+0.15} 0 {h/2}" size="0.15 1.7 {h/2}" rgba="{style.xml_colour(style.SCENE_STAIRS, alpha=True)}" contype="0" conaffinity="0"/>')
src = src.replace('<geom name="floor"', "\n".join(steps) + '\n    <geom name="floor"')
m = mujoco.MjModel.from_xml_string(src)
d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, 0)
d.qpos[2] = 0.32  # nominal base height (D-3)
mujoco.mj_forward(m, d)

base = m.body("base_link").id
bpos = d.xpos[base].copy(); bmat = d.xmat[base].reshape(3,3).copy()
cam = m.camera("front_depth").id
cpos = d.cam_xpos[cam].copy(); cmat = d.cam_xmat[cam].reshape(3,3).copy()

def ray(p, v):
    v = v/np.linalg.norm(v); gid = np.zeros(1, np.int32)
    dist = mujoco.mj_ray(m, d, p, v, None, 1, base, gid)
    return dist, v

R = mujoco.Renderer(m, 1000, 1600)
from OpenGL import GL
renderer = GL.glGetString(GL.GL_RENDERER).decode()
print("GL_RENDERER:", renderer)
if not any(name in renderer.lower() for name in ("llvmpipe", "softpipe", "swrast", "software")):
    raise RuntimeError("This illustration requires CPU/software OpenGL")
opt = mujoco.MjvOption()
opt.geomgroup[:] = 0; opt.geomgroup[0] = 1; opt.geomgroup[2] = 1
vcam = mujoco.MjvCamera()
vcam.lookat[:] = [0.9, 0.0, 0.25]; vcam.distance = 3.4; vcam.azimuth = 32; vcam.elevation = -20
R.update_scene(d, vcam, opt)
scn = R.scene

def add_line(a, b, rgba, w=2.0):
    if scn.ngeom >= scn.maxgeom: return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3), np.zeros(9), np.array(rgba, np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, w, a, b)
    scn.ngeom += 1

def add_dot(p, rgba, r=0.012):
    if scn.ngeom >= scn.maxgeom: return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([r,0,0]), p, np.eye(3).ravel(), np.array(rgba, np.float32))
    scn.ngeom += 1

# camera frustum: mujoco camera looks along -z of cam frame, x right, y up
hv = np.tan(np.deg2rad(58/2)); hh = hv * 87/58
ORANGE = style.rgba(style.SCENE_FRUSTUM)
hits = []
for sx, sy in [(-1,-1),(1,-1),(1,1),(-1,1)]:
    v = cmat @ np.array([sx*hh, sy*hv, -1.0])
    dist, vn = ray(cpos, v)
    L = min(dist if dist > 0 else 3.0, 3.0)
    e = cpos + vn*L; hits.append(e)
    add_line(cpos, e, ORANGE, 3)
for i in range(4):
    add_line(hits[i], hits[(i+1)%4], ORANGE, 3)

# forward scan: 31x31 grid, 0.1 m, x -0.8..2.2 m, y +-1.5 m, yaw-aligned, rays straight down (D-4)
BLUE = style.rgba(style.SCENE_SCAN)
for ix in range(31):
    for iy in range(31):
        x = -0.8 + 0.1*ix; y = -1.5 + 0.1*iy
        p = bpos + np.array([x, y, 0]) + np.array([0,0,1.0])
        dist, vn = ray(p, np.array([0,0,-1.0]))
        if dist > 0:
            add_dot(p + vn*dist + np.array([0,0,0.006]), BLUE, 0.009)

R.render()
img = R.render()
Image.fromarray(img).save(OUT + "/go2-scene.png")

# what the student's camera sees: depth, clamp 0.3-3.0 m, (d-0.3)/2.7-0.5 (D-3), noise-free
Rd = mujoco.Renderer(m, 58, 87)
Rd.enable_depth_rendering()
Rd.update_scene(d, camera="front_depth")
dep = Rd.render()
n = (np.clip(dep, 0.3, 3.0) - 0.3)/2.7  # 0..1
np.save(OUT + "/go2-depth.npy", dep)
lo, hi = n.min(), n.max(); st = (n - lo)/(hi - lo + 1e-9)  # display stretch only
g = (40 + 215*(1-st)).astype(np.uint8)  # near = light
Image.fromarray(g).resize((87*6, 58*6), Image.NEAREST).save(OUT + "/go2-depth.png")
print("depth range m", dep.min(), dep.max()); print("camera pos", cpos, "frustum ground hits", [np.round(h,2) for h in hits])
