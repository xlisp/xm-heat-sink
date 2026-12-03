#!/usr/bin/env python3
"""
Parametric 3D Model Generator: Xiaomi 12S Ultra Inverted (Head-Down)
6cm Round Cooler Stand ("倒立散热支架").

Design Philosophy:
  - The Xiaomi 12S Ultra's Snapdragon 8+ Gen 1 SoC is located in the upper
    (head) section of the phone. Standing the phone upside-down (head-down)
    so its top aluminum frame rests directly on the cold plate of a 60 mm
    round Peltier cooler maximizes heat extraction while keeping the setup
    minimal and lightweight.
  - Zero plastic between the phone's top frame and the cooler's cold plate:
    gravity holds the phone flush against the cooler regardless of exact
    cooler height (22 mm ~ 32 mm+).
  - Elevated 10 mm skeletal X-base with Ø55 mm open bottom intake and >70%
    open side perimeter so bottom fan intake, 360° side exhaust vents, and
    the cooler's USB-C power cable are completely unobstructed.
  - Dual side U-channel arms hold the outer left/right edges of the phone
    (leaving the Ø53.8 mm circular camera bump completely untouched and
    including vertical relief slots so power/volume buttons are never pressed).
  - 100% support-free FDM 3D printing (prints flat on Z=0).
"""

import math
import struct
import numpy as np
import manifold3d as m3d
from PIL import Image, ImageDraw, ImageFont

# ==============================================================================
# PARAMETRIC CONFIGURATION (all units in mm)
# ==============================================================================

# 1. Round Cooler Bay (nominal Ø60 mm x 26 mm, with generous clearance)
COOLER_INNER_DIA = 62.0     # Inner sleeve diameter (+2.0 mm over 60 mm)
COOLER_WALL = 3.2           # Radial wall thickness of collar & ribs
COOLER_OUTER_DIA = COOLER_INNER_DIA + 2 * COOLER_WALL  # 68.4 mm
COOLER_NOMINAL_H = 26.0     # Nominal cooler height (for preview & arm positioning)
COOLER_RIB_H = 28.0         # Retaining rib height above shelf (fits 26~28+ mm coolers)

# 2. Elevated Airflow Base (keeps bottom fan intake breathing freely)
BASE_ELEVATION = 10.0       # Bottom of cooler sits 10 mm above desk
LEDGE_WIDTH = 3.5           # Inner retaining shelf width -> Ø55.0 mm open bottom hole
COLLAR_HEIGHT = 8.0         # Solid lower collar band height (Z = BASE_ELEVATION .. +8)
FOOT_RADIUS = 54.0          # Splayed X-foot outer reach from center (~±42 mm in X & Y for anti-tipping)
FOOT_WIDTH = 13.0           # Width of each splayed foot
FOOT_THICK = 4.5            # Vertical thickness at foot tips

# 3. Xiaomi 12S Ultra Phone Cradle (upside-down / head-down)
#    Phone body: 74.97 mm wide x 9.06 mm thick (~10.1 mm at camera deco edges)
#    Camera circular island: Ø53.8 mm (radius 26.9 mm from center)
PHONE_SLOT_WIDTH = 76.4     # Inner X width between left & right arms (+1.4 mm clearance)
PHONE_SLOT_THICK = 11.2     # Inner Y slot gap (+2.1 mm over body, +1.1 mm over deco edge)
ARM_WALL_X = 3.2            # Outer side wall thickness of U-channel
ARM_WALL_Y = 3.2            # Front & back lip wall thickness of U-channel (rigid open prongs)
ARM_LIP_DEPTH = 6.0         # Inward lip overlap on phone edges (clears Ø53.8 mm cam by 5.3 mm!)
ARM_Z_START = BASE_ELEVATION + 18.0   # U-channel starts at Z=28 mm (below 26 mm cooler top)
ARM_Z_TOP = BASE_ELEVATION + COOLER_NOMINAL_H + 62.0   # Z=98 mm (62 mm support above cooler)
LEAD_IN_H = 6.0             # Top flared funnel height for easy one-handed insertion
LEAD_IN_FLARE = 1.6         # Extra flare on each side at the top rim

# Button relief slot on both side walls (Xiaomi 12S Ultra buttons: 42.7..81.4 mm from top edge)
BTN_RELIEF_Z_START = BASE_ELEVATION + COOLER_NOMINAL_H + 36.0  # Z = 72 mm
BTN_RELIEF_Y_WIDTH = 6.0    # Centered on phone midplane

# Mesh resolution
CIRC_SEGS = 96


# ==============================================================================
# GEOMETRY HELPERS (manifold3d)
# ==============================================================================
def ensure_ccw(poly):
    area2 = 0.0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        area2 += x1 * y2 - x2 * y1
    return list(reversed(poly)) if area2 < 0 else poly


def extrude_poly(poly, z0, z1):
    cs = m3d.CrossSection([ensure_ccw(poly)])
    return m3d.Manifold.extrude(cs, z1 - z0).translate([0, 0, z0])


def box(x0, x1, y0, y1, z0, z1):
    return m3d.Manifold.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])


def cylinder_z(cx, cy, r, z0, z1, segs=CIRC_SEGS):
    return m3d.Manifold.cylinder(z1 - z0, r, r, segs).translate([cx, cy, z0])


def frustum_z(cx, cy, r_bot, r_top, z0, z1, segs=CIRC_SEGS):
    return m3d.Manifold.cylinder(z1 - z0, r_bot, r_top, segs).translate([cx, cy, z0])


def arc_sector_2d(r_in, r_out, deg0, deg1, segs=16):
    """2D ring sector polygon from deg0 to deg1 (degrees)."""
    pts = []
    for i in range(segs + 1):
        a = math.radians(deg0 + (deg1 - deg0) * i / segs)
        pts.append((r_out * math.cos(a), r_out * math.sin(a)))
    for i in range(segs, -1, -1):
        a = math.radians(deg0 + (deg1 - deg0) * i / segs)
        pts.append((r_in * math.cos(a), r_in * math.sin(a)))
    return pts


def rounded_rect_2d(x0, x1, y0, y1, r, segs=12):
    r = min(r, (x1 - x0) / 2.0 - 1e-4, (y1 - y0) / 2.0 - 1e-4)
    pts = []
    corners = [
        (x1 - r, y1 - r, 0.0, math.pi / 2),
        (x0 + r, y1 - r, math.pi / 2, math.pi),
        (x0 + r, y0 + r, math.pi, 3 * math.pi / 2),
        (x1 - r, y0 + r, 3 * math.pi / 2, 2 * math.pi),
    ]
    for cx, cy, a0, a1 in corners:
        for i in range(segs + 1):
            a = a0 + (a1 - a0) * i / segs
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def write_binary_stl(manifold_obj: m3d.Manifold, filename: str, header_text: str = ""):
    mesh = manifold_obj.to_mesh()
    verts = np.asarray(mesh.vert_properties, dtype=np.float32)[:, :3]
    tris = np.asarray(mesh.tri_verts, dtype=np.int32)

    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    normals = (normals / norms).astype(np.float32)

    dt = np.dtype([
        ("normal", "<f4", 3),
        ("v1", "<f4", 3),
        ("v2", "<f4", 3),
        ("v3", "<f4", 3),
        ("attr", "<u2"),
    ])
    out = np.zeros(len(tris), dtype=dt)
    out["normal"] = normals
    out["v1"] = v0
    out["v2"] = v1
    out["v3"] = v2
    out["attr"] = 0

    hdr = header_text.encode("ascii", errors="ignore")[:80].ljust(80, b"\x00")
    with open(filename, "wb") as f:
        f.write(hdr)
        f.write(struct.pack("<I", len(tris)))
        f.write(out.tobytes())
    return len(tris)


# ==============================================================================
# BUILD INVERTED COOLER STAND
# ==============================================================================
def build_inverted_cooler_stand() -> m3d.Manifold:
    r_in = COOLER_INNER_DIA / 2.0        # 31.0 mm
    r_out = COOLER_OUTER_DIA / 2.0       # 34.2 mm
    r_shelf = r_in - LEDGE_WIDTH         # 27.5 mm (Ø55.0 mm open bottom hole)
    z_shelf = BASE_ELEVATION             # 10.0 mm
    z_collar_top = z_shelf + COLLAR_HEIGHT  # 18.0 mm
    z_rib_top = z_shelf + COOLER_RIB_H   # 38.0 mm

    # --------------------------------------------------------------------------
    # 1. Elevated Cylindrical Base + 4 Wide 45°-Arched Bottom Intake Vents
    #    - Outer shell from Z=0 to Z=z_collar_top
    #    - Inner hole: Ø62.0 mm above z_shelf, tapering smoothly at 45° down to
    #      Ø55.0 mm at z_shelf (and straight Ø55.0 mm below, then cut by 4 arches)
    # --------------------------------------------------------------------------
    outer_cyl = cylinder_z(0, 0, r_out, 0.0, z_collar_top)

    # Inner cavity above shelf (Ø62.0 mm)
    inner_upper = cylinder_z(0, 0, r_in, z_shelf, z_collar_top + 1.0)
    # Inner bottom hole (Ø55.0 mm)
    inner_bottom = cylinder_z(0, 0, r_shelf, -1.0, z_shelf + 0.5)
    # 45° printable bevel under the inner shelf (tapers from r_in at z_shelf-3.5 to r_shelf at z_shelf)
    shelf_bevel = frustum_z(0, 0, r_in, r_shelf, z_shelf - LEDGE_WIDTH, z_shelf)
    inner_under_bevel = cylinder_z(0, 0, r_in, -1.0, z_shelf - LEDGE_WIDTH + 0.05)

    base_ring = outer_cyl - (inner_upper + inner_bottom + shelf_bevel + inner_under_bevel)

    # 4 wide bottom airflow arches at 0°, 90°, 180°, 270° (Z = 0 .. z_shelf)
    # Each arch is a 45°-roofed trapezoid (wide 24 mm at bottom, narrowing at 45° to 8 mm at top)
    # -> 100% support-free!
    arch_w_bot = 24.0
    arch_h_vert = 2.0
    arch_h_top = z_shelf  # 10.0 mm
    arch_w_top = max(4.0, arch_w_bot - 2.0 * (arch_h_top - arch_h_vert))  # 8.0 mm

    arch_poly = [
        (-arch_w_bot / 2.0, -1.0),
        (arch_w_bot / 2.0, -1.0),
        (arch_w_bot / 2.0, arch_h_vert),
        (arch_w_top / 2.0, arch_h_top),
        (-arch_w_top / 2.0, arch_h_top),
        (-arch_w_bot / 2.0, arch_h_vert),
    ]
    # Extrude arch along Y (cutting front & back) and along X (cutting left & right)
    arch_cs = m3d.CrossSection([ensure_ccw(arch_poly)])
    arch_raw = m3d.Manifold.extrude(arch_cs, 2.0 * (r_out + 10.0))
    # Map (u=X, v=Z, w=Y) -> (u, w - offset, v)  [det = -1? Check: det([[1,0,0],[0,0,1],[0,1,0]]) = -1]
    # Use proper right-handed rotation (det = +1): (u, v, w) -> (u, -w, v)
    offset = r_out + 10.0
    mat_y = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, offset],
        [0.0, 1.0, 0.0, 0.0],
    ], dtype=np.float64)
    arch_along_y = arch_raw.transform(mat_y)

    # Rotate 90° around Z to cut along X too
    arch_along_x = arch_along_y.rotate([0, 0, 90])

    base_ring = base_ring - (arch_along_y + arch_along_x)

    # --------------------------------------------------------------------------
    # 2. Four Splayed Anti-Tipping X-Feet at 45°, 135°, 225°, 315°
    #    Smoothly hull-blended from the leg base into rounded low-profile feet
    # --------------------------------------------------------------------------
    feet = None
    for angle_deg in [45, 135, 225, 315]:
        # Build foot along +X then rotate by angle_deg
        # Inner anchor at collar leg (r_in .. r_out, Z = 0 .. z_collar_top - 2)
        # Outer foot tip at x = FOOT_RADIUS (rounded end, Z = 0 .. FOOT_THICK)
        leg_anchor = box(r_in + 0.5, r_out, -FOOT_WIDTH / 2.0, FOOT_WIDTH / 2.0, 0.0, z_shelf + 4.0)
        foot_tip = cylinder_z(FOOT_RADIUS - FOOT_WIDTH / 2.0, 0.0, FOOT_WIDTH / 2.0, 0.0, FOOT_THICK, segs=32)
        foot_one = m3d.Manifold.hull(leg_anchor + foot_tip)
        # Keep the inner cooler bore completely clean
        foot_one = foot_one - cylinder_z(0, 0, r_in, -1.0, z_collar_top + 5.0)
        foot_rot = foot_one.rotate([0, 0, angle_deg])
        feet = foot_rot if feet is None else (feet + foot_rot)

    # --------------------------------------------------------------------------
    # 3. Four Curved Cooler-Retaining Ribs at 45°, 135°, 225°, 315°
    #    Rise vertically from z_collar_top (18 mm) to z_rib_top (38 mm)
    #    Each spans 24° arc -> 96° total out of 360° -> 73.3% OPEN PERIMETER!
    #    Leaves huge clearance for side exhaust vents AND cooler USB-C cable!
    # --------------------------------------------------------------------------
    ribs = None
    rib_arc_half = 12.0  # 24° per rib
    for angle_deg in [45, 135, 225, 315]:
        poly = arc_sector_2d(r_in, r_out, angle_deg - rib_arc_half, angle_deg + rib_arc_half, segs=12)
        rib = extrude_poly(poly, z_collar_top - 1.0, z_rib_top)
        # Add subtle inner lead-in bevel at top of each rib so cooler drops in easily
        bevel_poly = arc_sector_2d(r_in - 0.5, r_in + 1.2, angle_deg - rib_arc_half - 1.0, angle_deg + rib_arc_half + 1.0, segs=12)
        bevel_bot = extrude_poly(
            arc_sector_2d(r_in - 0.5, r_in + 0.05, angle_deg - rib_arc_half - 1.0, angle_deg + rib_arc_half + 1.0, segs=12),
            z_rib_top - 2.0, z_rib_top - 1.95
        )
        bevel_top = extrude_poly(bevel_poly, z_rib_top, z_rib_top + 0.5)
        rib_bevel = m3d.Manifold.hull(bevel_bot + bevel_top)
        rib = rib - rib_bevel
        ribs = rib if ribs is None else (ribs + rib)

    # --------------------------------------------------------------------------
    # 4. Dual Vertical Phone-Holding U-Channel Arms (Left & Right at ±X)
    #    - Phone inner width: PHONE_SLOT_WIDTH (76.4 mm -> X = ±38.2 mm)
    #    - Phone inner thickness: PHONE_SLOT_THICK (11.2 mm -> Y = ±5.6 mm)
    #    - Connected to the lower collar (Z=10..18 mm) via 45°-printable gusset
    #      wings (no supports needed!).
    #    - Front & back retaining lips overlap 5.5 mm on each phone edge
    #      (|X| = 32.7 .. 38.2 mm) -> clears Ø53.8 mm camera bump (|X| <= 26.9 mm)
    #      with 5.8 mm margin!
    #    - Vertical button-relief slot on both outer side walls from Z=72..98 mm
    #      so Xiaomi 12S Ultra's power/volume buttons are never touched!
    #    - Top flared lead-in chamfer (Z=92..98 mm) for effortless drop-in.
    # --------------------------------------------------------------------------
    x_slot_half = PHONE_SLOT_WIDTH / 2.0          # 38.2 mm
    x_arm_out = x_slot_half + ARM_WALL_X          # 41.4 mm
    x_lip_in = x_slot_half - ARM_LIP_DEPTH        # 32.7 mm (outside Ø62 cooler R=31.0!)
    y_slot_half = PHONE_SLOT_THICK / 2.0          # 5.6 mm
    y_arm_out = y_slot_half + ARM_WALL_Y          # 8.4 mm

    arms = None
    for side in [-1.0, 1.0]:
        # Build right-side arm (+X) first, then mirror if side < 0
        # (a) 45°-printable gusset bracket connecting collar (x=r_in..r_out, z=z_shelf..z_collar_top)
        #     outward to the base of the U-channel (x=x_lip_in..x_arm_out, z=ARM_Z_START)
        #     Note: dx = x_arm_out - r_out = 41.4 - 34.2 = 7.2 mm,
        #     dz = ARM_Z_START - z_shelf = 28.0 - 10.0 = 18.0 mm -> angle = 68° from horizontal (super easy to print!)
        gusset_bot = box(r_in + 1.0, r_out, -y_arm_out, y_arm_out, z_shelf, z_collar_top)
        gusset_top = box(x_lip_in, x_arm_out, -y_arm_out, y_arm_out, ARM_Z_START - 1.0, ARM_Z_START + 1.0)
        gusset = m3d.Manifold.hull(gusset_bot + gusset_top)
        # Keep cooler bore clean
        gusset = gusset - cylinder_z(0, 0, r_in, -1.0, ARM_Z_START + 5.0)

        # (b) Vertical U-channel column from ARM_Z_START to ARM_Z_TOP
        #     Outer block minus inner phone slot
        arm_outer = box(x_lip_in, x_arm_out, -y_arm_out, y_arm_out, ARM_Z_START, ARM_Z_TOP)

        # Inner phone slot cavity (extends slightly below ARM_Z_START through gusset top to clear phone corners)
        slot_cavity = box(
            x_lip_in - 1.0,
            x_slot_half,
            -y_slot_half,
            y_slot_half,
            z_collar_top + 2.0,
            ARM_Z_TOP + 1.0,
        )

        # Top flared lead-in funnel (Z = ARM_Z_TOP - LEAD_IN_H .. ARM_Z_TOP)
        z_flare_bot = ARM_Z_TOP - LEAD_IN_H
        flare_bot_slice = box(
            x_lip_in - 1.0,
            x_slot_half,
            -y_slot_half,
            y_slot_half,
            z_flare_bot - 0.05,
            z_flare_bot,
        )
        flare_top_slice = box(
            x_lip_in - 1.0,
            x_slot_half + LEAD_IN_FLARE,
            -(y_slot_half + LEAD_IN_FLARE),
            y_slot_half + LEAD_IN_FLARE,
            ARM_Z_TOP,
            ARM_Z_TOP + 0.5,
        )
        flare_cut = m3d.Manifold.hull(flare_bot_slice + flare_top_slice)

        # Button relief slot in outer side wall (Z = BTN_RELIEF_Z_START .. ARM_Z_TOP)
        # Leaves front and back vertical rails intact while freeing power/volume buttons completely
        btn_relief = box(
            x_slot_half - 1.0,
            x_arm_out + 1.0,
            -BTN_RELIEF_Y_WIDTH / 2.0,
            BTN_RELIEF_Y_WIDTH / 2.0,
            BTN_RELIEF_Z_START,
            ARM_Z_TOP + 1.0,
        )

        # Small drainage/airflow notch at lower side wall (Z = ARM_Z_START + 6 .. ARM_Z_START + 26)
        # Keeps the arms sleek, lightweight, and airy
        side_vent = box(
            x_slot_half - 1.0,
            x_arm_out + 1.0,
            -2.4,
            2.4,
            ARM_Z_START + 10.0,
            BTN_RELIEF_Z_START - 6.0,
        )

        arm_one = (gusset + arm_outer) - (slot_cavity + flare_cut + btn_relief + side_vent)

        if side < 0:
            arm_one = arm_one.rotate([0, 0, 180])

        arms = arm_one if arms is None else (arms + arm_one)

    # Combine all parts into a single watertight manifold
    stand = base_ring + feet + ribs + arms

    # Final clean pass: ensure flat bottom at Z=0 and clean inner cooler cylinder above shelf
    stand = stand - box(-100, 100, -100, 100, -20.0, 0.0)
    stand = stand - cylinder_z(0, 0, r_in, z_shelf, ARM_Z_TOP + 5.0)

    return stand


# ==============================================================================
# SIMPLE SOFTWARE 3D RENDERER FOR VISUAL VERIFICATION (numpy + PIL)
# ==============================================================================
def render_mesh_view(meshes_with_colors, elev_deg, azim_deg, img_size=(520, 520), title=""):
    """
    Render a list of (manifold, rgb_tuple, alpha) using painter's algorithm
    with flat Lambertian shading so we can visually inspect the 3D geometry.
    """
    elev = math.radians(elev_deg)
    azim = math.radians(azim_deg)

    # Rotation matrix: first yaw (azim around Z), then pitch (elev around X)
    # elev=0 -> straight horizontal front view (Z is screen-up, Y is depth)
    # elev=90 -> top-down view (Y is screen-up, -Z is depth)
    ca, sa = math.cos(azim), math.sin(azim)
    ce, se = math.cos(elev), math.sin(elev)

    rz = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]], dtype=np.float64)
    rx = np.array([[1, 0, 0], [0, ce, -se], [0, se, ce]], dtype=np.float64)
    rot = rx @ rz  # maps world (x,y,z) -> view (vx, vy_depth, vz_up)

    all_polys = []
    all_pts = []

    for m_obj, color, alpha in meshes_with_colors:
        mesh = m_obj.to_mesh()
        verts = np.asarray(mesh.vert_properties, dtype=np.float64)[:, :3]
        tris = np.asarray(mesh.tri_verts, dtype=np.int32)
        tv = verts @ rot.T
        all_pts.append(tv)

        v0 = tv[tris[:, 0]]
        v1 = tv[tris[:, 1]]
        v2 = tv[tris[:, 2]]

        # Face normal in view space (camera looks along +Y_view, screen is X_view, Z_view)
        n = np.cross(v1 - v0, v2 - v0)
        n_len = np.linalg.norm(n, axis=1, keepdims=True)
        n = np.divide(n, np.where(n_len == 0, 1.0, n_len))

        # Backface cull: camera is at -Y_view looking toward +Y_view, so front-facing has n_y < 0
        # Wait: let's check both signs or use abs shading for translucent mockups
        light_dir = np.array([-0.45, -0.75, 0.55])
        light_dir /= np.linalg.norm(light_dir)

        depth = (v0[:, 1] + v1[:, 1] + v2[:, 1]) / 3.0
        for i in range(len(tris)):
            if alpha >= 0.99 and n[i, 1] > 0.05:
                continue
            diff = abs(float(np.dot(n[i], light_dir)))
            shade = 0.28 + 0.72 * diff
            c = tuple(int(min(255, max(0, ch * shade))) for ch in color)
            all_polys.append((depth[i], v0[i], v1[i], v2[i], c, alpha))

    pts_cat = np.vstack(all_pts)
    xmin, xmax = pts_cat[:, 0].min(), pts_cat[:, 0].max()
    zmin, zmax = pts_cat[:, 2].min(), pts_cat[:, 2].max()
    cx = (xmin + xmax) / 2.0
    cz = (zmin + zmax) / 2.0
    span = max(xmax - xmin, zmax - zmin) * 1.18

    w, h = img_size
    scale = min(w, h - 36) / span

    def project(p):
        px = w / 2.0 + (p[0] - cx) * scale
        py = (h + 24) / 2.0 - (p[2] - cz) * scale
        return (px, py)

    # Sort back-to-front (largest Y_view first)
    all_polys.sort(key=lambda item: -item[0])

    img = Image.new("RGBA", (w, h), (248, 249, 252, 255))
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw_ov = ImageDraw.Draw(overlay)

    for _, p0, p1, p2, c, alpha in all_polys:
        pts2d = [project(p0), project(p1), project(p2)]
        if alpha >= 0.99:
            draw.polygon(pts2d, fill=(*c, 255))
        else:
            draw_ov.polygon(pts2d, fill=(*c, int(alpha * 255)))

    img = Image.alpha_composite(img, overlay).convert("RGB")
    draw_final = ImageDraw.Draw(img)
    if title:
        draw_final.text((14, 10), title, fill=(30, 35, 45))
    return img


def build_mockup_cooler_and_phone():
    """Build simple reference mockups of the Ø60x26mm cooler & inverted Xiaomi 12S Ultra."""
    cooler = cylinder_z(0, 0, 30.0, BASE_ELEVATION, BASE_ELEVATION + COOLER_NOMINAL_H, segs=48)

    # Phone body (75.0 x 9.06 x 163.2 mm), resting upside-down on cooler top (Z = 36 mm)
    z0 = BASE_ELEVATION + COOLER_NOMINAL_H
    phone_body = box(-37.5, 37.5, -4.53, 4.53, z0, z0 + 163.2)
    # Camera island (Ø53.8 mm, 4.5 mm thick on +Y back face, center 31.7 mm from top edge -> Z = z0 + 31.7)
    cam = m3d.Manifold.cylinder(4.5, 26.9, 26.9, 48).rotate([-90, 0, 0]).translate([0, 4.53, z0 + 31.7])
    phone = phone_body + cam
    return cooler, phone


def main():
    print("Generating Xiaomi 12S Ultra Inverted 6cm Cooler Stand...")
    stand = build_inverted_cooler_stand()
    status = stand.status()
    vol_mm3 = stand.volume()
    bbox = stand.bounding_box()

    stl_path = "xiaomi_12s_ultra_inverted_cooler_stand.stl"
    n_tris = write_binary_stl(
        stand,
        stl_path,
        "Xiaomi 12S Ultra Inverted 6cm Cooler Stand - Manifold3D",
    )

    print(f"  [OK] {stl_path}")
    print(f"       Status: {status}")
    print(f"       Triangles: {n_tris}")
    print(f"       Volume: {vol_mm3 / 1000.0:.2f} cm^3 (~{vol_mm3 / 1000.0 * 1.24:.1f} g PLA at 100% infill, ~{vol_mm3 / 1000.0 * 0.55:.1f} g at 20% infill)")
    print(f"       BBox (mm): X=[{bbox[0]:.2f}, {bbox[3]:.2f}] ({bbox[3]-bbox[0]:.2f}), "
          f"Y=[{bbox[1]:.2f}, {bbox[4]:.2f}] ({bbox[4]-bbox[1]:.2f}), "
          f"Z=[{bbox[2]:.2f}, {bbox[5]:.2f}] ({bbox[5]-bbox[2]:.2f})")

    # Render 2x2 preview grid
    print("Rendering 3D preview image...")
    cooler, phone = build_mockup_cooler_and_phone()

    v1 = render_mesh_view([(stand, (65, 130, 210), 1.0)], 28, -38, title="1. Stand Only (Isometric)")
    v2 = render_mesh_view([(stand, (65, 130, 210), 1.0)], 8, 0, title="2. Front View (Bottom Vents & Arms)")
    v3 = render_mesh_view([(stand, (65, 130, 210), 1.0)], 85, -35, title="3. Top View (Open Fan Hole & Camera Clearance)")
    v4 = render_mesh_view(
        [
            (stand, (65, 130, 210), 1.0),
            (cooler, (220, 90, 70), 0.55),
            (phone, (50, 55, 65), 0.35),
        ],
        22, -32,
        title="4. Assembly: Stand + 60x26mm Cooler + Inverted Phone",
    )

    grid = Image.new("RGB", (1040, 1040), (230, 232, 238))
    grid.paste(v1, (0, 0))
    grid.paste(v2, (520, 0))
    grid.paste(v3, (0, 520))
    grid.paste(v4, (520, 520))
    preview_path = "inverted_cooler_stand_preview.png"
    grid.save(preview_path)
    print(f"  [OK] {preview_path}")


if __name__ == "__main__":
    main()
