#!/usr/bin/env python3
"""
Parametric 3D Model Generator: Xiaomi 12S Ultra 6cm Magnetic Cooling Case
with Aluminum-Frame Thermal Conduction Channels.

Reference dimensions extracted from `小米12S-ultra键盘壳v4.stl` (verified fit):
  - Inner length (X): 163.9 mm  (phone: 163.17 mm + 0.73 mm clearance)
  - Inner width  (Y):  75.6 mm  (phone:  74.97 mm + 0.63 mm clearance)
  - Phone body thickness: 9.06 mm
  - Camera circular lens cutout: Ø53.7 mm, center at X=134.2 mm (31.7 mm from inner top), Y=0
  - Camera rectangular deco recess: 1.0 mm deep for X >= 103.5 mm

Thermal Architecture (bypassing the insulating vegan leather back):
  - Outer backplate has a Ø60.4 mm x 1.4 mm circular recess centered at X=68.0 mm, Y=0
    (just below the camera bump / directly under the Snapdragon 8+ Gen 1 SoC hotspot)
    to hold a 60 mm magnetic metal heat sink / cooling plate flush with the back.
  - Central Ø54.0 mm through-window exposes the inner face of the 60 mm metal plate while
    leaving a 3.2 mm wide retaining ledge.
  - Left side wall (Y=+37.8 mm, button-free aluminum frame): wide 56 mm recessed thermal
    conduction pocket (1.0 mm deep into wall) + angled floor channel directly into the
    60 mm metal plate, capturing heat from both the mid-frame and upper SoC-adjacent rail.
  - Right side wall (Y=-37.8 mm, below power/volume buttons): 30 mm recessed thermal
    conduction pocket (1.0 mm deep into wall) + floor channel directly into the 60 mm plate.
  - Designed for thermal grease / thermal silicone pad + copper foil/strip thermal bridge.
  - Flat outer back (Z=0) with 45° inner snap-lip for support-free FDM/SLA 3D printing.
"""

import math
import struct
import numpy as np
import manifold3d as m3d

# ==============================================================================
# PARAMETRIC CONFIGURATION (all units in mm)
# ==============================================================================
# Phone inner cavity (from verified reference STL)
INNER_LEN = 163.9        # X inner length (bottom USB-C to top IR)
INNER_WID = 75.6         # Y inner width
PHONE_THICK = 9.06       # Phone body thickness
INNER_CORNER_R = 8.0     # Inner corner fillet radius

# Case shell dimensions
WALL_X = 2.0             # Top & bottom wall thickness (matches reference)
WALL_Y = 2.4             # Left & right wall thickness (extra 0.4 mm for thermal pockets)
BACK_THICK = 2.4         # Main backplate thickness (1.2 mm plate recess + 1.2 mm channel floor)
LIP_HEIGHT = 1.2         # Front snap-lip height above phone body
LIP_OVERHANG = 0.9       # Front snap-lip inward overhang (45-deg printable)

# Camera module (from verified reference STL, relative to inner X=0 at WALL_X)
CAM_CENTER_X = WALL_X + 132.2   # = 134.2 mm (31.7 mm from inner top edge)
CAM_CENTER_Y = 0.0
CAM_HOLE_DIA = 53.8             # Ø53.8 mm lens cutout
CAM_DECO_START_X = WALL_X + 101.5  # = 103.5 mm where rectangular deco plateau begins
CAM_DECO_DEPTH = 1.0            # 1.0 mm inner recess for camera deco plateau

# 6cm (60mm) Magnetic Cooling Fan & Metal Heat Sink Plate
FAN_DIA = 60.0                  # Nominal fan / plate diameter
PLATE_CLEARANCE = 0.4           # Radial fit clearance -> Ø60.4 mm recess
PLATE_RECESS_DIA = FAN_DIA + PLATE_CLEARANCE
PLATE_RECESS_DEPTH = 1.2        # Depth of circular recess on outer back (fits 1.0~1.2mm metal plate)
PLATE_WINDOW_DIA = 54.0         # Inner through-window (leaves 3.2 mm retaining ledge)
PLATE_CENTER_X = 68.0           # Centered right below camera deco / SoC zone
PLATE_CENTER_Y = 0.0

# Thermal Conduction Channels (Aluminum Side Rails -> 60mm Metal Plate)
CHANNEL_WALL_DEPTH = 1.0        # Pocket depth into side walls (leaves 1.4 mm solid outer wall)
CHANNEL_FLOOR_DEPTH = 1.2       # Channel floor at Z=1.2 mm -> EXACTLY coplanar with inner face of 1.2mm plate!
CHANNEL_WALL_Z_LO = 1.2         # Connects smoothly from channel floor Z=1.2 up the side rail
CHANNEL_WALL_Z_HI = 8.6         # Reaches middle-upper aluminum rail, stops below screen edge

# Left aluminum rail (Y > 0, no buttons) - wide SoC + mid-frame collector
LEFT_CH_X_MIN = 48.0
LEFT_CH_X_MAX = 102.0           # Stops just before camera deco step (103.5 mm)

# Right aluminum rail (Y < 0, buttons at X=82.8..120.9) - mid-frame collector below buttons
RIGHT_CH_X_MIN = 48.0
RIGHT_CH_X_MAX = 78.0           # Safely 4.8 mm clear of button cutout

# Secondary airflow / grease-relief micro-vent slots near plate perimeter (optional)
ADD_THERMAL_RIBS = True         # Micro-grooves inside rail pockets to hold thermal grease

# Derived outer bounds
OUTER_LEN = INNER_LEN + 2 * WALL_X     # 167.9 mm
OUTER_WID = INNER_WID + 2 * WALL_Y     # 80.4 mm
TOTAL_H = BACK_THICK + PHONE_THICK + LIP_HEIGHT  # 12.46 mm

# Mesh resolution
CIRC_SEGS = 96


# ==============================================================================
# GEOMETRY HELPERS (manifold3d)
# ==============================================================================
def rounded_rect_2d(x0: float, x1: float, y0: float, y1: float, r: float, segs_per_corner: int = 16):
    """Return a CCW 2D polygon [(x, y), ...] for a rounded rectangle."""
    r = min(r, (x1 - x0) / 2.0 - 1e-4, (y1 - y0) / 2.0 - 1e-4)
    pts = []
    corners = [
        (x1 - r, y1 - r, 0.0, math.pi / 2),
        (x0 + r, y1 - r, math.pi / 2, math.pi),
        (x0 + r, y0 + r, math.pi, 3 * math.pi / 2),
        (x1 - r, y0 + r, 3 * math.pi / 2, 2 * math.pi),
    ]
    for cx, cy, a0, a1 in corners:
        for i in range(segs_per_corner + 1):
            a = a0 + (a1 - a0) * (i / segs_per_corner)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def ensure_ccw(poly):
    """Ensure a 2D polygon is wound counter-clockwise (positive signed area)."""
    area2 = 0.0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        area2 += x1 * y2 - x2 * y1
    return list(reversed(poly)) if area2 < 0 else poly


def extrude_poly(poly, z0, z1):
    """Extrude a 2D polygon (auto-CCW) from z0 to z1."""
    cs = m3d.CrossSection([ensure_ccw(poly)])
    return m3d.Manifold.extrude(cs, z1 - z0).translate([0, 0, z0])


def extrude_rounded_rect(x0, x1, y0, y1, r, z0, z1, segs=16):
    """Create a manifold3d prism with rounded corners from z0 to z1."""
    poly = rounded_rect_2d(x0, x1, y0, y1, r, segs)
    return extrude_poly(poly, z0, z1)


def box(x0, x1, y0, y1, z0, z1):
    """Create an axis-aligned box manifold from (x0,y0,z0) to (x1,y1,z1)."""
    return m3d.Manifold.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])


def cylinder_z(cx, cy, r, z0, z1, segs=CIRC_SEGS):
    """Create a vertical cylinder centered at (cx, cy) from z0 to z1."""
    return m3d.Manifold.cylinder(z1 - z0, r, r, segs).translate([cx, cy, z0])


def stadium_cutout_x(x_min, x_max, y_center, y_width, z_center, z_height):
    """Cutout slot along X wall (for USB-C, speakers, IR) with rounded corners in Y-Z."""
    r = min(y_width, z_height) * 0.35
    poly = rounded_rect_2d(
        y_center - y_width / 2,
        y_center + y_width / 2,
        z_center - z_height / 2,
        z_center + z_height / 2,
        r,
        segs_per_corner=8,
    )
    cs = m3d.CrossSection([poly])
    # Extrude along Z then rotate so extrusion is along X
    # Local (u=Y, v=Z, w=X) -> rotate: X=w, Y=u, Z=v
    m = m3d.Manifold.extrude(cs, x_max - x_min)
    # Rotate around X/Y/Z: map (x,y,z) -> (z, x, y) using affine transform
    mat = np.array([
        [0.0, 0.0, 1.0, x_min],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    ], dtype=np.float64)
    return m.transform(mat)


def stadium_cutout_y(x_min, x_max, y_min, y_max, z_center, z_height):
    """Cutout slot along Y wall (for power/volume buttons) with rounded corners in X-Z."""
    r = min(x_max - x_min, z_height) * 0.35
    poly = rounded_rect_2d(
        x_min,
        x_max,
        z_center - z_height / 2,
        z_center + z_height / 2,
        r,
        segs_per_corner=8,
    )
    cs = m3d.CrossSection([ensure_ccw(poly)])
    m = m3d.Manifold.extrude(cs, y_max - y_min)
    # Proper right-handed rotation (det = +1): (u, v, w) -> (u, -w, v), then shift Y by y_max
    mat = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, y_max],
        [0.0, 1.0, 0.0, 0.0],
    ], dtype=np.float64)
    return m.transform(mat)


def write_binary_stl(manifold_obj: m3d.Manifold, filename: str, header_text: str = ""):
    """Export a manifold3d Manifold to binary STL format."""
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
# BUILD COOLING CASE
# ==============================================================================
def build_cooling_case() -> m3d.Manifold:
    outer_r = INNER_CORNER_R + max(WALL_X, WALL_Y)
    y_out = OUTER_WID / 2.0
    y_in = INNER_WID / 2.0

    # 1. Outer shell with subtle 0.6 mm bottom outer chamfer for comfortable hand feel
    #    (keep Z=0 flat on print bed, chamfered from Z=0..0.6 mm? Wait: 45-deg bottom
    #     chamfer prints cleanly too, or keep sharp/slight chamfer 0.4mm).
    shell_main = extrude_rounded_rect(
        0.0, OUTER_LEN, -y_out, y_out, outer_r, 0.0, TOTAL_H, segs=20
    )

    # 2. Inner phone cavity
    #    - Main cavity: Z = BACK_THICK to BACK_THICK + PHONE_THICK
    #    - Printable 45-deg snap-lip above phone: tapers inward by LIP_OVERHANG
    #      from Z = BACK_THICK + PHONE_THICK to TOTAL_H, then opens through top!
    z_phone_top = BACK_THICK + PHONE_THICK  # 11.26 mm
    cavity_main = extrude_rounded_rect(
        WALL_X, OUTER_LEN - WALL_X, -y_in, y_in, INNER_CORNER_R, BACK_THICK, z_phone_top, segs=20
    )

    # Opening through top lip (smaller by LIP_OVERHANG)
    lip_open = extrude_rounded_rect(
        WALL_X + LIP_OVERHANG,
        OUTER_LEN - WALL_X - LIP_OVERHANG,
        -(y_in - LIP_OVERHANG),
        (y_in - LIP_OVERHANG),
        INNER_CORNER_R - LIP_OVERHANG,
        z_phone_top - 0.5,
        TOTAL_H + 1.0,
        segs=20,
    )

    # Smooth 45-degree transition inside the lip (hull of two thin slices)
    lip_bot_slice = extrude_rounded_rect(
        WALL_X, OUTER_LEN - WALL_X, -y_in, y_in, INNER_CORNER_R,
        z_phone_top - 0.05, z_phone_top, segs=20
    )
    lip_top_slice = extrude_rounded_rect(
        WALL_X + LIP_OVERHANG,
        OUTER_LEN - WALL_X - LIP_OVERHANG,
        -(y_in - LIP_OVERHANG),
        (y_in - LIP_OVERHANG),
        INNER_CORNER_R - LIP_OVERHANG,
        z_phone_top + LIP_OVERHANG,
        z_phone_top + LIP_OVERHANG + 0.05,
        segs=20,
    )
    lip_chamfer = m3d.Manifold.hull(lip_bot_slice + lip_top_slice)

    # 3. Camera rectangular deco inner recess (1.0 mm deeper for X >= CAM_DECO_START_X)
    cam_deco_recess = extrude_rounded_rect(
        CAM_DECO_START_X,
        OUTER_LEN - WALL_X,
        -y_in,
        y_in,
        INNER_CORNER_R,
        BACK_THICK - CAM_DECO_DEPTH,
        BACK_THICK + 1.0,
        segs=16,
    )

    # 4. Camera circular lens through-cutout (Ø53.8 mm)
    cam_hole = cylinder_z(CAM_CENTER_X, CAM_CENTER_Y, CAM_HOLE_DIA / 2.0, -1.0, BACK_THICK + 2.0)

    # 5. 6cm (60mm) Magnetic Metal Heat-Sink Seat
    #    - Outer circular recess: Ø60.4 mm, Z = 0 to PLATE_RECESS_DEPTH (1.4 mm)
    #    - Inner through-window: Ø54.0 mm, Z = -1 to BACK_THICK + 1
    plate_recess = cylinder_z(
        PLATE_CENTER_X, PLATE_CENTER_Y, PLATE_RECESS_DIA / 2.0, -0.5, PLATE_RECESS_DEPTH
    )
    plate_window = cylinder_z(
        PLATE_CENTER_X, PLATE_CENTER_Y, PLATE_WINDOW_DIA / 2.0, -1.0, BACK_THICK + 1.0
    )

    # 6. Thermal Conduction Channels (Aluminum Side Frame -> 60mm Metal Plate)
    #    Each side has:
    #    (a) Vertical rail pocket recessed 1.0 mm into the inner side wall
    #        (holds thermal grease / 1mm thermal pad / bent copper wing against phone's aluminum rail)
    #    (b) Inner floor channel (1.0 mm deep, Z = 1.2..2.2 mm) connecting the rail pocket
    #        directly across the retaining ledge into the Ø54 mm open back of the 60 mm metal plate!
    z_floor_ch = BACK_THICK - CHANNEL_FLOOR_DEPTH  # 1.2 mm (overlaps 0.2 mm into plate recess Z=1.4 so copper/grease contacts plate directly!)

    # Left rail pocket (Y = +y_in .. +y_in + CHANNEL_WALL_DEPTH, button-free side)
    left_rail_pocket = box(
        LEFT_CH_X_MIN,
        LEFT_CH_X_MAX,
        y_in - 0.5,
        y_in + CHANNEL_WALL_DEPTH,
        CHANNEL_WALL_Z_LO,
        CHANNEL_WALL_Z_HI,
    )
    # Left floor bridge: trapezoid from rail pocket (X=48..102) into 60mm plate center zone
    # Coplanar at Z=1.2 mm with inner face of the 1.2mm metal plate -> flat copper bridge with zero air gap!
    left_ch_poly = [
        (LEFT_CH_X_MIN, y_in + CHANNEL_WALL_DEPTH),
        (LEFT_CH_X_MAX, y_in + CHANNEL_WALL_DEPTH),
        (PLATE_CENTER_X + 16.0, PLATE_WINDOW_DIA / 2.0 - 4.0),
        (PLATE_CENTER_X - 16.0, PLATE_WINDOW_DIA / 2.0 - 4.0),
    ]
    left_floor_ch = extrude_poly(left_ch_poly, z_floor_ch, BACK_THICK + 0.5)

    # Right rail pocket (Y = -y_in - CHANNEL_WALL_DEPTH .. -y_in, below power/volume buttons)
    right_rail_pocket = box(
        RIGHT_CH_X_MIN,
        RIGHT_CH_X_MAX,
        -(y_in + CHANNEL_WALL_DEPTH),
        -(y_in - 0.5),
        CHANNEL_WALL_Z_LO,
        CHANNEL_WALL_Z_HI,
    )
    # Right floor bridge: connects right rail pocket straight into 60mm metal plate
    right_ch_poly = [
        (PLATE_CENTER_X - 15.0, -(PLATE_WINDOW_DIA / 2.0 - 4.0)),
        (PLATE_CENTER_X + 10.0, -(PLATE_WINDOW_DIA / 2.0 - 4.0)),
        (RIGHT_CH_X_MAX, -(y_in + CHANNEL_WALL_DEPTH)),
        (RIGHT_CH_X_MIN, -(y_in + CHANNEL_WALL_DEPTH)),
    ]
    right_floor_ch = extrude_poly(right_ch_poly, z_floor_ch, BACK_THICK + 0.5)

    # 7. Side Port & Button Cutouts (exact positions from reference STL)
    z_mid = BACK_THICK + PHONE_THICK / 2.0  # 6.73 mm (phone midplane)

    cutouts = []
    # Bottom wall (X = 0..WALL_X): USB-C, bottom speaker, mic
    cutouts.append(stadium_cutout_x(-1.0, WALL_X + 1.0, 0.2, 14.0, z_mid, 6.8))     # USB-C port
    cutouts.append(stadium_cutout_x(-1.0, WALL_X + 1.0, -22.0, 15.5, z_mid, 4.6))   # Bottom speaker
    cutouts.append(stadium_cutout_x(-1.0, WALL_X + 1.0, 11.1, 3.6, z_mid, 3.6))     # Bottom mic

    # Top wall (X = OUTER_LEN - WALL_X .. OUTER_LEN): IR blaster, top mic, top speaker
    cutouts.append(stadium_cutout_x(OUTER_LEN - WALL_X - 1.0, OUTER_LEN + 1.0, -13.9, 3.8, z_mid, 3.8))  # IR blaster
    cutouts.append(stadium_cutout_x(OUTER_LEN - WALL_X - 1.0, OUTER_LEN + 1.0, -8.6, 3.6, z_mid, 3.6))   # Top mic
    cutouts.append(stadium_cutout_x(OUTER_LEN - WALL_X - 1.0, OUTER_LEN + 1.0, 15.3, 12.0, z_mid, 4.6))  # Top speaker

    # Right wall (Y = -y_out .. -y_in): Power + Volume rocker cutout (X = 82.5..121.2)
    cutouts.append(stadium_cutout_y(82.5, 121.2, -y_out - 1.0, -y_in + 1.0, z_mid, 5.4))

    # Combine all subtractions
    sub_all = (
        cavity_main
        + lip_open
        + lip_chamfer
        + cam_deco_recess
        + cam_hole
        + plate_recess
        + plate_window
        + left_rail_pocket
        + left_floor_ch
        + right_rail_pocket
        + right_floor_ch
    )
    for c in cutouts:
        sub_all = sub_all + c

    case = shell_main - sub_all

    # 8. Optional grease-retention micro-ribs inside the side rail pockets
    #    Tiny 0.3 mm ridges help hold thermal grease / keep copper strip pressed evenly
    if ADD_THERMAL_RIBS:
        ribs = []
        # Left pocket micro-ribs (horizontal spacing every 12 mm)
        for rx in np.arange(LEFT_CH_X_MIN + 8.0, LEFT_CH_X_MAX - 6.0, 12.0):
            ribs.append(box(rx - 0.6, rx + 0.6, y_in + CHANNEL_WALL_DEPTH - 0.35, y_in + CHANNEL_WALL_DEPTH + 0.1,
                            CHANNEL_WALL_Z_LO + 0.8, CHANNEL_WALL_Z_HI - 0.8))
        # Right pocket micro-ribs
        for rx in np.arange(RIGHT_CH_X_MIN + 7.0, RIGHT_CH_X_MAX - 5.0, 10.0):
            ribs.append(box(rx - 0.6, rx + 0.6, -(y_in + CHANNEL_WALL_DEPTH + 0.1), -(y_in + CHANNEL_WALL_DEPTH - 0.35),
                            CHANNEL_WALL_Z_LO + 0.8, CHANNEL_WALL_Z_HI - 0.8))
        for r in ribs:
            case = case + r

    return case


# ==============================================================================
# BUILD MATCHING 60MM METAL PLATE + COPPER THERMAL BRIDGE TEMPLATE
# ==============================================================================
def build_thermal_insert_template() -> m3d.Manifold:
    """
    Build a 1:1 3D reference model of the metal insert assembly:
      - Ø60.0 mm x 1.2 mm circular magnetic metal cooling plate (fits outer recess)
      - 0.4 mm thick copper thermal bridge wings extending from the inner face of the
        plate along the floor channels and bending 90° up into the left & right
        aluminum-frame pockets (where thermal grease/pads contact the phone frame).
    Useful as a visual assembly reference or cutting/bending template.
    """
    y_in = INNER_WID / 2.0
    plate_thick = 1.2
    wing_thick = 0.4

    # 60mm circular magnetic metal plate
    disc = cylinder_z(PLATE_CENTER_X, PLATE_CENTER_Y, FAN_DIA / 2.0, 0.0, plate_thick)

    # Left floor copper bridge strip (sits at Z = plate_thick .. plate_thick + wing_thick)
    left_poly = [
        (LEFT_CH_X_MIN + 1.0, y_in + 0.6),
        (LEFT_CH_X_MAX - 1.0, y_in + 0.6),
        (PLATE_CENTER_X + 14.5, 0.0),
        (PLATE_CENTER_X - 14.5, 0.0),
    ]
    left_floor = extrude_poly(left_poly, plate_thick, plate_thick + wing_thick)
    # Left vertical wing pressing against phone's left aluminum rail
    left_wing = box(
        LEFT_CH_X_MIN + 1.0,
        LEFT_CH_X_MAX - 1.0,
        y_in + 0.2,
        y_in + 0.2 + wing_thick,
        plate_thick,
        CHANNEL_WALL_Z_HI - 0.4,
    )

    # Right floor copper bridge strip
    right_poly = [
        (PLATE_CENTER_X - 13.5, 0.0),
        (PLATE_CENTER_X + 9.0, 0.0),
        (RIGHT_CH_X_MAX - 1.0, -(y_in + 0.6)),
        (RIGHT_CH_X_MIN + 1.0, -(y_in + 0.6)),
    ]
    right_floor = extrude_poly(right_poly, plate_thick, plate_thick + wing_thick)
    # Right vertical wing pressing against phone's right aluminum rail
    right_wing = box(
        RIGHT_CH_X_MIN + 1.0,
        RIGHT_CH_X_MAX - 1.0,
        -(y_in + 0.2 + wing_thick),
        -(y_in + 0.2),
        plate_thick,
        CHANNEL_WALL_Z_HI - 0.4,
    )

    return disc + left_floor + left_wing + right_floor + right_wing


def main():
    print("Generating Xiaomi 12S Ultra 6cm Magnetic Cooling Case...")
    case = build_cooling_case()
    status = case.status()
    vol = case.volume()
    bbox = case.bounding_box()
    n_tris = write_binary_stl(
        case,
        "xiaomi_12s_ultra_cooling_case.stl",
        "Xiaomi 12S Ultra 6cm Magnetic Cooling Case - Manifold3D",
    )
    print(f"  [OK] xiaomi_12s_ultra_cooling_case.stl")
    print(f"       Status: {status}, Triangles: {n_tris}, Volume: {vol/1000:.2f} cm^3")
    print(f"       BBox (mm): X=[{bbox[0]:.2f}, {bbox[3]:.2f}] ({bbox[3]-bbox[0]:.2f}), "
          f"Y=[{bbox[1]:.2f}, {bbox[4]:.2f}] ({bbox[4]-bbox[1]:.2f}), "
          f"Z=[{bbox[2]:.2f}, {bbox[5]:.2f}] ({bbox[5]-bbox[2]:.2f})")

    print("Generating 1:1 Thermal Plate & Copper Bridge Reference Template...")
    insert = build_thermal_insert_template()
    n_tris2 = write_binary_stl(
        insert,
        "xiaomi_12s_ultra_thermal_bridge_template.stl",
        "Xiaomi 12S Ultra 60mm Plate + Copper Bridge Template - Manifold3D",
    )
    print(f"  [OK] xiaomi_12s_ultra_thermal_bridge_template.stl")
    print(f"       Status: {insert.status()}, Triangles: {n_tris2}, Volume: {insert.volume()/1000:.2f} cm^3")


if __name__ == "__main__":
    main()
