"""
Blender Python script: procedural 3D hand model
Run inside Blender via: Scripting workspace → Open → Run Script
  or from the command line:
    blender --background --python hand_model.py

The script builds a human right-hand mesh from scratch using Blender's bmesh
API, then rigs it with a simple armature so fingers can be posed.

Structure
---------
  • Palm  – single box-like solid
  • 5 fingers (thumb + 4 fingers), each made of 3 phalanges (bones / segments)
  • Smooth-shaded, Subdivision Surface modifier applied at level 2
  • Simple skin-toned material
  • Armature with one bone per phalange for easy posing
"""

import bpy
import bmesh
import math
from mathutils import Vector, Matrix


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def new_mesh_object(name: str, mesh_data) -> bpy.types.Object:
    obj = bpy.data.objects.new(name, mesh_data)
    bpy.context.collection.objects.link(obj)
    return obj


def select_only(obj: bpy.types.Object):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def add_subsurf(obj: bpy.types.Object, levels: int = 2):
    mod = obj.modifiers.new("Subsurf", "SUBSURF")
    mod.levels = levels
    mod.render_levels = levels
    mod.subdivision_type = "CATMULL_CLARK"


def set_smooth(obj: bpy.types.Object):
    select_only(obj)
    bpy.ops.object.shade_smooth()


def make_skin_material() -> bpy.types.Material:
    mat = bpy.data.materials.new("Skin")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.91, 0.72, 0.58, 1.0)
        bsdf.inputs["Subsurface Weight"].default_value = 0.35
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.2, 0.1)
        bsdf.inputs["Roughness"].default_value = 0.55
        bsdf.inputs["Specular IOR Level"].default_value = 0.25
    return mat


def create_box(
    cx: float, cy: float, cz: float,
    w: float, d: float, h: float
) -> bpy.types.Mesh:
    """Return a mesh of a box centred at (cx, cy, cz) with given extents."""
    me = bpy.data.meshes.new("box")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector((w, d, h)), verts=bm.verts)
    bmesh.ops.translate(bm, vec=Vector((cx, cy, cz)), verts=bm.verts)
    bm.to_mesh(me)
    bm.free()
    return me


# ---------------------------------------------------------------------------
# Geometry parameters (all in metres, roughly life-sized)
# ---------------------------------------------------------------------------

PALM_W = 0.082   # left-right (x)
PALM_D = 0.020   # front-back  (y)
PALM_H = 0.090   # up-down     (z)

# Each finger: (x_offset_from_palm_centre, [phalange heights], [phalange radii])
# x offset: thumb is to the right (positive x), pinky to the left (negative x)
FINGER_DATA = {
    #  name       x_off   y_off  len0   len1   len2   r0     r1     r2
    "thumb":  ( 0.040, -0.015, 0.040, 0.030, 0.025, 0.013, 0.011, 0.009),
    "index":  ( 0.028,  0.000, 0.045, 0.030, 0.022, 0.011, 0.009, 0.008),
    "middle": ( 0.009,  0.002, 0.050, 0.033, 0.024, 0.011, 0.009, 0.008),
    "ring":   (-0.009,  0.000, 0.046, 0.030, 0.022, 0.010, 0.009, 0.007),
    "pinky":  (-0.027, -0.004, 0.034, 0.022, 0.016, 0.009, 0.008, 0.006),
}

# Knuckle z-positions relative to palm top (PALM_H/2)
KNUCKLE_OFFSET = {
    "thumb":  -0.020,
    "index":   0.000,
    "middle":  0.002,
    "ring":    0.000,
    "pinky":  -0.006,
}


def cylinder_mesh(
    cx: float, cy: float, z_bot: float, z_top: float,
    r_bot: float, r_top: float,
    segments: int = 8,
    name: str = "cyl"
) -> bpy.types.Mesh:
    """Truncated cone / cylinder with flat caps."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    verts_bot = []
    verts_top = []
    for i in range(segments):
        angle = 2 * math.pi * i / segments
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        verts_bot.append(bm.verts.new((cx + r_bot * cos_a, cy + r_bot * sin_a, z_bot)))
        verts_top.append(bm.verts.new((cx + r_top * cos_a, cy + r_top * sin_a, z_top)))
    bm.verts.ensure_lookup_table()

    # side faces
    for i in range(segments):
        j = (i + 1) % segments
        bm.faces.new([verts_bot[i], verts_bot[j], verts_top[j], verts_top[i]])

    # bottom cap
    bm.faces.new(verts_bot[::-1])
    # top cap
    bm.faces.new(verts_top)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    return me


# ---------------------------------------------------------------------------
# Build hand mesh by joining palm + finger cylinders via bmesh
# ---------------------------------------------------------------------------

def build_hand_mesh() -> bpy.types.Mesh:
    bm = bmesh.new()

    # --- Palm ---
    palm_top_z = PALM_H / 2
    palm_bot_z = -PALM_H / 2

    # Create palm as a tapered box using 8 vertices
    pw, pd, ph = PALM_W, PALM_D, PALM_H
    # Slightly taper the palm at the top (towards fingers) and bottom (wrist)
    bots = [
        bm.verts.new((-pw * 0.52, -pd * 0.52, palm_bot_z)),
        bm.verts.new(( pw * 0.52, -pd * 0.52, palm_bot_z)),
        bm.verts.new(( pw * 0.52,  pd * 0.52, palm_bot_z)),
        bm.verts.new((-pw * 0.52,  pd * 0.52, palm_bot_z)),
    ]
    tops = [
        bm.verts.new((-pw * 0.50, -pd * 0.48, palm_top_z)),
        bm.verts.new(( pw * 0.50, -pd * 0.48, palm_top_z)),
        bm.verts.new(( pw * 0.50,  pd * 0.48, palm_top_z)),
        bm.verts.new((-pw * 0.50,  pd * 0.48, palm_top_z)),
    ]
    bm.faces.new([bots[0], bots[1], bots[2], bots[3]])  # bottom
    bm.faces.new([tops[3], tops[2], tops[1], tops[0]])  # top
    bm.faces.new([bots[0], bots[1], tops[1], tops[0]])  # front
    bm.faces.new([bots[1], bots[2], tops[2], tops[1]])  # right
    bm.faces.new([bots[2], bots[3], tops[3], tops[2]])  # back
    bm.faces.new([bots[3], bots[0], tops[0], tops[3]])  # left

    bm.faces.ensure_lookup_table()
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    # --- Fingers ---
    for fname, (xoff, yoff, l0, l1, l2, r0, r1, r2) in FINGER_DATA.items():
        kz = palm_top_z + KNUCKLE_OFFSET[fname]
        lengths = [l0, l1, l2]
        radii   = [r0, r1, r2]
        cur_z = kz
        # Thumb tilts outward
        tilt_x = math.radians(30) if fname == "thumb" else 0.0
        for seg_idx, (seg_len, seg_r_bot, seg_r_top) in enumerate(
            zip(lengths, radii, radii[1:] + [radii[-1] * 0.7])
        ):
            z_bot = cur_z
            z_top = cur_z + seg_len * math.cos(tilt_x) if fname == "thumb" else cur_z + seg_len
            x_bot = xoff
            x_top = xoff + seg_len * math.sin(tilt_x) if fname == "thumb" else xoff
            segs = 8
            vb, vt = [], []
            for i in range(segs):
                angle = 2 * math.pi * i / segs
                ca, sa = math.cos(angle), math.sin(angle)
                vb.append(bm.verts.new((
                    x_bot + seg_r_bot * ca,
                    yoff + seg_r_bot * sa,
                    z_bot
                )))
                vt.append(bm.verts.new((
                    x_top + seg_r_top * ca,
                    yoff + seg_r_top * sa,
                    z_top
                )))
            for i in range(segs):
                j = (i + 1) % segs
                bm.faces.new([vb[i], vb[j], vt[j], vt[i]])
            if seg_idx == 0:
                bm.faces.new(vb[::-1])   # knuckle base cap (hidden inside palm)
            bm.faces.new(vt)             # fingertip cap for last segment
            cur_z = z_top
            xoff = x_top

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("Hand")
    bm.to_mesh(me)
    bm.free()
    return me


# ---------------------------------------------------------------------------
# Armature (simple, one bone per phalange + palm root)
# ---------------------------------------------------------------------------

def build_armature() -> bpy.types.Object:
    arm = bpy.data.armatures.new("HandArmature")
    arm_obj = bpy.data.objects.new("HandRig", arm)
    bpy.context.collection.objects.link(arm_obj)
    select_only(arm_obj)
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm.edit_bones

    # Root / palm bone
    root = eb.new("palm")
    root.head = Vector((0, 0, -PALM_H / 2))
    root.tail = Vector((0, 0,  PALM_H / 2))

    for fname, (xoff, yoff, l0, l1, l2, r0, r1, r2) in FINGER_DATA.items():
        kz = PALM_H / 2 + KNUCKLE_OFFSET[fname]
        tilt = math.radians(30) if fname == "thumb" else 0.0
        lengths = [l0, l1, l2]
        parent_bone = root
        cur_z = kz
        cur_x = xoff
        for seg_idx, seg_len in enumerate(lengths):
            bone_name = f"{fname}_{seg_idx + 1}"
            b = eb.new(bone_name)
            b.head = Vector((cur_x, yoff, cur_z))
            dz = seg_len * math.cos(tilt)
            dx = seg_len * math.sin(tilt) if fname == "thumb" else 0
            cur_z += dz
            cur_x += dx
            b.tail = Vector((cur_x, yoff, cur_z))
            b.parent = parent_bone
            b.use_connect = seg_idx > 0
            parent_bone = b

    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # Remove default objects
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()

    skin_mat = make_skin_material()

    # Build hand mesh
    me = build_hand_mesh()
    hand_obj = new_mesh_object("Hand", me)
    hand_obj.data.materials.append(skin_mat)
    set_smooth(hand_obj)
    add_subsurf(hand_obj, levels=2)

    # Build armature
    arm_obj = build_armature()
    arm_obj.display_type = "STICK"

    # Parent hand to armature (Armature Deform)
    select_only(hand_obj)
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.parent_set(type="ARMATURE_NAME")

    # Camera & light for a nice render
    bpy.ops.object.camera_add(location=(0.0, -0.35, 0.10))
    cam = bpy.context.active_object
    cam.rotation_euler = (math.radians(85), 0, 0)
    bpy.context.scene.camera = cam

    bpy.ops.object.light_add(type="SUN", location=(0.2, -0.3, 0.5))
    sun = bpy.context.active_object
    sun.data.energy = 3.0
    sun.rotation_euler = (math.radians(45), 0, math.radians(30))

    bpy.ops.object.light_add(type="AREA", location=(-0.2, -0.2, 0.3))
    fill = bpy.context.active_object
    fill.data.energy = 50.0

    # Frame all
    bpy.ops.object.select_all(action="SELECT")
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            with bpy.context.temp_override(area=area):
                bpy.ops.view3d.view_selected()
            break

    print("Hand model created successfully.")
    print("  Objects:", [o.name for o in bpy.context.scene.objects])


if __name__ == "__main__":
    main()
