"""Render a scene written by export.write_scene. Runs inside Blender, not the project's Python:

    Blender -b --factory-startup --python glass_fem/render/blender_scene.py -- scene.npz out.png
        [--samples N] [--size PX] [--blend file.blend] [--absorption-test]

Everything is scaled up by SCALE, because Cycles' ray offsets suit objects of about one unit.
Transparent canes and the glass around them share one refractive index, so only the outer glass
surface refracts; canes add absorption. --absorption-test shows only the dye, in front of a unit
white background, and saves the linear image as .npy: pixels are then exp(-absorption * length).
"""
import argparse
import os
import sys
import tempfile

import bpy
import numpy as np
from mathutils import Vector

SCALE = 20.0


def add_mesh(name, verts, faces, material):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", (np.asarray(verts, np.float32) * SCALE).ravel())
    me.loops.add(faces.size)
    me.loops.foreach_set("vertex_index", faces.astype(np.int32).ravel())
    me.polygons.add(len(faces))
    me.polygons.foreach_set("loop_start", np.arange(0, faces.size, 3, dtype=np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
    me.update(calc_edges=True)
    if me.validate():
        raise RuntimeError(f"{name}: invalid mesh")
    me.set_sharp_from_angle(angle=0.7)
    me.materials.append(material)
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    return ob


def new_material(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.node_tree.nodes.clear()
    return m, m.node_tree.nodes, m.node_tree.links


def absorber(nodes, links, sources):
    """Volume absorbing sources[k] (a number per meter, or a grid name) in channel k."""
    total = None
    for k, src in enumerate(sources):
        color = [1.0, 1.0, 1.0, 1.0]
        color[k] = 0.0                      # absorbs channel k only
        a = nodes.new("ShaderNodeVolumeAbsorption")
        a.inputs["Color"].default_value = color
        if isinstance(src, str):
            attr = nodes.new("ShaderNodeAttribute")
            attr.attribute_name = src
            scale = nodes.new("ShaderNodeMath")
            scale.operation = "MULTIPLY"
            scale.inputs[1].default_value = 1 / SCALE
            links.new(attr.outputs["Fac"], scale.inputs[0])
            links.new(scale.outputs[0], a.inputs["Density"])
        else:
            a.inputs["Density"].default_value = float(src) / SCALE
        if total is None:
            total = a
        else:
            add = nodes.new("ShaderNodeAddShader")
            links.new(total.outputs[0], add.inputs[0])
            links.new(a.outputs[0], add.inputs[1])
            total = add
    return total


def glass_material(ior, tint):
    m, nodes, links = new_material("glass")
    out = nodes.new("ShaderNodeOutputMaterial")
    b = nodes.new("ShaderNodeBsdfGlass")
    b.inputs["Roughness"].default_value = 0.0
    b.inputs["IOR"].default_value = float(ior)
    # Shadow rays go straight through. Lamps then light what is inside directly, without the noise
    # of finding them by refraction; the price is that the glass casts no bright caustics.
    mix, ray = nodes.new("ShaderNodeMixShader"), nodes.new("ShaderNodeLightPath")
    links.new(ray.outputs["Is Shadow Ray"], mix.inputs[0])
    links.new(b.outputs[0], mix.inputs[1])
    links.new(nodes.new("ShaderNodeBsdfTransparent").outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], out.inputs["Surface"])
    if np.any(np.asarray(tint) > 0):
        links.new(absorber(nodes, links, tint).outputs[0], out.inputs["Volume"])
    return m


def cane_material(name, color, opaque, absorption):
    m, nodes, links = new_material(name)
    out = nodes.new("ShaderNodeOutputMaterial")
    if opaque:      # bonded inside glass, so it has no gloss of its own
        b = nodes.new("ShaderNodeBsdfDiffuse")
        b.inputs["Color"].default_value = (*map(float, color), 1)
        links.new(b.outputs[0], out.inputs["Surface"])
    else:
        links.new(nodes.new("ShaderNodeBsdfTransparent").outputs[0], out.inputs["Surface"])
        links.new(absorber(nodes, links, absorption).outputs[0], out.inputs["Volume"])
    return m


def add_dye(data, folder):
    try:
        import pyopenvdb as vdb
    except ImportError:
        import openvdb as vdb
    dye, cell = data["dye"], float(data["dye_cell"])
    grids, names = [], ["dye_r", "dye_g", "dye_b"]
    for k, name in enumerate(names):
        g = vdb.FloatGrid()
        g.copyFromArray(np.ascontiguousarray(dye[..., k], dtype=np.float32))
        g.name = name
        g.transform = vdb.createLinearTransform(voxelSize=cell * SCALE)
        g.transform.translate(tuple(float(v) * SCALE for v in data["dye_origin"]))
        grids.append(g)
    path = os.path.join(folder, "dye.vdb")
    vdb.write(path, grids=grids)
    vol = bpy.data.volumes.new("dye")
    vol.filepath = path
    vol.grids.load()
    if len(vol.grids) != 3:
        raise RuntimeError(f"dye volume did not load: {vol.grids.error_message}")
    m, nodes, links = new_material("dye")
    out = nodes.new("ShaderNodeOutputMaterial")
    links.new(absorber(nodes, links, names).outputs[0], out.inputs["Volume"])
    vol.materials.append(m)
    ob = bpy.data.objects.new("dye", vol)
    bpy.context.collection.objects.link(ob)


def world(color, strength):
    w = bpy.data.worlds.new("world")
    w.use_nodes = True
    b = w.node_tree.nodes["Background"]
    b.inputs["Color"].default_value = (*color, 1)
    b.inputs["Strength"].default_value = strength
    bpy.context.scene.world = w


def light(name, at, target, size, power, shape="RECTANGLE"):
    d = bpy.data.lights.new(name, "AREA")
    d.shape, d.size, d.size_y, d.energy = shape, size[0], size[1], power
    ob = bpy.data.objects.new(name, d)
    ob.location = at
    ob.rotation_euler = (Vector(target) - Vector(at)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(ob)


def camera(at, target, lens=85, ortho=None):
    c = bpy.data.cameras.new("camera")
    c.lens = lens
    if ortho:
        c.type, c.ortho_scale = "ORTHO", ortho
    ob = bpy.data.objects.new("camera", c)
    ob.location = at
    ob.rotation_euler = (Vector(target) - Vector(at)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(ob)
    bpy.context.scene.camera = ob


def studio(lo, hi):
    """A curved gray sweep, a large soft key, a rim strip and a low fill."""
    size = max(hi - lo)
    mid = 0.5 * (lo + hi)
    x = np.array([-12, 12]) * size
    a = np.linspace(0, 0.5 * np.pi, 24)
    y0, rad = 3.0 * size, 2.0 * size
    prof = np.vstack([[[-9 * size, 0]], np.column_stack([y0 + rad * np.sin(a), rad - rad * np.cos(a)]),
                      [[y0 + rad, 12 * size]]])
    v = np.array([[xx, p[0], p[1] + lo[2]] for p in prof for xx in x]) / SCALE
    i = np.arange(len(prof) - 1)[:, None] * 2
    f = np.concatenate([i + [0, 1, 3], i + [0, 3, 2]])
    m, nodes, links = new_material("sweep")
    b = nodes.new("ShaderNodeBsdfDiffuse")
    b.inputs["Color"].default_value = (0.07, 0.085, 0.11, 1)
    links.new(b.outputs[0], nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    add_mesh("sweep", v, f, m)
    s = size
    light("key", mid + Vector((-2.2 * s, -1.4 * s, 2.6 * s)), mid, (1.6 * s, 1.6 * s), 110 * s * s)
    light("rim", mid + Vector((2.4 * s, 1.2 * s, 1.2 * s)), mid, (0.5 * s, 2.4 * s), 70 * s * s)
    light("back", mid + Vector((0, 2.6 * s, 0.4 * s)), Vector((0, 5 * s, 0.6 * s)), (2 * s, 1 * s), 30 * s * s)
    world((0.6, 0.7, 0.9), 0.08)
    camera(mid + Vector((0, -5.2 * s, 2.0 * s)), mid - Vector((0, 0, 0.04 * s)), 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("out")
    ap.add_argument("--samples", type=int, default=256)
    ap.add_argument("--size", type=int, default=900)
    ap.add_argument("--blend")
    ap.add_argument("--absorption-test", action="store_true")
    o = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
    data = np.load(o.scene)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    cy = sc.cycles
    prefs = bpy.context.preferences.addons["cycles"].preferences
    try:
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == "METAL"
        cy.device = "GPU"
    except TypeError:       # no Metal on this machine
        cy.device = "CPU"
    cy.samples, cy.seed = o.samples, 1
    cy.max_bounces, cy.transmission_bounces, cy.transparent_max_bounces = 48, 40, 64
    cy.volume_bounces, cy.glossy_bounces = 0, 16
    cy.volume_step_rate, cy.volume_max_steps = 0.5, 4096
    sc.render.resolution_x = sc.render.resolution_y = o.size

    folder = tempfile.mkdtemp(prefix="glass_render_")
    if "dye" in data:
        add_dye(data, folder)
    if o.absorption_test:
        world((1, 1, 1), 1.0)
        c = np.asarray(data["dye_origin"]) + 0.5 * float(data["dye_cell"]) * (np.array(data["dye"].shape[:3]) - 1)
        extent = max(data["dye"].shape[:3]) * float(data["dye_cell"]) * SCALE
        c = Vector(c * SCALE)
        camera(c + Vector((0, -2 * extent, 0)), c, ortho=extent)
        sc.view_settings.view_transform = "Raw"
        sc.render.image_settings.file_format = "OPEN_EXR"
        sc.render.image_settings.color_depth = "32"
        sc.render.filepath = os.path.join(folder, "test.exr")
        cy.use_denoising = False
        bpy.ops.render.render(write_still=True)
        im = bpy.data.images.load(sc.render.filepath)
        im.colorspace_settings.name = "Non-Color"
        px = np.array(im.pixels[:], np.float32).reshape(o.size, o.size, -1)[..., :3]
        np.save(o.out, px)      # row 0 is the lowest z
        return
    cy.use_denoising = True
    v = data["glass_v"] * SCALE
    add_mesh("glass", data["glass_v"], data["glass_f"], glass_material(data["ior"], data["tint"]))
    for i in range(int(data["n_canes"])):
        k = f"cane{i}_"
        add_mesh(f"cane{i}", data[k + "v"], data[k + "f"],
                 cane_material(f"cane{i}", data[k + "color"], bool(data[k + "opaque"]), data[k + "absorption"]))
    studio(Vector(v.min(0)), Vector(v.max(0)))
    sc.view_settings.view_transform = "AgX"
    sc.render.filepath = os.path.abspath(o.out)
    if o.blend:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(o.blend))
    bpy.ops.render.render(write_still=True)


main()
