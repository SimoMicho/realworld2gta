"""Load a bundle from preview_bundle.py into the open Blender scene and render views of it.

Run inside Blender with BUNDLE (folder), OUT (folder) and VIEWS ({name: (eye, target)}) defined.
"""
import math
import os

import bpy
import numpy as np
from mathutils import Vector


def load(folder, origin):
    data = np.load(os.path.join(folder, "scene.npz"))
    collection = bpy.data.collections.new("rw2gta")
    bpy.context.scene.collection.children.link(collection)
    for i in range(int(data["n"])):
        name = str(data[f"{i}_name"])
        pos, uv, tri = data[f"{i}_pos"] - np.array(origin, np.float32), data[f"{i}_uv"], data[f"{i}_tri"]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(pos.tolist(), [], tri.tolist())
        layer = mesh.uv_layers.new()
        loops = uv[tri.reshape(-1)].copy()
        loops[:, 1] = 1 - loops[:, 1]
        layer.data.foreach_set("uv", loops.reshape(-1))
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        mat.use_backface_culling = True  # shows flipped faces as holes, like the game does
        shader = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        shader.inputs["Roughness"].default_value = 0.9
        path = os.path.join(folder, name + ".dds")
        if os.path.exists(path):
            image = mat.node_tree.nodes.new("ShaderNodeTexImage")
            image.image = bpy.data.images.load(path)
            mat.node_tree.links.new(image.outputs["Color"], shader.inputs["Base Color"])
        mesh.materials.append(mat)
        collection.objects.link(bpy.data.objects.new(name, mesh))


def render(views, out, size=(1280, 720)):
    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = size
    scene.render.image_settings.file_format = "JPEG"
    sun = bpy.data.objects.new("rw_sun", bpy.data.lights.new("rw_sun", "SUN"))
    sun.data.energy, sun.rotation_euler = 3.5, (math.radians(50), 0, math.radians(35))
    scene.collection.objects.link(sun)
    scene.world = bpy.data.worlds.new("rw_world")
    scene.world.use_nodes = True
    background = next(n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND")
    background.inputs[0].default_value = (0.55, 0.7, 0.9, 1)
    background.inputs[1].default_value = 0.8
    camera = bpy.data.objects.new("rw_cam", bpy.data.cameras.new("rw_cam"))
    camera.data.clip_end, camera.data.lens = 5000, 24
    scene.collection.objects.link(camera)
    scene.camera = camera
    for name, (eye, target) in views.items():
        camera.location = eye
        camera.rotation_euler = (Vector(target) - Vector(eye)).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = os.path.join(out, name + ".jpg")
        bpy.ops.render.render(write_still=True)
