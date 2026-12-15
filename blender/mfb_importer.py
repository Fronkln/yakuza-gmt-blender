from math import ceil, floor
from pathlib import Path
from struct import error as StructError

import bpy
from bpy.props import BoolProperty, StringProperty
from bpy.types import Operator
from bpy_extras.io_utils import ImportHelper
from mathutils import Quaternion, Vector

from ..gmt_lib.gmt.gmt_reader import read_ifa
from ..gmt_lib.gmt.structure.mfb import read_mfb
from ..yakuza_par_py.src.read import read_par
from ..yakuza_par_py.src.sllz import decompress_file
from .bone_props import get_bones_props
from .coordinate_converter import (
    assign_object_action,
    get_action_fcurves,
    get_action_groups,
    pos_to_blender,
    rot_to_blender,
    transform_location_to_blender,
    transform_rotation_to_blender,
)


_MOUTH_POSES = tuple(f"{index}.ifa" for index in range(50, 70))


def _target_armature(context):
    obj = context.active_object
    if obj is None:
        return None
    armature = obj if obj.type == 'ARMATURE' else obj.find_armature()
    if (armature and armature.is_editable and armature.pose.bones
            and context.view_layer.objects.get(armature.name) == armature):
        return armature
    return None


def _read_mouth_poses(source):
    archive = source.is_file()
    if source.is_dir():
        files = {path.name.lower(): path for path in source.iterdir() if path.is_file()}
        # Accept the extraction directory and the character directory as well as the mesh folder.
        if not any(name in files for name in _MOUTH_POSES):
            for folder in (source / "mesh", source / "mesh.par.unpack" / "mesh"):
                if folder.is_dir():
                    return _read_mouth_poses(folder)
            if (source / "mesh.par").is_file():
                return _read_mouth_poses(source / "mesh.par")
    elif archive:
        with source.open("rb") as stream:
            if stream.read(4) != b"PARC":
                raise ValueError("The IFA source must be a Yakuza 5 mesh.par or a folder containing its IFA files.")
        files = {Path(file.name).name.lower(): file for file in read_par(str(source)).files}
    else:
        raise ValueError("Select the character's mesh.par or extracted IFA folder.")

    missing = [name for name in _MOUTH_POSES if name not in files]
    if missing:
        raise ValueError(f"The IFA source is missing {', '.join(missing)}.")

    return [read_ifa(decompress_file(files[name]) if archive else str(files[name])) for name in _MOUTH_POSES]


def _armature_bone_props(context, armature):
    view_layer = context.view_layer
    active = view_layer.objects.active
    mode = armature.mode
    hidden = armature.hide_get()
    selected = armature.select_get()
    try:
        armature.hide_set(False)
        armature.select_set(True)
        view_layer.objects.active = armature
        bpy.ops.object.mode_set(mode='EDIT')
        props = get_bones_props(armature.data.edit_bones)
        for bone in props.values():
            bone.head = bone.head.copy()
        return props
    finally:
        if armature.mode != mode:
            bpy.ops.object.mode_set(mode=mode)
        view_layer.objects.active = active
        armature.select_set(selected)
        armature.hide_set(hidden)


def _convert_mouth_poses(poses, bone_props):
    return [
        {
            bone.name: (
                transform_location_to_blender(bone_props, bone.name, [pos_to_blender(bone.location)])[0],
                transform_rotation_to_blender(bone_props, bone.name, [rot_to_blender(bone.rotation)])[0].normalized(),
            )
            for bone in pose.bone_list
            if bone.name in bone_props
        }
        for pose in poses
    ]


def _blend_pose(location, rotation, target_location, target_rotation, weight):
    # Match the game's size-independent shortest-path rotation blend, including weights over 1.
    delta = rotation.rotation_difference(target_rotation)
    if delta.w < 0.0:
        delta.negate()
    rotation = (rotation @ Quaternion(delta.to_exponential_map() * weight)).normalized()
    return location + (target_location - location) * weight, rotation


def _write_action(action, armature, clip, poses, origin, frame_scale):
    names = sorted({name for pose in poses for name in pose})
    samples = {name: [] for name in names}
    frames = []
    for source_frame, weights in clip.vowel_weights():
        frames.append(origin + source_frame * frame_scale)
        current = {name: (Vector((0.0, 0.0, 0.0)), Quaternion()) for name in names}
        # The engine blends the twenty IFAs in slot order, even for shared jaw and lip bones.
        for pose, weight in zip(poses, (min(weight, 2.0) for weight in weights for _ in range(2))):
            if weight <= 0.0:
                continue
            for name, target in pose.items():
                current[name] = _blend_pose(*current[name], *target, weight)

        for name in names:
            location, rotation = current[name]
            values = samples[name]
            if values and rotation.dot(values[-1][1]) < 0.0:
                rotation.negate()
            values.append((location, rotation))

    groups = get_action_groups(action)
    curves = get_action_fcurves(action)
    for name, values in samples.items():
        group = groups.new(name)
        bone = armature.pose.bones[name]
        for property_name, transforms in zip(("location", "rotation_quaternion"), zip(*values)):
            path = bone.path_from_id(property_name)
            for component, components in enumerate(zip(*transforms)):
                curve = curves.new(path, index=component)
                curve.group = group
                points = curve.keyframe_points
                points.add(len(frames))
                points.foreach_set("co", [coordinate for pair in zip(frames, components) for coordinate in pair])
                for point in points:
                    point.interpolation = 'LINEAR'
                curve.update()

    return names


class ImportMFB(Operator, ImportHelper):
    """Import MFB with IFAs"""

    bl_idname = "import_scene.yakuza_mfb"
    bl_label = "Import Yakuza 5 Lip Sync"
    bl_options = {'UNDO', 'PRESET'}

    filename_ext = ".mfb"
    filter_glob: StringProperty(default="*.mfb", options={'HIDDEN'})
    ifa_source: StringProperty(
        name="IFA Source",
        description="The target character's mesh.par or the folder containing 50.ifa through 69.ifa",
        subtype='FILE_PATH',
    )
    fit_timeline: BoolProperty(
        name="Fit Playback Range",
        description="Fit the scene playback range to the imported action, including its lead-in",
        default=True,
    )

    @classmethod
    def poll(cls, context):
        if context.mode not in {'OBJECT', 'POSE'} or _target_armature(context) is None:
            cls.poll_message_set("Select a character armature or one of its skinned meshes.")
            return False
        return True

    def draw(self, context):
        self.layout.use_property_split = True
        self.layout.use_property_decorate = False
        self.layout.prop(self, "ifa_source")
        self.layout.prop(self, "fit_timeline")

    def execute(self, context):
        armature = _target_armature(context)
        path = Path(bpy.path.abspath(self.filepath))
        scene = context.scene
        origin = scene.frame_current
        frame_scale = scene.render.fps / scene.render.fps_base / 30
        try:
            if not self.ifa_source.strip():
                raise ValueError("Select the character's mesh.par or extracted IFA folder.")
            clip = read_mfb(path)
            start = floor(origin + clip.start_frame * frame_scale)
            end = ceil(origin + clip.end_frame * frame_scale)
            limits = scene.bl_rna.properties

            poses = _read_mouth_poses(Path(bpy.path.abspath(self.ifa_source)))
            missing = {bone.name for pose in poses for bone in pose.bone_list if bone.name not in armature.pose.bones}
            bone_props = _armature_bone_props(context, armature)
            converted = _convert_mouth_poses(poses, bone_props)
            if not any(converted):
                raise ValueError("The IFA mouth bones were not found on the selected armature.")
                
        except (OSError, ValueError, IndexError, TypeError, RuntimeError, StructError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}

        action = bpy.data.actions.new(f"{path.stem} Lip Sync")
        try:
            names = _write_action(action, armature, clip, converted, origin, frame_scale)
        except (ValueError, RuntimeError) as error:
            bpy.data.actions.remove(action)
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}

        animation_data = armature.animation_data_create()
        if animation_data.action and animation_data.action.is_editable:
            animation_data.action.use_fake_user = True
        assign_object_action(armature, action)
        for name in names:
            armature.pose.bones[name].rotation_mode = 'QUATERNION'

        if self.fit_timeline:
            scene.frame_start = max(start, limits["frame_start"].hard_min)
            scene.frame_end = max(end, scene.frame_start)
        scene.frame_set(origin)

        if missing:
            self.report({'WARNING'}, f"Imported {path.name}. Bones missing from the armature: {', '.join(sorted(missing))}.")
        else:
            self.report({'INFO'}, f"Imported {path.name} into {action.name}.")
        return {'FINISHED'}


def menu_func_import_mfb(self, context):
    self.layout.operator(ImportMFB.bl_idname, text="Yakuza 5 Lip Sync (.mfb)")
