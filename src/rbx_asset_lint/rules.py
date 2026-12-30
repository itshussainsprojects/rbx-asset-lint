"""The rules. Each one checks a requirement of the Roblox documentation, which it links to."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, List, Optional, Tuple

from .model import Mesh, Scene

_DOCS = "https://create.roblox.com/docs/art/modeling/"
_GEOMETRY = _DOCS + "specifications#geometry"
_SKINNING = _DOCS + "specifications#rigging-and-skinning"
_ANIMATION = _DOCS + "specifications#animations"
_TEXTURES = _DOCS + "texture-specifications"
_UV = _DOCS + "texture-specifications#uv-mapping"

MAX_INFLUENCES = 4
MAX_TEXTURE_SIZE = 4096
_UV_TOLERANCE = 1e-4
_FLAT = 1e-6  # position welding tolerance for open-edge checks
_PLANE_EPSILON = 32 * math.ulp(1.0)  # relative allowance for floating-point arithmetic
_SINGLE_CHANNEL = re.compile(r"(?:^|[_\-. ])(?:roughness|rgh|metalness|metallic|mtl)$", re.IGNORECASE)
_NORMAL_MAP = re.compile(r"(?:^|[_\-. ])(?:normal(?:[_\-. ]?map)?|nrm)$", re.IGNORECASE)

SEVERITIES = ("error", "warning", "off")


@dataclass
class Settings:
    max_triangles: int = 20_000
    severities: Dict[str, str] = field(default_factory=dict)
    exclude: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class Finding:
    rule: str
    severity: str
    subject: str
    message: str


Check = Callable[[Scene, Settings], Iterator[Tuple[str, str]]]


@dataclass(frozen=True)
class Rule:
    id: str
    name: str
    severity: str
    summary: str
    url: str
    check: Optional[Check] = None


RULES: Dict[str, Rule] = {}


def _rule(id: str, name: str, severity: str, summary: str, url: str) -> Callable[[Check], Check]:
    def register(check: Check) -> Check:
        RULES[id] = Rule(id, name, severity, summary, url, check)
        return check
    return register


RULES["RBX001"] = Rule("RBX001", "unreadable-file", "error", "The file cannot be read.",
                       "https://create.roblox.com/docs/art/modeling/export-requirements")


def _extents(mesh: Mesh) -> List[float]:
    return [max(axis) - min(axis) for axis in zip(*mesh.positions)] if mesh.positions else [0.0]


def _is_flat(mesh: Mesh) -> bool:
    if not mesh.faces:
        return False
    extents = _extents(mesh)
    scale = max(extents)
    if scale == 0:
        return True

    # Test the affine dimension rather than the axis-aligned bounding box.
    # Scale first to avoid squaring the original coordinate magnitudes.
    ox, oy, oz = mesh.positions[0]
    if math.isinf(scale):
        # Finite double-precision coordinates can have an overflowing extent.
        # Subtract after scaling in this case.
        scale = max(abs(c) for position in mesh.positions for c in position)
        if not math.isfinite(scale):
            return min(extents) <= max(extents) * _FLAT
        offsets = [(x / scale - ox / scale, y / scale - oy / scale, z / scale - oz / scale)
                   for x, y, z in mesh.positions]
    else:
        offsets = [((x - ox) / scale, (y - oy) / scale, (z - oz) / scale)
                   for x, y, z in mesh.positions]
    ax, ay, az = max(offsets, key=lambda p: math.hypot(*p))
    length = math.hypot(ax, ay, az)
    ax, ay, az = ax / length, ay / length, az / length

    # Choose the point furthest from that axis to make the normal stable.
    nx, ny, nz = max(((ay * z - az * y, az * x - ax * z, ax * y - ay * x)
                      for x, y, z in offsets), key=lambda p: math.hypot(*p))
    length = math.hypot(nx, ny, nz)
    if length <= _PLANE_EPSILON:
        return True  # coincident or collinear vertices have no volume
    nx, ny, nz = nx / length, ny / length, nz / length

    # A thin but genuinely three-dimensional mesh is not a flat sheet.
    return all(abs(math.fsum((nx * x, ny * y, nz * z))) <= _PLANE_EPSILON
               for x, y, z in offsets)


@_rule("RBX101", "too-many-triangles", "warning", "Studio renders at most 20,000 triangles per mesh.", _GEOMETRY)
def _triangles(scene, settings):
    for mesh in scene.meshes:
        if mesh.triangles > settings.max_triangles:
            yield mesh.name, "%d triangles, the limit is %d" % (mesh.triangles, settings.max_triangles)


@_rule("RBX102", "ngon", "warning", "Faces should be quads or triangles.", _GEOMETRY)
def _ngons(scene, settings):
    for mesh in scene.meshes:
        count = sum(len(face) > 4 for face in mesh.faces)
        if count:
            yield mesh.name, "%d of %d faces have more than 4 sides" % (count, len(mesh.faces))


@_rule("RBX103", "multiple-materials", "error", "A mesh can only have one material.", _TEXTURES)
def _materials(scene, settings):
    for mesh in scene.meshes:
        if mesh.materials > 1:
            yield mesh.name, "uses %d materials, only 1 is allowed" % mesh.materials


@_rule("RBX104", "multiple-uv-sets", "error", "A mesh can only have one UV set.", _UV)
def _uv_sets(scene, settings):
    for mesh in scene.meshes:
        if len(mesh.uv_sets) > 1:
            yield mesh.name, "has %d UV sets, only 1 is allowed" % len(mesh.uv_sets)


@_rule("RBX105", "uv-out-of-range", "warning", "UVs should stay in the 0 to 1 space.", _UV)
def _uv_range(scene, settings):
    low, high = -_UV_TOLERANCE, 1 + _UV_TOLERANCE
    for mesh in scene.meshes:
        uvs = [uv for uv_set in mesh.uv_sets for uv in uv_set]
        count = sum(not (low <= u <= high and low <= v <= high) for u, v in uvs)
        if count:
            yield mesh.name, "%d of %d UV coordinates are outside 0 to 1" % (count, len(uvs))


@_rule("RBX106", "open-edges", "warning", "Geometry should be watertight.", _GEOMETRY)
def _open_edges(scene, settings):
    for mesh in scene.meshes:
        if not mesh.faces or _is_flat(mesh):
            continue
        # Exporters split a vertex wherever its UV or normal changes: compare places, not vertex numbers.
        step = max(_extents(mesh)) * _FLAT
        place = [tuple(round(c / step) for c in position) for position in mesh.positions]
        edges = Counter()
        for face in mesh.faces:
            corners = [place[index] for index in face]
            for a, b in zip(corners, corners[1:] + corners[:1]):
                if a != b:
                    edges[(a, b) if a < b else (b, a)] += 1
        count = sum(uses == 1 for uses in edges.values())
        if count:
            yield mesh.name, "%d open edges, the mesh has holes" % count


@_rule("RBX107", "zero-thickness", "warning", "A mesh must have some volume.", _GEOMETRY)
def _thickness(scene, settings):
    for mesh in scene.meshes:
        if _is_flat(mesh):
            yield mesh.name, "is flat, it must have some thickness"


@_rule("RBX201", "too-many-influences", "error", "A vertex cannot follow more than 4 bones.", _SKINNING)
def _influences(scene, settings):
    for mesh in scene.meshes:
        counts = [sum(weight > 0 for weight in row.values()) for row in mesh.influences]
        over = sum(count > MAX_INFLUENCES for count in counts)
        if over:
            yield mesh.name, "%d vertices follow more than %d bones (up to %d)" % (over, MAX_INFLUENCES, max(counts))


@_rule("RBX202", "root-influence", "warning", "The root bone should not deform vertices.", _SKINNING)
def _root_influence(scene, settings):
    roots = {parent for parent in scene.bones.values() if parent and scene.bones.get(parent) is None}
    for mesh in scene.meshes:
        for root in sorted(roots):
            count = sum(row.get(root, 0) > 0 for row in mesh.influences)
            if count:
                yield mesh.name, "%d vertices follow the root bone %r" % (count, root)


@_rule("RBX301", "multiple-animations", "warning", "A file should hold one animation.", _ANIMATION)
def _animations(scene, settings):
    if len(scene.animations) > 1:
        yield "animations", "%d animations in one file, the documentation allows one" % len(scene.animations)


@_rule("RBX401", "texture-too-large", "warning", "A texture should not exceed 4096 x 4096 pixels.", _TEXTURES)
def _texture_size(scene, settings):
    for image in scene.images:
        if max(image.width, image.height) > MAX_TEXTURE_SIZE:
            yield image.name, "%d x %d pixels, Roblox renders at most %d x %d" % (
                image.width, image.height, MAX_TEXTURE_SIZE, MAX_TEXTURE_SIZE)


@_rule("RBX402", "pbr-map-channels", "warning", "Roughness and metalness maps should be grayscale.", _TEXTURES)
def _pbr_channels(scene, settings):
    for image in scene.images:
        if image.channels > 1 and _SINGLE_CHANNEL.search(image.name):
            yield image.name, "has %d channels, a single grayscale channel is expected" % image.channels


@_rule("RBX403", "normal-map-channels", "warning", "Normal maps should be RGB, not grayscale.", _TEXTURES)
def _normal_channels(scene, settings):
    for image in scene.images:
        if image.channels < 3 and _NORMAL_MAP.search(image.name):
            yield image.name, "has %d channel%s, an RGB normal map is expected" % (
                image.channels, "" if image.channels == 1 else "s")


def severity_of(rule: Rule, settings: Settings) -> str:
    return settings.severities.get(rule.id, rule.severity)


def check(scene: Scene, settings: Settings) -> List[Finding]:
    return [
        Finding(rule.id, severity_of(rule, settings), subject, message)
        for rule in RULES.values()
        if rule.check and severity_of(rule, settings) != "off"
        for subject, message in rule.check(scene, settings)
    ]
