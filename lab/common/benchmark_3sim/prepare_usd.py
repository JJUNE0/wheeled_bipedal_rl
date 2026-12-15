"""Reuse the existing Flamingo USD without modifying its source archive.

Run with IsaacLab3's Python (requires pxr). This prepares an asset, not an
actuator or DR implementation. USD geometry/CoM are deliberately retained.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

from pxr import Gf, Usd, UsdGeom, UsdPhysics

REPO = Path(__file__).resolve().parents[3]
SOURCE = Path("/home/cocel/Desktop/bjy/cocelo-rl-isaaclab/lab/cocelo/assets/data/Robots/Flamingo/flamingo_light_v03_0_2/assets.zip")
XML = REPO / "assets/flamingo_light_v01_2_2/assets/xml/flamingo_light_v73.xml"
SHOULDERS = ("left_shoulder_joint", "right_shoulder_joint")
WHEELS = ("left_wheel_joint", "right_wheel_joint")
ALIASES = {"FR_caster_link": "FR_cater_link"}


def numbers(value):
    return [float(x) for x in value.split()]


def extract(archive: Path, dest: Path):
    """Keep referenced layers together; reject paths outside the output dir."""
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            target = (dest / member.filename).resolve()
            if not target.is_relative_to(dest.resolve()):
                raise ValueError(f"Unsafe archive member: {member.filename}")
        z.extractall(dest)


def prepare(archive: Path, xml: Path, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    source_hash = hashlib.sha256(archive.read_bytes()).hexdigest()
    extract(archive, output / "source")
    roots = list((output / "source/assets").glob("*merge_joints.usd"))
    if len(roots) != 1:
        raise ValueError(f"Expected one root USD, found {roots}")
    source = Usd.Stage.Open(str(roots[0]))
    if UsdGeom.GetStageMetersPerUnit(source) != 1.0 or UsdGeom.GetStageUpAxis(source) != "Z":
        raise ValueError("Expected meters and Z-up")
    tree = ET.parse(xml)
    ref = {b.attrib["name"]: b for b in tree.findall(".//body")}
    prims = list(source.Traverse())
    bodies = {p.GetName(): p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    joints = {p.GetName(): p for p in prims if p.IsA(UsdPhysics.Joint)}
    if set(bodies) != {ALIASES.get(n, n) for n in ref}:
        raise ValueError("XML/USD body sets differ beyond the known FR alias")
    root = source.GetDefaultPrim()
    if not root:
        raise ValueError("USD has no default prim")
    layer_path = output / "flamingo_light_chn4.usda"
    # Recreate only our generated override layer, retaining all source geometry.
    layer_path.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(layer_path))
    stage.GetRootLayer().subLayerPaths = [str(roots[0].relative_to(output))]
    stage.SetDefaultPrim(stage.GetPrimAtPath(root.GetPath()))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, "Z")
    report = {
        "source_archive": str(archive), "source_sha256": source_hash,
        "xml": str(xml), "xml_sha256": hashlib.sha256(xml.read_bytes()).hexdigest(),
        "output_usd": str(layer_path), "body_aliases": ALIASES,
        "mass_policy": "v73 per-link masses, no payload baked in",
        "inertia_policy": "source principal inertia scaled by new_mass / source_mass",
        "com_policy": "retain USD local CoM and principal axes; body frames differ from XML",
        "geometry_policy": "retain USD meshes, joint frames and collision settings",
        "bodies": [], "loop_joints": [], "disabled_drives": [], "collision_meshes": [],
        "geometry_differences": [],
        "runtime_validation": "NOT RUN: this report validates USD composition only",
    }
    for name, body in ref.items():
        p = bodies[ALIASES.get(name, name)]
        old = UsdPhysics.MassAPI(p)
        m0 = float(old.GetMassAttr().Get())
        m1 = float(body.find("inertial").attrib["mass"])
        inertia = old.GetDiagonalInertiaAttr().Get()
        if m0 <= 0 or min(inertia) <= 0:
            raise ValueError(f"Invalid source inertia/mass: {name}")
        new_inertia = Gf.Vec3f(*(float(v) * m1 / m0 for v in inertia))
        api = UsdPhysics.MassAPI(stage.GetPrimAtPath(p.GetPath()))
        api.CreateMassAttr(m1)
        api.CreateDiagonalInertiaAttr(new_inertia)
        report["bodies"].append({
            "xml_name": name, "usd_path": str(p.GetPath()),
            "source_mass": m0, "prepared_mass": m1,
            "prepared_inertia": list(new_inertia),
            "xml_inertia": numbers(body.find("inertial").attrib["diaginertia"]),
        })
    for name, p in joints.items():
        target = stage.GetPrimAtPath(p.GetPath())
        if name in SHOULDERS:
            api = UsdPhysics.RevoluteJoint(target)
            api.CreateLowerLimitAttr(-math.inf)
            api.CreateUpperLimitAttr(math.inf)
        # PacketPd will supply all motor torque. Passive joints must not retain
        # the archive's position springs either. Do not add drives to loop joints.
        if p.HasAPI(UsdPhysics.DriveAPI, "angular"):
            drive = UsdPhysics.DriveAPI(target, "angular")
            drive.CreateStiffnessAttr(0.0)
            drive.CreateDampingAttr(0.0)
            # Keep an effort budget for external torque control. Newton reads
            # maxForce as joint_effort_limit even with zero drive gains.
            drive.CreateMaxForceAttr(35.0 if name in SHOULDERS else 17.0 if name in WHEELS else 0.0)
            report["disabled_drives"].append(name)
        if name in ("left_lower_joint", "right_lower_joint"):
            j = UsdPhysics.Joint(p)
            report["loop_joints"].append({
                "name": name, "type": p.GetTypeName(),
                "body0": [str(v) for v in j.GetBody0Rel().GetTargets()],
                "body1": [str(v) for v in j.GetBody1Rel().GetTargets()],
                "excluded_from_articulation": j.GetExcludeFromArticulationAttr().Get(),
            })
        xml_joint = next((j for j in tree.findall(".//worldbody//joint") if j.get("name") == name), None)
        if xml_joint is not None:
            parent = next(b for b in ref.values() if xml_joint in list(b))
            if "pos" in parent.attrib:
                a = UsdPhysics.Joint(p).GetLocalPos0Attr().Get()
                b = numbers(parent.attrib["pos"])
                if max(abs(float(v) - w) for v, w in zip(a, b)) > 1e-4:
                    report["geometry_differences"].append({"joint": name, "usd_local_pos0": list(a), "xml_body_pos": b})
    # The original asset authors CollisionAPI on Xforms. Newton ignores these
    # rather than inheriting collision status onto descendant mesh geometry.
    # Deinstance in this layer only, then put the schema on the actual meshes.
    for p in list(stage.Traverse()):
        if p.IsInstance():
            p.SetInstanceable(False)
    for p in list(stage.Traverse()):
        if p.HasAPI(UsdPhysics.CollisionAPI) and not p.IsA(UsdGeom.Gprim):
            meshes = [q for q in Usd.PrimRange(p) if q.IsA(UsdGeom.Mesh)]
            if not meshes:
                raise ValueError(f"Collision group has no meshes: {p.GetPath()}")
            enabled = UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
            approximation = UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get() or "convexHull"
            for mesh in meshes:
                UsdPhysics.CollisionAPI.Apply(mesh).CreateCollisionEnabledAttr(enabled)
                UsdPhysics.MeshCollisionAPI.Apply(mesh).CreateApproximationAttr(approximation)
                report["collision_meshes"].append(str(mesh.GetPath()))
            p.RemoveAPI(UsdPhysics.CollisionAPI)
            if p.HasAPI(UsdPhysics.MeshCollisionAPI):
                p.RemoveAPI(UsdPhysics.MeshCollisionAPI)
    stage.GetRootLayer().Save()
    del stage
    # Reopen from disk: verify composed values, rather than only authored values.
    check = Usd.Stage.Open(str(layer_path))
    for path in report["collision_meshes"]:
        p = check.GetPrimAtPath(path)
        if not p.IsA(UsdGeom.Mesh) or not UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get():
            raise ValueError(f"Collision mesh override failed: {path}")
    if not report["collision_meshes"]:
        raise ValueError("No collision meshes prepared")
    total = 0.0
    for row in report["bodies"]:
        p = check.GetPrimAtPath(row["usd_path"])
        mass = UsdPhysics.MassAPI(p)
        actual = float(mass.GetMassAttr().Get())
        if abs(actual - row["prepared_mass"]) > 1e-6:
            raise ValueError(f"Mass override did not compose: {row}")
        if max(abs(float(a) - b) for a, b in zip(mass.GetDiagonalInertiaAttr().Get(), row["prepared_inertia"])) > 1e-8:
            raise ValueError(f"Inertia override did not compose: {row}")
        total += actual
    for name in SHOULDERS:
        joint = UsdPhysics.RevoluteJoint(check.GetPrimAtPath(joints[name].GetPath()))
        if joint.GetLowerLimitAttr().Get() != -math.inf or joint.GetUpperLimitAttr().Get() != math.inf:
            raise ValueError("Shoulder limits still enabled")
    for name in report["disabled_drives"]:
        drive = UsdPhysics.DriveAPI(check.GetPrimAtPath(joints[name].GetPath()), "angular")
        if any(a.Get() != 0 for a in (drive.GetStiffnessAttr(), drive.GetDampingAttr())):
            raise ValueError(f"Drive still active: {name}")
        expected_effort = 35.0 if name in SHOULDERS else 17.0 if name in WHEELS else 0.0
        if drive.GetMaxForceAttr().Get() != expected_effort:
            raise ValueError(f"Wrong external torque budget: {name}")
    for loop in report["loop_joints"]:
        if not loop["excluded_from_articulation"] or not loop["body0"] or not loop["body1"]:
            raise ValueError("Incomplete loop joint")
        for path in loop["body0"] + loop["body1"]:
            if not check.GetPrimAtPath(path):
                raise ValueError(f"Missing loop body: {path}")
    if len(report["loop_joints"]) != 2:
        raise ValueError("Expected both loop closure joints")
    report["source_total_mass"] = sum(r["source_mass"] for r in report["bodies"])
    report["prepared_total_mass"] = total
    report["identified_total_mass_after_runtime_payload"] = total + 3.5
    report["composition_checks"] = "PASS: per-link mass/inertia, shoulder limits, zero drive gains, external torque budgets, loop body targets"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != source_hash:
        raise ValueError("Source archive changed")
    (output / "asset_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("output_usd", "source_total_mass", "prepared_total_mass", "identified_total_mass_after_runtime_payload", "composition_checks", "runtime_validation")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=SOURCE)
    parser.add_argument("--xml", type=Path, default=XML)
    parser.add_argument("--output", type=Path, default=REPO / "artifacts/benchmark_3sim")
    args = parser.parse_args()
    prepare(args.archive.resolve(), args.xml.resolve(), args.output.resolve())
