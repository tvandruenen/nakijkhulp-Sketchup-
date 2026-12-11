import io
import math
import os
import shutil
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import trimesh
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

# Open-source SketchUp (.skp) parser zonder SketchUp-installatie
try:
    from openskp import SkpFile  # type: ignore
    from openskp.export import glb as openskp_glb  # type: ignore
    from openskp.export import stl as openskp_stl  # type: ignore

    HAS_OPENSKP = True
except BaseException:
    SkpFile = None
    openskp_glb = None
    openskp_stl = None
    HAS_OPENSKP = False

# Optionele pyassimp-ondersteuning (alleen actief als assimp.dll op Windows aanwezig is)
try:
    import pyassimp  # type: ignore

    HAS_PYASSIMP = True
except BaseException:
    pyassimp = None
    HAS_PYASSIMP = False


# ==============================================================================
# Pagina-instellingen & Constanten
# ==============================================================================
st.set_page_config(
    page_title="SketchUp 2026 Nakijkhulp",
    page_icon="📐",
    layout="wide",
    initial_sidebar_state="expanded",
)

UNIT_TO_MM: Dict[str, float] = {
    "Millimeter (mm)": 1.0,
    "Centimeter (cm)": 10.0,
    "Meter (m)": 1000.0,
    "Inch (in)": 25.4,
}

BASE_DIR = Path(__file__).resolve().parent
REF_LIBRARY_DIR = BASE_DIR / "referentie_modellen"
SUPPORTED_REF_EXTS = {".stl", ".obj", ".skp"}

RUBY_BATCH_SCRIPT = """require 'sketchup.rb'

module BatchSTLExport
  KNOWN_SCALE_FIGURES = %w[
    heather sumele henrik niraj ty josh stacey lisanne sophie
    derrick sang susan laura chris bryce nancy steve
    gwen mark matteo miro rachel elena
  ].freeze

  def self.remove_scale_figure(model)
    to_delete = []
    model.entities.each do |ent|
      next unless ent.is_a?(Sketchup::ComponentInstance) || ent.is_a?(Sketchup::Group)
      defn = ent.definition
      dname = (defn.name || "").downcase
      ename = (ent.name || "").downcase
      name_match = KNOWN_SCALE_FIGURES.any? { |n| dname.include?(n) || ename.include?(n) }
      face_me = ent.is_a?(Sketchup::ComponentInstance) &&
                defn.behavior.respond_to?(:always_face_camera?) &&
                defn.behavior.always_face_camera?
      to_delete << ent if name_match || face_me
    end
    model.entities.erase_entities(to_delete) unless to_delete.empty?
  end

  def self.run
    bron_map = UI.select_directory(title: "Kies de map met .skp leerlingbestanden")
    return if bron_map.nil?

    doel_map = File.join(bron_map, "STL_Export")
    Dir.mkdir(doel_map) unless Dir.exist?(doel_map)

    skp_bestanden = Dir.glob(File.join(bron_map, "*.skp"))
    if skp_bestanden.empty?
      UI.messagebox("Geen .skp-bestanden gevonden in:\\n#{bron_map}")
      return
    end

    succes = 0
    mislukt = []

    skp_bestanden.each do |skp_pad|
      naam = File.basename(skp_pad, ".skp")
      stl_pad = File.join(doel_map, "#{naam}.stl")
      begin
        if Sketchup.open_file(skp_pad)
          model = Sketchup.active_model
          remove_scale_figure(model)
          opties = { :units => "mm", :format => "binary", :selectionset_only => false, :swap_yz => false }
          if model.export(stl_pad, opties) || model.export(stl_pad)
            succes += 1
          else
            mislukt << File.basename(skp_pad)
          end
        else
          mislukt << File.basename(skp_pad)
        end
      rescue => e
        mislukt << "#{File.basename(skp_pad)} (#{e.message})"
      end
    end

    melding = "Klaar! #{succes} van de #{skp_bestanden.length} bestanden omgezet naar STL (mm).\\n\\nOpgeslagen in:\\n#{doel_map}"
    melding += "\\n\\nMislukt:\\n- " + mislukt.join("\\n- ") unless mislukt.empty?
    UI.messagebox(melding)
  end
end

BatchSTLExport.run
"""


@dataclass
class MeshStats:
    extents_mm: np.ndarray
    area_mm2: float
    volume_mm3: Optional[float]
    is_watertight: bool
    faces_count: int
    vertices_count: int
    component_count: int
    open_edges_count: int
    degenerate_faces_count: int


@dataclass
class ComparisonResult:
    filename: str
    success: bool
    error_message: str = ""
    match_pct: float = 0.0
    grade: float = 1.0
    chamfer_mean_mm: float = 0.0
    rms_mm: float = 0.0
    hausdorff_95_mm: float = 0.0
    hausdorff_max_mm: float = 0.0
    within_tol_pct: float = 0.0
    is_mirrored: bool = False
    mirror_chamfer_mm: float = 0.0
    ref_stats: Optional[MeshStats] = None
    stu_stats: Optional[MeshStats] = None
    delta_extents_mm: np.ndarray = field(default_factory=lambda: np.zeros(3))
    feedback: List[str] = field(default_factory=list)
    ref_mesh_centered: Optional[trimesh.Trimesh] = None
    stu_mesh_aligned: Optional[trimesh.Trimesh] = None
    stu_mesh_mirrored_aligned: Optional[trimesh.Trimesh] = None
    outlier_points: Optional[np.ndarray] = None
    open_edge_segments: Optional[np.ndarray] = None
    removed_figure_note: str = ""


# ==============================================================================
# 3D Bestanden Inladen (.skp, .stl, .obj)
# ==============================================================================
def _scene_to_mesh(loaded_obj) -> trimesh.Trimesh:
    if isinstance(loaded_obj, trimesh.Scene):
        if len(loaded_obj.geometry) == 0:
            raise ValueError("Het 3D-bestand bevat geen zichtbare geometrie.")
        mesh = loaded_obj.dump(concatenate=True)
    elif isinstance(loaded_obj, trimesh.Trimesh):
        mesh = loaded_obj.copy()
    else:
        raise ValueError("Onbekend 3D-objectformaat in bestand.")

    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0 or len(mesh.vertices) == 0:
        raise ValueError("Het bestand bevat geen vlakken (faces) of hoekpunten (vertices).")
    return mesh


def _load_skp_via_assimp_cli(skp_bytes: bytes, filename: str) -> Optional[trimesh.Trimesh]:
    assimp_exe = shutil.which("assimp")
    if not assimp_exe:
        return None
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = Path(tmpdir) / Path(filename).name
        out_path = Path(tmpdir) / "converted.stl"
        in_path.write_bytes(skp_bytes)
        proc = subprocess.run(
            [assimp_exe, "export", str(in_path), str(out_path)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0:
            loaded = trimesh.load(str(out_path), file_type="stl", process=False)
            return _scene_to_mesh(loaded)
    return None


def _load_skp_via_pyassimp(skp_bytes: bytes, filename: str) -> Optional[trimesh.Trimesh]:
    if not HAS_PYASSIMP or pyassimp is None:
        return None
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = Path(tmpdir) / Path(filename).name
        in_path.write_bytes(skp_bytes)
        try:
            with pyassimp.load(str(in_path)) as scene:
                meshes = []
                for m in scene.meshes:
                    if len(m.vertices) > 0 and len(m.faces) > 0:
                        meshes.append(
                            trimesh.Trimesh(
                                vertices=np.array(m.vertices, dtype=np.float64),
                                faces=np.array(m.faces, dtype=np.int64),
                                process=False,
                            )
                        )
                if meshes:
                    return trimesh.util.concatenate(meshes)
        except Exception:
            return None
    return None


def _load_skp_via_openskp(skp_bytes: bytes, filename: str) -> Optional[trimesh.Trimesh]:
    if not HAS_OPENSKP or SkpFile is None:
        return None
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = Path(tmpdir) / Path(filename).name
        out_glb = Path(tmpdir) / "converted.glb"
        out_stl = Path(tmpdir) / "converted.stl"
        in_path.write_bytes(skp_bytes)
        try:
            skp_obj = SkpFile.open(str(in_path))
            if hasattr(skp_obj, "parse"):
                parsed = skp_obj.parse()
                if parsed is not None:
                    skp_obj = parsed

            # Voorkeur: GLB-export met expliciete metereenheid -> nauwkeurige schaal naar mm
            if openskp_glb is not None:
                try:
                    openskp_glb.export(skp_obj, str(out_glb), units="m")
                    if out_glb.exists() and out_glb.stat().st_size > 0:
                        loaded = trimesh.load(str(out_glb), file_type="glb", process=False)
                        mesh = _scene_to_mesh(loaded)
                        mesh.apply_scale(1000.0)  # meter -> millimeter
                        return mesh
                except Exception:
                    pass

            # Fallback: directe STL-export (SketchUp slaat intern op in inches -> * 25.4 naar mm)
            if openskp_stl is not None:
                scene = skp_obj.build_scene()
                openskp_stl.export(scene, str(out_stl), binary=True)
                if out_stl.exists() and out_stl.stat().st_size > 0:
                    loaded = trimesh.load(str(out_stl), file_type="stl", process=False)
                    mesh = _scene_to_mesh(loaded)
                    mesh.apply_scale(25.4)
                    return mesh
        except Exception:
            return None
    return None


def load_3d_mesh(file_bytes: bytes, filename: str, unit_scale_to_mm: float = 1.0) -> trimesh.Trimesh:
    ext = Path(filename).suffix.lower().lstrip(".")

    if ext == "skp":
        mesh = _load_skp_via_openskp(file_bytes, filename)
        if mesh is None:
            mesh = _load_skp_via_assimp_cli(file_bytes, filename)
        if mesh is None:
            mesh = _load_skp_via_pyassimp(file_bytes, filename)
        if mesh is None:
            raise ValueError(
                f"Kan '{filename}' (SketchUp .skp) niet uitlezen. "
                "Controleer of 'openskp' is geïnstalleerd (pip install openskp), of gebruik het 1-klik "
                "Ruby-script in het tabblad 'SketchUp 2026 -> STL Converter'."
            )
    elif ext in {"stl", "obj", "ply", "off", "glb", "gltf"}:
        try:
            loaded = trimesh.load(
                io.BytesIO(file_bytes),
                file_type=ext,
                process=False,
            )
            mesh = _scene_to_mesh(loaded)
        except Exception as exc:
            raise ValueError(f"Fout bij het lezen van '{filename}': {exc}") from exc
    else:
        raise ValueError(
            f"Bestandstype '.{ext}' wordt niet ondersteund. Upload een .skp, .stl of .obj bestand."
        )

    # Verwijder eventuele NaN/Inf-coördinaten en voeg samenvallende STL-hoekpunten samen
    if not np.all(np.isfinite(mesh.vertices)):
        raise ValueError(f"'{filename}' bevat ongeldige coördinaten (NaN/Inf).")

    mesh.merge_vertices()

    if abs(unit_scale_to_mm - 1.0) > 1e-9:
        mesh.apply_scale(unit_scale_to_mm)

    if mesh.area <= 1e-6:
        raise ValueError(f"'{filename}' heeft geen bruikbaar oppervlak (mogelijk alleen losse lijnen).")

    return mesh


def remove_sketchup_scale_figure(mesh: trimesh.Trimesh) -> Tuple[trimesh.Trimesh, str]:
    """
    Detecteert en verwijdert automatisch het standaard SketchUp-schaalpoppetje
    (zoals de 2D-vrouw/persoon van ca. 1600-1900 mm hoog).
    """
    n_faces = len(mesh.faces)
    if n_faces == 0 or len(mesh.face_adjacency) == 0:
        return mesh, ""

    adj = mesh.face_adjacency
    graph = csr_matrix(
        (np.ones(len(adj), dtype=np.int8), (adj[:, 0], adj[:, 1])),
        shape=(n_faces, n_faces),
    )
    n_comp, labels = connected_components(graph, directed=False, return_labels=True)
    if n_comp <= 1:
        return mesh, ""

    comp_info = []
    for cid in range(n_comp):
        f_idx = np.where(labels == cid)[0]
        v_idx = np.unique(mesh.faces[f_idx])
        pts = mesh.vertices[v_idx]
        bmin = pts.min(axis=0)
        bmax = pts.max(axis=0)
        ext = bmax - bmin
        sorted_ext = np.sort(ext)
        comp_info.append(
            {
                "cid": cid,
                "f_idx": f_idx,
                "bmin": bmin,
                "bmax": bmax,
                "ext": ext,
                "min_ext": float(sorted_ext[0]),
                "mid_ext": float(sorted_ext[1]),
                "max_ext": float(sorted_ext[2]),
            }
        )

    flagged_cids = set()

    # 1. Enkelvoudig plat/dun schaalfiguur (menselijke hoogte ca. 1300-2300 mm, smal < 1100 mm)
    # Zodat grote platen/wanden tot 10.000 x 10.000 mm nooit onterecht worden verwijderd
    for c in comp_info:
        if 1300.0 <= c["max_ext"] <= 2300.0 and c["mid_ext"] <= 1100.0 and c["min_ext"] < 100.0:
            flagged_cids.add(c["cid"])

    # 2. Meervoudige 2D-onderdelen (bijv. losse schoenen, kleding, hoofd, haar)
    # die samen een dunne verticale menselijke uitsnede vormen
    flat_comps = [c for c in comp_info if c["min_ext"] < 25.0 and c["max_ext"] <= 2300.0]
    if len(flat_comps) >= 2:
        visited = set()
        for i, c_start in enumerate(flat_comps):
            if c_start["cid"] in visited:
                continue
            cluster = [c_start]
            visited.add(c_start["cid"])
            changed = True
            while changed:
                changed = False
                c_bmin = np.min([x["bmin"] for x in cluster], axis=0)
                c_bmax = np.max([x["bmax"] for x in cluster], axis=0)
                for cand in flat_comps:
                    if cand["cid"] in visited:
                        continue
                    # Binnen 150 mm van het cluster in 3D
                    gap = np.maximum(0.0, np.maximum(c_bmin - cand["bmax"], cand["bmin"] - c_bmax))
                    if np.linalg.norm(gap) < 150.0:
                        cluster.append(cand)
                        visited.add(cand["cid"])
                        changed = True

            comb_ext = np.sort(
                np.max([x["bmax"] for x in cluster], axis=0) - np.min([x["bmin"] for x in cluster], axis=0)
            )
            if 1300.0 <= float(comb_ext[2]) <= 2300.0 and float(comb_ext[1]) <= 1100.0 and float(comb_ext[0]) < 85.0:
                for x in cluster:
                    flagged_cids.add(x["cid"])

    if not flagged_cids or len(flagged_cids) >= n_comp:
        return mesh, ""

    keep_mask = ~np.isin(labels, list(flagged_cids))
    keep_faces = np.where(keep_mask)[0]
    if len(keep_faces) == 0:
        return mesh, ""

    cleaned = trimesh.Trimesh(
        vertices=mesh.vertices.copy(),
        faces=mesh.faces[keep_faces].copy(),
        process=False,
    )
    cleaned.remove_unreferenced_vertices()
    if cleaned.area <= 1e-6:
        return mesh, ""

    removed_faces = int(n_faces - len(cleaned.faces))
    removed_heights = [c["max_ext"] for c in comp_info if c["cid"] in flagged_cids]
    note = f"SketchUp-poppetje automatisch verwijderd ({removed_faces} vlakken, hoogte ca. {max(removed_heights):.0f} mm)."
    return cleaned, note


# ==============================================================================
# Geometrie-analyse, Centreren, PCA & Trimmed ICP + Spiegelbeeldcontrole
# ==============================================================================
def sample_surface_points(mesh: trimesh.Trimesh, count: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    area_faces = mesh.area_faces
    total_area = float(np.sum(area_faces))
    if total_area <= 1e-9:
        return np.asarray(mesh.vertices, dtype=np.float64)

    probs = area_faces / total_area
    face_indices = rng.choice(len(mesh.faces), size=count, p=probs)
    triangles = mesh.triangles[face_indices]

    # Uniforme barycentrische sampling binnen driehoeken
    r1 = np.sqrt(rng.random((count, 1)))
    r2 = rng.random((count, 1))
    u = 1.0 - r1
    v = r1 * (1.0 - r2)
    w = r1 * r2
    points = u * triangles[:, 0, :] + v * triangles[:, 1, :] + w * triangles[:, 2, :]
    return points


def compute_surface_centroid(mesh: trimesh.Trimesh) -> np.ndarray:
    pts = sample_surface_points(mesh, count=4000, seed=7)
    return np.mean(pts, axis=0)


def compute_pca_frame(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    centered = points - np.mean(points, axis=0)
    cov = np.cov(centered, rowvar=False)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]
    if np.linalg.det(evecs) < 0:
        evecs[:, 2] *= -1.0
    return evals, evecs


def _rotation_matrix_axis(axis: int, angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    if axis == 0:
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    if axis == 1:
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _generate_candidate_rotations(
    evals_ref: np.ndarray,
    evecs_ref: np.ndarray,
    evals_stu: np.ndarray,
    evecs_stu: np.ndarray,
    mirror: bool = False,
) -> List[np.ndarray]:
    # 4 basiscombinaties met det = +1
    sign_combos = [
        np.diag([1.0, 1.0, 1.0]),
        np.diag([1.0, -1.0, -1.0]),
        np.diag([-1.0, 1.0, -1.0]),
        np.diag([-1.0, -1.0, 1.0]),
    ]

    # Extra 90-graden rotaties toevoegen bij (bijna) gelijke eigenwaarden (bijv. vierkante blokken/cilinders)
    extra_rots = [np.eye(3)]
    ratio_01 = evals_ref[0] / max(evals_ref[1], 1e-9)
    ratio_12 = evals_ref[1] / max(evals_ref[2], 1e-9)
    if ratio_01 < 1.35:
        extra_rots.append(_rotation_matrix_axis(2, math.pi / 2.0))
        extra_rots.append(_rotation_matrix_axis(2, -math.pi / 2.0))
    if ratio_12 < 1.35:
        extra_rots.append(_rotation_matrix_axis(0, math.pi / 2.0))
        extra_rots.append(_rotation_matrix_axis(0, -math.pi / 2.0))
    if ratio_01 < 1.35 and ratio_12 < 1.35:
        # Bijv. kubus-achtige symmetrie: ook Y-rotaties testen
        extra_rots.append(_rotation_matrix_axis(1, math.pi / 2.0))
        extra_rots.append(_rotation_matrix_axis(1, -math.pi / 2.0))

    mirror_mat = np.diag([-1.0, 1.0, 1.0]) if mirror else np.eye(3)

    candidates: List[np.ndarray] = []
    for S in sign_combos:
        R_base = evecs_ref @ S @ mirror_mat @ evecs_stu.T
        for R_extra in extra_rots:
            R = evecs_ref @ R_extra @ evecs_ref.T @ R_base
            # Uniek houden
            if not any(np.allclose(R, existing, atol=1e-3) for existing in candidates):
                candidates.append(R)
    return candidates


def _bidirectional_chamfer(pts_a: np.ndarray, tree_a: cKDTree, pts_b: np.ndarray, tree_b: cKDTree) -> float:
    d_ab, _ = tree_b.query(pts_a, workers=-1)
    d_ba, _ = tree_a.query(pts_b, workers=-1)
    return 0.5 * (float(np.mean(d_ab)) + float(np.mean(d_ba)))


def _run_trimmed_icp(
    pts_stu: np.ndarray,
    pts_ref: np.ndarray,
    tree_ref: cKDTree,
    init_R: np.ndarray,
    max_iters: int = 35,
    trim_ratio: float = 0.88,
) -> Tuple[np.ndarray, np.ndarray, float]:
    R_total = init_R.copy()
    t_total = np.zeros(3, dtype=np.float64)
    current = (pts_stu @ R_total.T) + t_total

    prev_err = float("inf")
    for _ in range(max_iters):
        dists, indices = tree_ref.query(current, workers=-1)
        # Trimmed ICP: negeer uitschieters (bijv. losse hulplijnen) tijdens uitlijning
        k = max(20, int(len(dists) * trim_ratio))
        keep_idx = np.argpartition(dists, k - 1)[:k]
        src = current[keep_idx]
        dst = pts_ref[indices[keep_idx]]

        src_mean = np.mean(src, axis=0)
        dst_mean = np.mean(dst, axis=0)
        src_c = src - src_mean
        dst_c = dst - dst_mean

        H = src_c.T @ dst_c
        U, _, Vt = np.linalg.svd(H)
        R_step = Vt.T @ U.T
        if np.linalg.det(R_step) < 0:
            Vt[-1, :] *= -1.0
            R_step = Vt.T @ U.T
        t_step = dst_mean - (R_step @ src_mean)

        current = (current @ R_step.T) + t_step
        R_total = R_step @ R_total
        t_total = (R_step @ t_total) + t_step

        err = float(np.mean(dists[keep_idx]))
        if abs(prev_err - err) < 1e-4:
            break
        prev_err = err

    tree_stu = cKDTree(current)
    final_chamfer = _bidirectional_chamfer(current, tree_stu, pts_ref, tree_ref)
    return R_total, t_total, final_chamfer


def align_student_to_reference(
    ref_centered: trimesh.Trimesh,
    stu_centered: trimesh.Trimesh,
    tolerance_mm: float,
) -> Tuple[trimesh.Trimesh, trimesh.Trimesh, bool, float, float]:
    pts_ref = sample_surface_points(ref_centered, count=2800, seed=101)
    pts_stu = sample_surface_points(stu_centered, count=2800, seed=202)

    evals_ref, evecs_ref = compute_pca_frame(pts_ref)
    evals_stu, evecs_stu = compute_pca_frame(pts_stu)

    tree_ref = cKDTree(pts_ref)
    pts_stu_fast = pts_stu[::4]
    pts_ref_fast = pts_ref[::4]
    tree_ref_fast = cKDTree(pts_ref_fast)

    def _find_best_alignment(mirror_mode: bool) -> Tuple[np.ndarray, np.ndarray, float]:
        candidates = _generate_candidate_rotations(
            evals_ref, evecs_ref, evals_stu, evecs_stu, mirror=mirror_mode
        )
        scored = []
        for R in candidates:
            transformed = pts_stu_fast @ R.T
            tree_t = cKDTree(transformed)
            c_err = _bidirectional_chamfer(transformed, tree_t, pts_ref_fast, tree_ref_fast)
            scored.append((c_err, R))
        scored.sort(key=lambda item: item[0])

        best_R, best_t, best_err = scored[0][1], np.zeros(3), float("inf")
        for _, cand_R in scored[:3]:
            R_icp, t_icp, err_icp = _run_trimmed_icp(pts_stu, pts_ref, tree_ref, cand_R)
            if err_icp < best_err:
                best_err = err_icp
                best_R = R_icp
                best_t = t_icp
        return best_R, best_t, best_err

    R_prop, t_prop, err_prop = _find_best_alignment(mirror_mode=False)
    R_mirr, t_mirr, err_mirr = _find_best_alignment(mirror_mode=True)

    # Alleen als spiegelbeeld significant beter past dan enige echte rotatie is het model gespiegeld
    is_mirrored = (err_mirr < err_prop * 0.70) and ((err_prop - err_mirr) > max(1.0, tolerance_mm * 0.5))

    T_prop = np.eye(4)
    T_prop[:3, :3] = R_prop
    T_prop[:3, 3] = t_prop
    stu_aligned = stu_centered.copy()
    stu_aligned.apply_transform(T_prop)

    T_mirr = np.eye(4)
    T_mirr[:3, :3] = R_mirr
    T_mirr[:3, 3] = t_mirr
    stu_mirr_aligned = stu_centered.copy()
    stu_mirr_aligned.apply_transform(T_mirr)
    stu_mirr_aligned.invert()  # Normals corrigeren na spiegeling

    return stu_aligned, stu_mirr_aligned, is_mirrored, err_prop, err_mirr


def extract_mesh_stats(mesh: trimesh.Trimesh) -> MeshStats:
    extents = np.asarray(mesh.extents, dtype=np.float64)
    area_mm2 = float(mesh.area)
    is_wt = bool(mesh.is_watertight)
    vol_mm3 = float(abs(mesh.volume)) if is_wt else None

    n_faces = len(mesh.faces)
    n_verts = len(mesh.vertices)

    # Verbonden componenten via face_adjacency (snel en betrouwbaar)
    if n_faces > 0 and len(mesh.face_adjacency) > 0:
        adj = mesh.face_adjacency
        graph = csr_matrix(
            (np.ones(len(adj), dtype=np.int8), (adj[:, 0], adj[:, 1])),
            shape=(n_faces, n_faces),
        )
        n_components, _ = connected_components(graph, directed=False, return_labels=True)
    else:
        n_components = 1 if n_faces > 0 else 0

    # Open randen tellen (randen die maar aan 1 driehoek grenzen)
    edges_sorted = np.sort(mesh.edges, axis=1)
    _, edge_counts = np.unique(edges_sorted, axis=0, return_counts=True)
    open_edges_count = int(np.sum(edge_counts == 1))

    degenerate_faces_count = int(np.sum(mesh.area_faces < 1e-6))

    return MeshStats(
        extents_mm=extents,
        area_mm2=area_mm2,
        volume_mm3=vol_mm3,
        is_watertight=is_wt,
        faces_count=n_faces,
        vertices_count=n_verts,
        component_count=int(n_components),
        open_edges_count=open_edges_count,
        degenerate_faces_count=degenerate_faces_count,
    )


def get_open_edge_segments(mesh: trimesh.Trimesh, max_edges: int = 2500) -> Optional[np.ndarray]:
    """Geeft de 3D-lijnsegmenten (start- en eindpunt) van alle open randen / niet-gesloten vlakken terug."""
    if len(mesh.faces) == 0 or len(mesh.edges) == 0:
        return None
    edges_sorted = np.sort(mesh.edges, axis=1)
    unique_edges, edge_counts = np.unique(edges_sorted, axis=0, return_counts=True)
    open_edges = unique_edges[edge_counts == 1]
    if len(open_edges) == 0:
        return None
    if len(open_edges) > max_edges:
        step = max(1, len(open_edges) // max_edges)
        open_edges = open_edges[::step]
    return mesh.vertices[open_edges]


# ==============================================================================
# Vergelijking, Beoordeling & Feedback in helder Nederlands
# ==============================================================================
def compute_grade(match_pct: float, cesuur_pct: float) -> float:
    pct = max(0.0, min(100.0, match_pct))
    if pct >= cesuur_pct:
        grade = 5.5 + 4.5 * ((pct - cesuur_pct) / max(100.0 - cesuur_pct, 1.0))
    else:
        grade = 1.0 + 4.5 * (pct / max(cesuur_pct, 1.0))
    return round(max(1.0, min(10.0, grade)), 1)


def compare_meshes(
    ref_centered: trimesh.Trimesh,
    ref_stats: MeshStats,
    stu_mesh_raw: trimesh.Trimesh,
    filename: str,
    tolerance_mm: float,
    cesuur_pct: float,
    open_penalty_pct: float = 15.0,
) -> ComparisonResult:
    try:
        stu_centroid = compute_surface_centroid(stu_mesh_raw)
        stu_centered = stu_mesh_raw.copy()
        stu_centered.apply_translation(-stu_centroid)

        stu_aligned, stu_mirr_aligned, is_mirrored, _, err_mirr = align_student_to_reference(
            ref_centered, stu_centered, tolerance_mm
        )
        stu_stats = extract_mesh_stats(stu_aligned)

        # Puntenwolken op het oppervlak vergelijken (5000 punten per model)
        pts_ref = sample_surface_points(ref_centered, count=5000, seed=11)
        pts_stu = sample_surface_points(stu_aligned, count=5000, seed=22)

        tree_ref = cKDTree(pts_ref)
        tree_stu = cKDTree(pts_stu)

        d_s2r, _ = tree_ref.query(pts_stu, workers=-1)
        d_r2s, _ = tree_stu.query(pts_ref, workers=-1)

        chamfer_mean = 0.5 * (float(np.mean(d_s2r)) + float(np.mean(d_r2s)))
        rms_mm = math.sqrt(0.5 * (float(np.mean(d_s2r**2)) + float(np.mean(d_r2s**2))))
        hausdorff_95 = max(float(np.percentile(d_s2r, 95)), float(np.percentile(d_r2s, 95)))
        hausdorff_max = max(float(np.max(d_s2r)), float(np.max(d_r2s)))

        within_s2r = float(np.mean(d_s2r <= tolerance_mm))
        within_r2s = float(np.mean(d_r2s <= tolerance_mm))
        within_tol_pct = 100.0 * 0.5 * (within_s2r + within_r2s)

        # Afwijkende punten en open randen opslaan voor weergave in 3D-plot
        outliers = pts_stu[d_s2r > tolerance_mm]
        if len(outliers) > 1200:
            outliers = outliers[:: max(1, len(outliers) // 1200)]
        open_edge_segments = get_open_edge_segments(stu_aligned)

        has_open_faces = stu_stats.open_edges_count > 0

        # Hoofdafmetingen (X, Y, Z na uitlijning)
        delta_ext = stu_stats.extents_mm - ref_stats.extents_mm

        # Deelscores berekenen
        # 1. Vormscore (50%)
        shape_decay = 100.0 * math.exp(-chamfer_mean / max(tolerance_mm * 2.0, 0.5))
        shape_score = 0.65 * within_tol_pct + 0.35 * shape_decay

        # 2. Hoofdafmetingen (25%)
        dim_scores = []
        for idx in range(3):
            ref_d = max(ref_stats.extents_mm[idx], 5.0)
            excess = max(0.0, abs(delta_ext[idx]) - tolerance_mm)
            dim_scores.append(max(0.0, 100.0 - (excess / ref_d) * 180.0))
        dim_score = float(np.mean(dim_scores))

        # 3. Oppervlakte & Volume (15%)
        area_diff_ratio = abs(stu_stats.area_mm2 - ref_stats.area_mm2) / max(ref_stats.area_mm2, 1.0)
        area_score = max(0.0, 100.0 - area_diff_ratio * 150.0)
        if ref_stats.volume_mm3 is not None and stu_stats.volume_mm3 is not None:
            vol_diff_ratio = abs(stu_stats.volume_mm3 - ref_stats.volume_mm3) / max(ref_stats.volume_mm3, 1.0)
            vol_score = max(0.0, 100.0 - vol_diff_ratio * 150.0)
            vol_area_score = 0.5 * area_score + 0.5 * vol_score
        elif has_open_faces or (ref_stats.is_watertight and not stu_stats.is_watertight):
            vol_area_score = 0.5 * area_score
        else:
            vol_area_score = area_score

        # 4. Tekenkwaliteit (10%)
        quality_score = 100.0
        if has_open_faces:
            quality_score -= min(70.0, 45.0 + stu_stats.open_edges_count * 2.5)
        elif ref_stats.is_watertight and not stu_stats.is_watertight:
            quality_score -= 30.0
        if stu_stats.component_count > ref_stats.component_count:
            extra_comp = stu_stats.component_count - ref_stats.component_count
            quality_score -= min(35.0, extra_comp * 15.0)
        face_ratio = stu_stats.faces_count / max(ref_stats.faces_count, 1)
        if face_ratio > 2.5 and (stu_stats.faces_count - ref_stats.faces_count) > 24:
            quality_score -= min(25.0, (face_ratio - 2.0) * 10.0)
        if stu_stats.degenerate_faces_count > 5:
            quality_score -= 10.0
        quality_score = max(0.0, quality_score)

        match_pct = (
            0.50 * shape_score
            + 0.25 * dim_score
            + 0.15 * vol_area_score
            + 0.10 * quality_score
        )
        if is_mirrored:
            match_pct = min(match_pct * 0.75, 75.0)

        # Open vlakken: niet direct volledig afkeuren, maar duidelijk laten meewegen in het cijfer
        if has_open_faces and open_penalty_pct > 0.0:
            match_pct = max(0.0, match_pct - open_penalty_pct)

        match_pct = round(max(0.0, min(100.0, match_pct)), 1)
        grade = compute_grade(match_pct, cesuur_pct)

        # Concrete feedback genereren in leerlinggericht Nederlands
        feedback: List[str] = []

        if has_open_faces:
            if open_penalty_pct > 0.0:
                feedback.append(
                    f"Vlakken niet gesloten (-{open_penalty_pct:.0f}% aftrek in score): Het model heeft "
                    f"{stu_stats.open_edges_count} open randen / ontbrekende vlakken. "
                    f"Alle vlakken moeten volledig gesloten zijn; open randen zijn paars aangegeven in het 3D-model."
                )
            else:
                feedback.append(
                    f"Let op — Vlakken niet gesloten: het model heeft {stu_stats.open_edges_count} open randen. "
                    f"Deze zijn paars gemarkeerd in het 3D-model."
                )
        elif ref_stats.is_watertight and not stu_stats.is_watertight:
            feedback.append(
                "Let op: alle buitenranden sluiten wel aan, maar er zitten interne of dubbele vlakken in het model (geen zuivere solid)."
            )

        if is_mirrored:
            feedback.append(
                f"Let op: je tekening is gespiegeld ten opzichte van het origineel (gespiegeld zou de vorm op {err_mirr:.1f} mm gemiddeld wel aansluiten)."
            )

        # Vorm controle
        if within_tol_pct >= 95.0 and not is_mirrored and not has_open_faces:
            feedback.append(
                f"De basisvorm komt heel goed overeen ({within_tol_pct:.0f}% van het oppervlak valt binnen {tolerance_mm:.1f} mm tolerantie)."
            )
        elif within_tol_pct >= 92.0 and has_open_faces:
            feedback.append(
                f"De vorm en buitenmaten kloppen grotendeels ({within_tol_pct:.0f}%), maar de open vlakken kosten wel punten in het cijfer."
            )
        elif within_tol_pct >= 75.0:
            feedback.append(
                f"De vorm klopt voor {within_tol_pct:.0f}%, met een gemiddelde maatafwijking van {chamfer_mean:.1f} mm (maximale afwijking {hausdorff_95:.1f} mm)."
            )
        else:
            feedback.append(
                f"De vorm wijkt sterk af van het origineel: slechts {within_tol_pct:.0f}% valt binnen {tolerance_mm:.1f} mm (gemiddelde afwijking {chamfer_mean:.1f} mm)."
            )

        # Hoofdafmetingen per as
        as_namen = ["Lengte (X-as)", "Breedte (Y-as)", "Hoogte (Z-as)"]
        for idx, naam in enumerate(as_namen):
            diff = float(delta_ext[idx])
            if abs(diff) > tolerance_mm:
                richting = "te groot" if diff > 0 else "te kort"
                feedback.append(
                    f"De {naam.lower()} is {abs(diff):.1f} mm {richting} ten opzichte van het origineel "
                    f"({stu_stats.extents_mm[idx]:.1f} mm i.p.v. {ref_stats.extents_mm[idx]:.1f} mm)."
                )

        # Volume & Oppervlakte
        if ref_stats.volume_mm3 is not None and stu_stats.volume_mm3 is not None:
            vol_pct_diff = ((stu_stats.volume_mm3 - ref_stats.volume_mm3) / max(ref_stats.volume_mm3, 1.0)) * 100.0
            if abs(vol_pct_diff) > 5.0:
                richting = "groter" if vol_pct_diff > 0 else "kleiner"
                feedback.append(
                    f"Het volume is {abs(vol_pct_diff):.1f}% {richting} dan het origineel "
                    f"({stu_stats.volume_mm3 / 1000.0:.1f} cm³ i.p.v. {ref_stats.volume_mm3 / 1000.0:.1f} cm³)."
                )

        area_pct_diff = ((stu_stats.area_mm2 - ref_stats.area_mm2) / max(ref_stats.area_mm2, 1.0)) * 100.0
        if abs(area_pct_diff) > 6.0:
            richting = "groter" if area_pct_diff > 0 else "kleiner"
            feedback.append(f"Het totale buitenoppervlak is {abs(area_pct_diff):.1f}% {richting} dan het origineel.")

        # Tekenkwaliteit
        if stu_stats.component_count > ref_stats.component_count:
            extra = stu_stats.component_count - ref_stats.component_count
            feedback.append(
                f"Er zitten {extra} losse onderdelen of zwevende vlakjes in de tekening (totaal {stu_stats.component_count} losse delen i.p.v. {ref_stats.component_count})."
            )
        if face_ratio > 2.2 and (stu_stats.faces_count - ref_stats.faces_count) > 20:
            feedback.append(
                f"Er zitten veel onnodige hulplijnen, opgedeelde vlakken of dubbele vlakken in de tekening "
                f"({stu_stats.faces_count} vlakken i.p.v. {ref_stats.faces_count} in het origineel)."
            )
        elif stu_stats.faces_count < ref_stats.faces_count * 0.6 and (ref_stats.faces_count - stu_stats.faces_count) > 10:
            feedback.append(
                f"Het model mist details of vlakken ({stu_stats.faces_count} vlakken i.p.v. {ref_stats.faces_count} in het origineel)."
            )

        if not feedback:
            feedback.append("Uitstekend getekend! Alle vlakken zijn gesloten en alle maten en de vorm kloppen netjes.")

        return ComparisonResult(
            filename=filename,
            success=True,
            match_pct=match_pct,
            grade=grade,
            chamfer_mean_mm=round(chamfer_mean, 2),
            rms_mm=round(rms_mm, 2),
            hausdorff_95_mm=round(hausdorff_95, 2),
            hausdorff_max_mm=round(hausdorff_max, 2),
            within_tol_pct=round(within_tol_pct, 1),
            is_mirrored=is_mirrored,
            mirror_chamfer_mm=round(err_mirr, 2),
            ref_stats=ref_stats,
            stu_stats=stu_stats,
            delta_extents_mm=delta_ext,
            feedback=feedback,
            ref_mesh_centered=ref_centered,
            stu_mesh_aligned=stu_aligned,
            stu_mesh_mirrored_aligned=stu_mirr_aligned,
            outlier_points=outliers,
            open_edge_segments=open_edge_segments,
        )
    except Exception as exc:
        return ComparisonResult(
            filename=filename,
            success=False,
            error_message=str(exc),
        )


# ==============================================================================
# Interactieve 3D Visualisatie (Plotly)
# ==============================================================================
def build_3d_overlay_figure(
    ref_mesh: trimesh.Trimesh,
    stu_mesh: trimesh.Trimesh,
    outlier_points: Optional[np.ndarray],
    open_edge_segments: Optional[np.ndarray],
    show_outliers: bool,
    show_open_edges: bool,
    ref_opacity: float,
    stu_opacity: float,
) -> go.Figure:
    fig = go.Figure()

    rx, ry, rz = ref_mesh.vertices.T
    ri, rj, rk = ref_mesh.faces.T
    fig.add_trace(
        go.Mesh3d(
            x=rx,
            y=ry,
            z=rz,
            i=ri,
            j=rj,
            k=rk,
            color="#22c55e",
            opacity=ref_opacity,
            name="Origineel (referentie)",
            showlegend=True,
            flatshading=True,
            hoverinfo="name",
        )
    )

    sx, sy, sz = stu_mesh.vertices.T
    si, sj, sk = stu_mesh.faces.T
    fig.add_trace(
        go.Mesh3d(
            x=sx,
            y=sy,
            z=sz,
            i=si,
            j=sj,
            k=sk,
            color="#ef4444",
            opacity=stu_opacity,
            name="Leerling (uitgelijnd)",
            showlegend=True,
            flatshading=True,
            hoverinfo="name",
        )
    )

    if show_outliers and outlier_points is not None and len(outlier_points) > 0:
        fig.add_trace(
            go.Scatter3d(
                x=outlier_points[:, 0],
                y=outlier_points[:, 1],
                z=outlier_points[:, 2],
                mode="markers",
                marker=dict(size=3, color="#f59e0b", opacity=0.9),
                name="Afwijking > tolerantie",
                showlegend=True,
            )
        )

    if show_open_edges and open_edge_segments is not None and len(open_edge_segments) > 0:
        xs: List[Optional[float]] = []
        ys: List[Optional[float]] = []
        zs: List[Optional[float]] = []
        for p0, p1 in open_edge_segments:
            xs.extend([float(p0[0]), float(p1[0]), None])
            ys.extend([float(p0[1]), float(p1[1]), None])
            zs.extend([float(p0[2]), float(p1[2]), None])
        fig.add_trace(
            go.Scatter3d(
                x=xs,
                y=ys,
                z=zs,
                mode="lines",
                line=dict(color="#d946ef", width=7),
                name=f"Open randen / niet-gesloten vlakken ({len(open_edge_segments)})",
                showlegend=True,
            )
        )

    fig.update_layout(
        height=560,
        margin=dict(l=0, r=0, t=30, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
        scene=dict(
            xaxis_title="X / Lengte (mm)",
            yaxis_title="Y / Breedte (mm)",
            zaxis_title="Z / Hoogte (mm)",
            aspectmode="data",
            bgcolor="#f8fafc",
        ),
    )
    return fig


# ==============================================================================
# Export Hulpfuncties (.csv & .xlsx)
# ==============================================================================
def build_export_dataframe(results: List[ComparisonResult]) -> pd.DataFrame:
    rows = []
    for res in results:
        if not res.success or res.ref_stats is None or res.stu_stats is None:
            rows.append(
                {
                    "Bestandsnaam": res.filename,
                    "Status": f"Fout: {res.error_message}",
                    "Match (%)": None,
                    "Cijfervoorstel": None,
                    "Vorm binnen tolerantie (%)": None,
                    "Gem. afwijking (mm)": None,
                    "Max. 95% afwijking (mm)": None,
                    "Vlakken gesloten": None,
                    "Gespiegeld": None,
                    "Delta Lengte X (mm)": None,
                    "Delta Breedte Y (mm)": None,
                    "Delta Hoogte Z (mm)": None,
                    "Vlakken (leerling / orig)": None,
                    "Losse delen": None,
                    "Feedback": res.error_message,
                }
            )
            continue

        if res.stu_stats.open_edges_count == 0 and res.stu_stats.is_watertight:
            gesloten_label = "Ja"
        elif res.stu_stats.open_edges_count > 0:
            gesloten_label = f"Nee ({res.stu_stats.open_edges_count} open randen)"
        else:
            gesloten_label = "Buitenrand dicht (interne/dubbele vlakken)"

        rows.append(
            {
                "Bestandsnaam": res.filename,
                "Status": "Nagekeken",
                "Match (%)": res.match_pct,
                "Cijfervoorstel": res.grade,
                "Vorm binnen tolerantie (%)": res.within_tol_pct,
                "Gem. afwijking (mm)": res.chamfer_mean_mm,
                "Max. 95% afwijking (mm)": res.hausdorff_95_mm,
                "Vlakken gesloten": gesloten_label,
                "Gespiegeld": "Ja" if res.is_mirrored else "Nee",
                "Delta Lengte X (mm)": round(float(res.delta_extents_mm[0]), 1),
                "Delta Breedte Y (mm)": round(float(res.delta_extents_mm[1]), 1),
                "Delta Hoogte Z (mm)": round(float(res.delta_extents_mm[2]), 1),
                "Vlakken (leerling / orig)": f"{res.stu_stats.faces_count} / {res.ref_stats.faces_count}",
                "Losse delen": res.stu_stats.component_count,
                "Feedback": " | ".join(res.feedback),
            }
        )
    return pd.DataFrame(rows)


def dataframe_to_excel_bytes(df: pd.DataFrame) -> bytes:
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Nakijkresultaten")
        ws = writer.sheets["Nakijkresultaten"]
        for col in ws.columns:
            max_len = max(len(str(cell.value or "")) for cell in col)
            ws.column_dimensions[col[0].column_letter].width = min(max(max_len + 3, 12), 55)
    return output.getvalue()


# ==============================================================================
# Streamlit User Interface
# ==============================================================================
def _folder_has_models(folder: Path) -> bool:
    try:
        for item in folder.rglob("*"):
            if item.is_file() and item.suffix.lower() in SUPPORTED_REF_EXTS:
                return True
    except OSError:
        return False
    return False


def _ensure_library_dir() -> None:
    try:
        REF_LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass


def render_library_sidebar() -> Tuple[str, Optional[Path]]:
    _ensure_library_dir()
    st.subheader("📁 Vast referentiemodel")

    has_any_models = REF_LIBRARY_DIR.exists() and _folder_has_models(REF_LIBRARY_DIR)
    if not has_any_models:
        st.caption(
            "Nog geen vaste modellen gevonden in de map `referentie_modellen/`. "
            "Zet daar `.stl`-bestanden (eventueel in mappen en submappen) in om ze hier voor iedereen zichtbaar te maken."
        )
        return "upload", None

    source_mode = st.radio(
        "Bron van origineel model",
        options=["📁 Vaste bibliotheek", "📤 Eigen bestand uploaden"],
        index=0,
        key="ref_source_mode",
    )
    if source_mode != "📁 Vaste bibliotheek":
        return "upload", None

    current_dir = REF_LIBRARY_DIR
    level = 0
    while True:
        subdirs = sorted(
            [p for p in current_dir.iterdir() if p.is_dir() and not p.name.startswith(".") and _folder_has_models(p)],
            key=lambda p: p.name.lower(),
        )
        direct_files = sorted(
            [p for p in current_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_REF_EXTS],
            key=lambda p: p.name.lower(),
        )
        if not subdirs:
            break

        options: List[str] = []
        if direct_files:
            options.append("📄 (Bestanden in deze map)")
        options.extend([f"📂 {d.name}" for d in subdirs])

        label = "Map" if level == 0 else f"Submap {level}"
        choice = st.selectbox(label, options, key=f"lib_folder_lvl_{level}")
        if choice == "📄 (Bestanden in deze map)":
            break
        chosen_folder = choice.removeprefix("📂 ")
        current_dir = current_dir / chosen_folder
        level += 1

    files_in_dir = sorted(
        [p for p in current_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_REF_EXTS],
        key=lambda p: p.name.lower(),
    )
    if not files_in_dir:
        st.warning("Geen geldige 3D-bestanden in deze map.")
        return "library", None

    file_names = [p.name for p in files_in_dir]
    chosen_file_name = st.selectbox("Kies vast referentiemodel", file_names, key="lib_selected_file")
    return "library", current_dir / chosen_file_name


def main() -> None:
    st.title("📐 SketchUp 2026 Nakijkhulp (3D-Vergelijker)")
    st.caption(
        "Automatische controle van simpele 3D-basisvormen (tot 10.000 × 10.000 mm) — "
        "onafhankelijk van positie, draaiing of spiegelbeelden. Alle vlakken moeten volledig gesloten zijn."
    )

    with st.sidebar:
        ref_source_mode, selected_library_path = render_library_sidebar()
        st.divider()
        st.header("⚙️ Instellingen")
        tolerance_mm = st.slider(
            "Maattolerantie (mm)",
            min_value=0.5,
            max_value=100.0,
            value=2.0,
            step=0.5,
            help="Afwijkingen binnen deze grens (standaard 2,0 mm) worden als correct beoordeeld.",
        )
        cesuur_pct = st.slider(
            "Cesuur voor cijfer 5,5 (%)",
            min_value=40,
            max_value=80,
            value=55,
            step=5,
            help="Welk match-percentage levert precies een 5,5 op?",
        )
        open_penalty_pct = st.slider(
            "Aftrek bij niet-gesloten vlakken (%)",
            min_value=0,
            max_value=40,
            value=15,
            step=5,
            help="Extra puntenaftrek als het model open randen of ontbrekende vlakken heeft (telt mee in het cijfer zonder direct volledig af te keuren).",
        )
        st.divider()
        st.subheader("📏 Eenheid bij inlezen")
        ref_unit = st.selectbox("Eenheid origineel bestand", list(UNIT_TO_MM.keys()), index=0)
        stu_unit = st.selectbox("Eenheid leerlingbestanden", list(UNIT_TO_MM.keys()), index=0)

        st.divider()
        st.subheader("🧹 SketchUp-opmaak")
        auto_remove_figure = st.checkbox(
            "Verwijder automatisch SketchUp-poppetje (2D-vrouw/persoon)",
            value=True,
            help="Herken en verwijder automatisch het standaard 2D-schaalpoppetje uit SketchUp-bestanden.",
        )

        st.divider()
        st.subheader("🎨 3D-weergave opties")
        ref_opacity = st.slider("Transparantie origineel (groen)", 0.1, 0.9, 0.35, 0.05)
        stu_opacity = st.slider("Transparantie leerling (rood)", 0.2, 1.0, 0.65, 0.05)
        show_outliers = st.checkbox("Markeer afwijkende punten (oranje)", value=True)
        show_open_edges = st.checkbox("Markeer open vlakken / randen (paars)", value=True)

    tab_nakijken, tab_converter = st.tabs(
        ["📝 Nakijken & 3D-Controle", "🔄 SketchUp 2026 -> STL Converter (1-klik script)"]
    )

    with tab_converter:
        st.subheader("🔄 .skp-bestanden direct in de app omzetten naar .stl (zonder SketchUp)")
        st.caption(
            "U hoeft .skp-bestanden voor het nakijken in tabblad 1 niet per se eerst om te zetten — "
            "maar wilt u losse .stl-bestanden downloaden voor leerlingen of 3D-printing, dan kan dat hier direct."
        )
        if not HAS_OPENSKP:
            st.warning(
                "De Python-library `openskp` is nog niet geïnstalleerd. Voer eenmalig `pip install openskp` uit "
                "(of zet `openskp>=0.1.0` in `requirements.txt`) om `.skp`-bestanden zonder SketchUp om te zetten."
            )
        skp_batch = st.file_uploader(
            "Upload één of meerdere .skp-bestanden om om te zetten naar .stl (mm)",
            type=["skp"],
            accept_multiple_files=True,
            key="skp_converter_uploader",
        )
        if skp_batch:
            if st.button("⚙️ Zet alle geüploade .skp-bestanden om naar .stl (ZIP)", type="primary"):
                zip_buffer = io.BytesIO()
                gelukt = 0
                mislukt = []
                with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
                    for f in skp_batch:
                        try:
                            m = load_3d_mesh(f.getvalue(), f.name, 1.0)
                            if auto_remove_figure:
                                m, _ = remove_sketchup_scale_figure(m)
                            stl_bytes = m.export(file_type="stl")
                            out_name = f"{Path(f.name).stem}.stl"
                            zf.writestr(out_name, stl_bytes)
                            gelukt += 1
                        except Exception as err:
                            mislukt.append(f"{f.name}: {err}")
                if gelukt > 0:
                    st.success(f"{gelukt} van de {len(skp_batch)} bestanden succesvol omgezet naar .stl (in millimeters)!")
                    st.download_button(
                        label="⬇️ Download alle omgezette .stl-bestanden (.zip)",
                        data=zip_buffer.getvalue(),
                        file_name="omgezette_stl_bestanden.zip",
                        mime="application/zip",
                    )
                if mislukt:
                    st.error("Mislukt bij:\n- " + "\n- ".join(mislukt))

        st.divider()
        st.subheader("Backup: Hele map omzetten via SketchUp 2026 zelf (Ruby-script)")
        st.info(
            "Mocht een enkel complex `.skp`-bestand niet via `openskp` lukken, dan kunt u als backup onderstaand "
            "officiële SketchUp Ruby-scriptje gebruiken in SketchUp 2026."
        )
        st.markdown(
            """
            **Stappenplan in SketchUp 2026:**
            1. Open **SketchUp 2026** op Windows (een leeg model is prima).
            2. Ga in het bovenste menu naar **Extensions > Developer > Ruby Console** *(of **Venster > Ruby Console**)*.
            3. Kopieer het script hieronder, plak het in de Ruby Console en druk op **Enter**.
            4. Kies de map met de `.skp`-bestanden. SketchUp maakt automatisch een submap **`STL_Export`** aan met alle `.stl`-bestanden!
            """
        )
        st.code(RUBY_BATCH_SCRIPT, language="ruby")
        st.download_button(
            label="⬇️ Download Ruby-script (batch_skp_naar_stl.rb)",
            data=RUBY_BATCH_SCRIPT.encode("utf-8"),
            file_name="batch_skp_naar_stl.rb",
            mime="text/plain",
        )

    with tab_nakijken:
        st.info(
            "📌 **Belangrijke regel:** Alle vlakken van een tekening moeten volledig **gesloten** zijn (0 open randen). "
            "Open vlakken of gaten worden met **paarse lijnen** in het 3D-model aangegeven en leveren **puntenaftrek** op in het cijfer."
        )

        col_up1, col_up2 = st.columns(2)
        ref_file = None
        with col_up1:
            if ref_source_mode == "library":
                if selected_library_path is not None and selected_library_path.exists():
                    rel_label = selected_library_path.relative_to(REF_LIBRARY_DIR).as_posix()
                    st.markdown("**1. Geselecteerd vast referentiemodel**")
                    st.success(f"📁 `{rel_label}`")
                    st.caption("Kies links in de zijbalk eventueel een andere map, submap of bestand.")
                else:
                    st.warning("Kies links in de zijbalk een geldig referentiemodel.")
            else:
                ref_file = st.file_uploader(
                    "1. Upload het originele (correcte) referentiestand",
                    type=["stl", "obj", "skp"],
                    accept_multiple_files=False,
                    key="ref_uploader",
                )
        with col_up2:
            stu_files = st.file_uploader(
                "2. Upload één of meerdere leerlingbestanden (batch)",
                type=["stl", "obj", "skp"],
                accept_multiple_files=True,
                key="stu_uploader",
            )

        if ref_source_mode == "library":
            if selected_library_path is None or not selected_library_path.exists():
                st.info("Selecteer links in de zijbalk een vast referentiemodel om te beginnen.")
                return
            ref_bytes = selected_library_path.read_bytes()
            ref_name = selected_library_path.relative_to(REF_LIBRARY_DIR).as_posix()
        else:
            if not ref_file:
                st.info("Upload links eerst het correcte referentiemodel om te beginnen.")
                return
            ref_bytes = ref_file.getvalue()
            ref_name = ref_file.name

        # Referentiemodel laden
        ref_figure_note = ""
        try:
            ref_raw = load_3d_mesh(ref_bytes, ref_name, UNIT_TO_MM[ref_unit])
            if auto_remove_figure:
                ref_raw, ref_figure_note = remove_sketchup_scale_figure(ref_raw)
            ref_centroid = compute_surface_centroid(ref_raw)
            ref_centered = ref_raw.copy()
            ref_centered.apply_translation(-ref_centroid)
            ref_stats = extract_mesh_stats(ref_centered)
        except ValueError as err:
            st.error(f"Kon referentiebestand niet laden: {err}")
            return

        if ref_figure_note:
            st.info(f"🧹 Referentiemodel: {ref_figure_note}")

        with st.expander(f"✅ Referentiemodel geladen: {ref_name}", expanded=False):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric(
                "Afmetingen (X × Y × Z)",
                f"{ref_stats.extents_mm[0]:.1f} × {ref_stats.extents_mm[1]:.1f} × {ref_stats.extents_mm[2]:.1f} mm",
            )
            c2.metric("Oppervlakte", f"{ref_stats.area_mm2 / 100.0:.1f} cm²")
            c3.metric(
                "Volume",
                f"{ref_stats.volume_mm3 / 1000.0:.1f} cm³" if ref_stats.volume_mm3 is not None else "Open model",
            )
            c4.metric(
                "Vlakken / Gesloten",
                f"{ref_stats.faces_count} / {'Ja' if ref_stats.open_edges_count == 0 else f'Nee ({ref_stats.open_edges_count} open)'}",
            )
            if max(ref_stats.extents_mm) > 10500.0:
                st.warning(
                    f"Let op: het referentiemodel is {max(ref_stats.extents_mm):.0f} mm groot (groter dan 10.000 mm). "
                    "Controleer eventueel de gekozen eenheid in de zijbalk."
                )
            if ref_stats.open_edges_count > 0:
                st.warning(
                    f"Let op: het referentiemodel zelf heeft {ref_stats.open_edges_count} open randen (niet volledig gesloten)."
                )

        if not stu_files:
            st.info("Upload rechts één of meerdere leerlingbestanden om ze automatisch na te kijken.")
            return

        # Batch-verwerking
        results: List[ComparisonResult] = []
        progress = st.progress(0, text="3D-modellen uitlijnen en vergelijken...")
        total = len(stu_files)

        for idx, stu_file in enumerate(stu_files):
            progress.progress(
                (idx) / total,
                text=f"Bezig met uitlijnen & vergelijken: {stu_file.name} ({idx + 1}/{total})...",
            )
            stu_bytes = stu_file.getvalue()
            try:
                stu_mesh = load_3d_mesh(stu_bytes, stu_file.name, UNIT_TO_MM[stu_unit])
                stu_figure_note = ""
                if auto_remove_figure:
                    stu_mesh, stu_figure_note = remove_sketchup_scale_figure(stu_mesh)
                res = compare_meshes(
                    ref_centered=ref_centered,
                    ref_stats=ref_stats,
                    stu_mesh_raw=stu_mesh,
                    filename=stu_file.name,
                    tolerance_mm=tolerance_mm,
                    cesuur_pct=float(cesuur_pct),
                    open_penalty_pct=float(open_penalty_pct),
                )
                res.removed_figure_note = stu_figure_note
            except ValueError as err:
                res = ComparisonResult(filename=stu_file.name, success=False, error_message=str(err))
            results.append(res)

        progress.empty()

        # Overzichtstabel + Exportknoppen
        st.subheader("📊 Overzicht alle ingeleverde tekeningen")
        df_export = build_export_dataframe(results)
        st.dataframe(
            df_export,
            use_container_width=True,
            hide_index=True,
        )

        exp_col1, exp_col2, _ = st.columns([1, 1, 2])
        with exp_col1:
            csv_bytes = df_export.to_csv(index=False, sep=";").encode("utf-8-sig")
            st.download_button(
                label="⬇️ Download als CSV (Excel NL)",
                data=csv_bytes,
                file_name="nakijkresultaten_sketchup.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with exp_col2:
            xlsx_bytes = dataframe_to_excel_bytes(df_export)
            st.download_button(
                label="⬇️ Download als Excel (.xlsx)",
                data=xlsx_bytes,
                file_name="nakijkresultaten_sketchup.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )

        st.divider()

        # Gedetailleerd rapport + 3D-weergave per leerling
        st.subheader("🔍 Detailrapport & Visuele 3D-Controle per leerling")
        keuze_namen = [
            f"{r.filename} — {r.match_pct:.1f}% (Cijfer {r.grade:.1f})" if r.success else f"{r.filename} — Fout"
            for r in results
        ]
        gekozen_label = st.selectbox("Selecteer een leerlingtekening om te inspecteren:", keuze_namen)
        gekozen_idx = keuze_namen.index(gekozen_label)
        sel = results[gekozen_idx]

        if not sel.success or sel.stu_stats is None or sel.ref_stats is None or sel.stu_mesh_aligned is None:
            st.error(sel.error_message)
            return

        if sel.removed_figure_note:
            st.info(f"🧹 {sel.removed_figure_note}")

        # KPI-kaarten
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Match-percentage", f"{sel.match_pct:.1f}%")
        m2.metric("Cijfervoorstel", f"{sel.grade:.1f}")
        m3.metric("Vorm binnen tolerantie", f"{sel.within_tol_pct:.1f}%")
        m4.metric("Gem. maatafwijking", f"{sel.chamfer_mean_mm:.2f} mm")
        if sel.stu_stats.open_edges_count == 0 and sel.stu_stats.is_watertight:
            closed_kpi = "Ja ✅"
        elif sel.stu_stats.open_edges_count > 0:
            closed_kpi = f"Nee ⚠️ ({sel.stu_stats.open_edges_count} open)"
        else:
            closed_kpi = "Interne vlakken ⚠️"
        m5.metric("Vlakken gesloten", closed_kpi)

        left_col, right_col = st.columns([1.05, 1.35])

        with left_col:
            st.markdown("#### 💬 Feedback voor de leerling")
            for regel in sel.feedback:
                if "Uitstekend" in regel or "heel goed" in regel:
                    st.success(regel)
                elif "gespiegeld" in regel or "sterk af" in regel or "open randen" in regel or "open vlakken" in regel:
                    st.warning(regel)
                else:
                    st.info(regel)

            st.markdown("#### 📐 Maat- en Kwaliteitsvergelijking")
            vergelijk_df = pd.DataFrame(
                [
                    {
                        "Eigenschap": "Lengte X (mm)",
                        "Origineel": f"{sel.ref_stats.extents_mm[0]:.1f}",
                        "Leerling": f"{sel.stu_stats.extents_mm[0]:.1f}",
                        "Verschil": f"{sel.delta_extents_mm[0]:+.1f} mm",
                    },
                    {
                        "Eigenschap": "Breedte Y (mm)",
                        "Origineel": f"{sel.ref_stats.extents_mm[1]:.1f}",
                        "Leerling": f"{sel.stu_stats.extents_mm[1]:.1f}",
                        "Verschil": f"{sel.delta_extents_mm[1]:+.1f} mm",
                    },
                    {
                        "Eigenschap": "Hoogte Z (mm)",
                        "Origineel": f"{sel.ref_stats.extents_mm[2]:.1f}",
                        "Leerling": f"{sel.stu_stats.extents_mm[2]:.1f}",
                        "Verschil": f"{sel.delta_extents_mm[2]:+.1f} mm",
                    },
                    {
                        "Eigenschap": "Oppervlakte (cm²)",
                        "Origineel": f"{sel.ref_stats.area_mm2 / 100.0:.1f}",
                        "Leerling": f"{sel.stu_stats.area_mm2 / 100.0:.1f}",
                        "Verschil": f"{(sel.stu_stats.area_mm2 - sel.ref_stats.area_mm2) / 100.0:+.1f} cm²",
                    },
                    {
                        "Eigenschap": "Volume (cm³)",
                        "Origineel": f"{sel.ref_stats.volume_mm3 / 1000.0:.1f}" if sel.ref_stats.volume_mm3 is not None else "Open",
                        "Leerling": f"{sel.stu_stats.volume_mm3 / 1000.0:.1f}" if sel.stu_stats.volume_mm3 is not None else "Open",
                        "Verschil": (
                            f"{(sel.stu_stats.volume_mm3 - sel.ref_stats.volume_mm3) / 1000.0:+.1f} cm³"
                            if (sel.stu_stats.volume_mm3 is not None and sel.ref_stats.volume_mm3 is not None)
                            else "Niet betrouwbaar (open)"
                        ),
                    },
                    {
                        "Eigenschap": "Vlakken (faces)",
                        "Origineel": str(sel.ref_stats.faces_count),
                        "Leerling": str(sel.stu_stats.faces_count),
                        "Verschil": f"{sel.stu_stats.faces_count - sel.ref_stats.faces_count:+d}",
                    },
                    {
                        "Eigenschap": "Hoekpunten (vertices)",
                        "Origineel": str(sel.ref_stats.vertices_count),
                        "Leerling": str(sel.stu_stats.vertices_count),
                        "Verschil": f"{sel.stu_stats.vertices_count - sel.ref_stats.vertices_count:+d}",
                    },
                    {
                        "Eigenschap": "Losse delen / Open randen",
                        "Origineel": f"{sel.ref_stats.component_count} / {sel.ref_stats.open_edges_count}",
                        "Leerling": f"{sel.stu_stats.component_count} / {sel.stu_stats.open_edges_count}",
                        "Verschil": (
                            f"⚠️ {sel.stu_stats.open_edges_count} open (moet 0 zijn)"
                            if sel.stu_stats.open_edges_count > 0
                            else f"Gesloten ({sel.ref_stats.component_count} / 0)"
                        ),
                    },
                ]
            )
            st.dataframe(vergelijk_df, use_container_width=True, hide_index=True)

        with right_col:
            st.markdown("#### 🧊 Interactieve 3D-Overlap (Groen = Origineel, Rood = Leerling, Paars = Open randen)")
            if sel.stu_stats.open_edges_count > 0:
                st.warning(
                    f"⚠️ Niet-gesloten vlakken gedetecteerd: {sel.stu_stats.open_edges_count} open randen. "
                    "Deze zijn met **paarse lijnen** in het 3D-model aangegeven."
                )
            toon_spiegel_overlay = False
            if sel.is_mirrored and sel.stu_mesh_mirrored_aligned is not None:
                toon_spiegel_overlay = st.checkbox(
                    "Toon tekening gespiegeld over het origineel (om spiegelbeeld te controleren)",
                    value=False,
                )

            weergave_mesh = (
                sel.stu_mesh_mirrored_aligned
                if (toon_spiegel_overlay and sel.stu_mesh_mirrored_aligned is not None)
                else sel.stu_mesh_aligned
            )
            weergave_open_edges = (
                get_open_edge_segments(weergave_mesh)
                if toon_spiegel_overlay
                else sel.open_edge_segments
            )
            fig = build_3d_overlay_figure(
                ref_mesh=ref_centered,
                stu_mesh=weergave_mesh,
                outlier_points=None if toon_spiegel_overlay else sel.outlier_points,
                open_edge_segments=weergave_open_edges,
                show_outliers=show_outliers,
                show_open_edges=show_open_edges,
                ref_opacity=ref_opacity,
                stu_opacity=stu_opacity,
            )
            st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    main()
