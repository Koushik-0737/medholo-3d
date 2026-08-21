"""
MED-HOLO 3D — Backend
======================
Real FastAPI backend implementing:
  - Image upload & storage
  - Segmentation via Otsu thresholding (classical CV) or a trained PyTorch
    U-Net when unet_weights.pth is present (see train_unet.py)
  - Mask cleanup (mask_postprocessing.clean_mask) to remove speckle noise
    and small false-positive islands before reconstruction
  - REAL 3D reconstruction via scikit-image's marching_cubes algorithm,
    with optional spline interpolation between real slices for smoother
    z-resolution, and optional Laplacian mesh smoothing on the output
  - Real .obj mesh export, served for download and for the Three.js frontend

HOW TO SWAP IN YOUR TRAINED U-NET:
  Train it: python train_unet.py --data-dir ./uploads --weak-supervision
  Then just restart this server — it auto-loads unet_weights.pth if present.

SEGMENTATION vs. HIGHLIGHT — WHAT EACH MODEL IS USED FOR (IMPORTANT):
  Our trained U-Net was trained on FracAtlas bounding-box annotations, so
  it is specifically good at localizing the FRACTURE REGION (a small area),
  not at outlining the FULL bone/hand silhouette. Using it for the full-body
  mask would make the whole 3D reconstruction collapse into a small blob.
  So the two jobs are kept separate, each using the model that's actually
  suited for it:
    - Full-structure mask (used for the main "bone" 3D mesh)  -> Otsu
      thresholding. Otsu is a simple global threshold, but for isolating
      "this whole X-ray region is bone/tissue vs. background" it works
      reliably and gives a correct overall hand/limb silhouette.
    - Fracture highlight mask (used for the red-flagged "highlight" 3D
      mesh, and for the 2D overlay shown on the dashboard) -> the trained
      U-Net. This is exactly the task it was trained for, and is far more
      accurate than the old Sobel-edge heuristic that used to do this job.

HOW THE 3D RECONSTRUCTION WORKS RIGHT NOW (be honest about this in your viva):
  /api/reconstruct builds a volume by extruding/lofting a single 2D
  segmentation mask through a tapered depth profile (like a loft in CAD
  software), then runs REAL marching cubes on that volume. This is a
  legitimate, real algorithm — but it's a single-image approximation, not
  true multi-slice CT reconstruction. /api/reconstruct-volume does true
  multi-slice reconstruction from a real stack of segmented slices, and
  now optionally spline-interpolates extra slices between the real ones
  (mask_postprocessing.interpolate_slices) to reduce the "layered" look
  when the uploaded slice stack is sparse — this interpolation is a
  numerical estimate between real data points, not invented anatomy.
"""

import io
import os
import uuid
from typing import List
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from skimage.filters import threshold_otsu
from skimage import measure
from scipy.ndimage import gaussian_filter

from mask_postprocessing import clean_mask, smooth_mesh, interpolate_slices

# ---------- optional trained U-Net (falls back to Sobel heuristic if unavailable) ----------
# See train_unet.py for how to produce unet_weights.pth. If that file
# doesn't exist, or torch isn't installed, the app runs fine using Otsu
# for the main shape and the Sobel heuristic for highlighting, exactly as
# before — this is a safe, non-breaking upgrade.
UNET_MODEL = None
UNET_DEVICE = None
UNET_WEIGHTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "unet_weights.pth")

try:
    import torch
    from unet_model import UNet

    if os.path.exists(UNET_WEIGHTS_PATH):
        UNET_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        UNET_MODEL = UNet(base_channels=32)
        ckpt = torch.load(UNET_WEIGHTS_PATH, map_location=UNET_DEVICE)
        UNET_MODEL.load_state_dict(ckpt["model_state"] if "model_state" in ckpt else ckpt)
        UNET_MODEL.to(UNET_DEVICE)
        UNET_MODEL.eval()
        print(f"[MED-HOLO 3D] Loaded trained U-Net from {UNET_WEIGHTS_PATH} (device: {UNET_DEVICE}) "
              f"— used for fracture HIGHLIGHTING. Full-structure segmentation still uses Otsu.")
    else:
        print("[MED-HOLO 3D] No unet_weights.pth found — using Sobel heuristic for highlighting. "
              "Run train_unet.py to train a model and enable it automatically.")
except ImportError:
    print("[MED-HOLO 3D] PyTorch not installed — using Sobel heuristic for highlighting. "
          "Install torch and run train_unet.py to enable the trained model.")

app = FastAPI(title="MED-HOLO 3D Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
MESH_DIR = os.path.join(BASE_DIR, "meshes")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(MESH_DIR, exist_ok=True)


# ---------- FULL-STRUCTURE SEGMENTATION (always Otsu — see note at top of file) ----------
def segment_image(img_array: np.ndarray) -> np.ndarray:
    """
    Returns a binary mask (0/255) of the full foreground structure (the
    whole hand/limb silhouette), used to build the main 3D "bone" mesh.

    Always uses Otsu automatic thresholding. We deliberately do NOT use the
    trained U-Net here — it was trained to localize small fracture regions,
    not full-limb outlines, so using it for this job would collapse the 3D
    reconstruction into a small blob instead of a full hand/limb shape.
    The U-Net is used in detect_fracture_highlight() instead, which is the
    task it's actually good at.

    NOTE: this returns the RAW mask. Callers apply clean_mask() afterward
    (see /api/segment and /api/reconstruct-volume) — kept separate so the
    raw vs. cleaned mask can be compared/debugged independently.
    """
    if img_array.ndim == 3:
        gray = np.mean(img_array, axis=2)
    else:
        gray = img_array

    thresh = threshold_otsu(gray)
    mask = (gray > thresh).astype(np.uint8) * 255
    return mask


# ---------- FRACTURE HIGHLIGHTING (trained U-Net if available, else heuristic) ----------
def detect_fracture_highlight_unet(img_array: np.ndarray) -> np.ndarray:
    """
    Runs the trained U-Net (trained on FracAtlas fracture bounding boxes)
    to localize the fracture region directly. Returns a binary mask (0/255),
    same shape as the input image.
    """
    import torch

    if img_array.ndim == 3:
        gray = np.mean(img_array, axis=2)
    else:
        gray = img_array

    h, w = gray.shape
    resized = np.array(Image.fromarray(gray.astype(np.uint8)).resize((256, 256))).astype(np.float32) / 255.0
    tensor = torch.from_numpy(resized).unsqueeze(0).unsqueeze(0).to(UNET_DEVICE)
    with torch.no_grad():
        logits = UNET_MODEL(tensor)
        probs = torch.sigmoid(logits).squeeze().cpu().numpy()
    mask_resized = (probs > 0.5).astype(np.uint8) * 255
    mask = np.array(Image.fromarray(mask_resized).resize((w, h), Image.NEAREST))
    return mask


def detect_irregular_regions(img_array: np.ndarray, bone_mask: np.ndarray) -> np.ndarray:
    """
    Flags regions WITHIN the segmented bone that show unusually sharp local
    intensity discontinuities — texture irregularities that often correspond
    to fracture lines, gaps, or lesions in bone imaging.

    This is the SOBEL HEURISTIC FALLBACK, only used when no trained U-Net
    is available (see detect_fracture_highlight_unet for the preferred,
    trained path). IMPORTANT — BE HONEST ABOUT THIS IN YOUR REPORT/VIVA IF
    THIS PATH IS USED: this is a classical image-processing heuristic
    (Sobel edge detection, restricted to the bone interior, with
    bright-outlier/hardware exclusion). It is NOT a trained,
    clinically-validated fracture detector. It will produce false
    positives (e.g. along some normal bone edges) and can miss real
    fractures that don't present as strong local discontinuities. Treat it
    as a visual indicator of possible structural irregularity, not a
    diagnosis.

    Returns a binary mask (0/255) of the flagged region, same shape as input.
    """
    from skimage.filters import sobel
    from scipy.ndimage import binary_erosion

    gray = img_array.astype(np.float32)
    binary_bone = bone_mask > 127

    # stay well inside the bone — avoids flagging the normal bone/tissue
    # boundary itself, which is a strong edge but not an irregularity
    eroded_bone = binary_erosion(binary_bone, iterations=6)
    if eroded_bone.sum() < 20:
        # bone region too small/thin to meaningfully erode — skip highlighting
        return np.zeros_like(bone_mask, dtype=np.uint8)

    # exclude very bright outlier pixels (surgical hardware/artifacts read
    # far brighter than natural bone and would otherwise dominate the signal)
    hardware_thresh = np.percentile(gray[binary_bone], 97)
    natural_bone = eroded_bone & (gray < hardware_thresh)
    if natural_bone.sum() < 20:
        return np.zeros_like(bone_mask, dtype=np.uint8)

    edges = sobel(gaussian_filter(gray, sigma=1.2))
    internal_edges = edges * natural_bone
    edge_thresh = np.percentile(internal_edges[natural_bone], 85)
    highlight = (internal_edges > edge_thresh) & natural_bone

    return (highlight.astype(np.uint8)) * 255


def get_fracture_highlight(img_array: np.ndarray, bone_mask: np.ndarray) -> tuple:
    """
    Single entry point used by the API routes: returns (highlight_mask, method_str).
    Prefers the trained U-Net; falls back to the Sobel heuristic if no
    trained weights are available.
    """
    if UNET_MODEL is not None:
        highlight = detect_fracture_highlight_unet(img_array)
        # Constrain to inside the segmented structure so highlight never
        # extends past the actual bone/limb silhouette
        highlight = highlight & (bone_mask > 127).astype(np.uint8) * 255 \
            if highlight.dtype == bone_mask.dtype else np.where((bone_mask > 127), highlight, 0).astype(np.uint8)
        return highlight, "trained_unet (FracAtlas fracture localization)"
    else:
        highlight = detect_irregular_regions(img_array, bone_mask)
        return highlight, "sobel_heuristic (not a validated diagnosis)"


# ---------- VOLUME CONSTRUCTION (loft/extrude a 2D mask into a 3D volume) ----------
def build_volume_from_mask(mask: np.ndarray, depth: int = 48) -> np.ndarray:
    """
    Builds a 3D binary volume by extruding the 2D mask through `depth` layers,
    tapering the shape near the front/back using a cosine falloff so the
    final mesh looks like a rounded solid instead of a flat slab.
    This is a real, deterministic geometric operation — not a hallucinated
    shape — but it approximates depth from a single image; it is not a
    substitute for a genuine multi-slice CT volume.
    """
    h, w = mask.shape
    volume = np.zeros((depth, h, w), dtype=np.uint8)
    mask_smooth = gaussian_filter(mask.astype(np.float32), sigma=1.2)
    binary = (mask_smooth > 127)
    for d in range(depth):
        t = d / (depth - 1)  # 0..1
        taper = np.sin(np.pi * t)  # 0 at ends, 1 at middle
        if taper < 0.05:
            continue
        layer = binary.copy()
        volume[d] = (layer * taper * 255).astype(np.uint8)
    return volume


def build_volume_from_slices(masks: list, interpolation_factor: int = 1) -> np.ndarray:
    """
    Stacks a REAL list of 2D masks (multiple slices) into a true volume.

    interpolation_factor > 1 spline-interpolates extra slices between the
    real ones first (mask_postprocessing.interpolate_slices), which
    reduces the "layered"/stair-stepped look along the z-axis when the
    user only uploaded a handful of sparse slices. factor=1 is the exact
    original behavior (no interpolation).
    """
    if interpolation_factor > 1:
        masks = interpolate_slices(masks, factor=interpolation_factor)
    return np.stack(masks, axis=0)


# ---------- MESH EXPORT ----------
def volume_to_obj(volume: np.ndarray, mesh_id: str, smooth: bool = True) -> str:
    """
    Runs REAL marching cubes (skimage.measure.marching_cubes) on the volume
    and writes a real Wavefront .obj file. Returns the file path.

    SMOOTHING: raw volumes (especially the single-image lofted kind) have
    hard voxel edges. We apply a 3D Gaussian blur to the volume first, then
    (when smooth=True) an additional Laplacian smoothing pass directly on
    the extracted mesh vertices (mask_postprocessing.smooth_mesh) — the
    volume blur softens voxel blockiness before surface extraction, the
    mesh-space pass cleans up whatever stair-stepping survives that. Both
    are standard signal-processing operations, not generative/hallucinated
    geometry — they only ever smooth existing detected surface.

    ORIENTATION NOTE: image row index increases downward (row 0 = top of
    the scan), but 3D viewers use the opposite convention (increasing Y =
    up). Without correction, every mesh renders upside-down. We flip the
    row axis here, and reverse face winding + the matching normal
    component to compensate — otherwise the mirrored axis makes surfaces
    render inside-out / incorrectly lit from certain angles.
    """
    if volume.max() == 0:
        raise ValueError("Empty volume — segmentation produced no foreground pixels.")

    smoothed = gaussian_filter(volume.astype(np.float32), sigma=1.4)
    verts, faces, normals, values = measure.marching_cubes(smoothed, level=127)

    if smooth:
        verts = smooth_mesh(verts, faces, iterations=3, lam=0.5)

    row_max = volume.shape[1] - 1  # volume axes are (depth, row, col)

    obj_path = os.path.join(MESH_DIR, f"{mesh_id}.obj")
    with open(obj_path, "w") as f:
        f.write("# MED-HOLO 3D — real marching cubes output\n")
        for v in verts:
            f.write(f"v {v[0]:.4f} {row_max - v[1]:.4f} {v[2]:.4f}\n")
        for n in normals:
            f.write(f"vn {n[0]:.4f} {-n[1]:.4f} {n[2]:.4f}\n")
        for face in faces:
            i0, i1, i2 = face[0]+1, face[1]+1, face[2]+1
            f.write(f"f {i0}//{i0} {i2}//{i2} {i1}//{i1}\n")

    return obj_path, len(verts), len(faces)


def _write_obj_group(f, volume, group_name, row_max, vertex_offset, smooth: bool = True):
    """
    Smooths one volume, runs marching cubes, and writes it as a named
    object group inside an already-open .obj file, offsetting face indices
    so they stay valid across multiple groups sharing one file.
    Returns (new_vertex_offset, n_verts_written) — 0 verts if the volume
    was empty (e.g. no irregularities detected), in which case nothing
    is written for this group.
    """
    if volume.max() == 0:
        return vertex_offset, 0

    smoothed = gaussian_filter(volume.astype(np.float32), sigma=1.4)
    verts, faces, normals, values = measure.marching_cubes(smoothed, level=127)

    if smooth:
        verts = smooth_mesh(verts, faces, iterations=3, lam=0.5)

    f.write(f"o {group_name}\n")
    for v in verts:
        f.write(f"v {v[0]:.4f} {row_max - v[1]:.4f} {v[2]:.4f}\n")
    for n in normals:
        f.write(f"vn {n[0]:.4f} {-n[1]:.4f} {n[2]:.4f}\n")
    for face in faces:
        i0 = face[0] + 1 + vertex_offset
        i1 = face[1] + 1 + vertex_offset
        i2 = face[2] + 1 + vertex_offset
        f.write(f"f {i0}//{i0} {i2}//{i2} {i1}//{i1}\n")

    return vertex_offset + len(verts), len(verts)


def volume_to_obj_with_highlight(bone_volume: np.ndarray, highlight_volume: np.ndarray, mesh_id: str):
    """
    Same real marching-cubes + smoothing pipeline as volume_to_obj(), but
    exports TWO named object groups in one .obj file: "bone" (the full
    segmented structure) and "highlight" (flagged fracture region, see
    get_fracture_highlight() — trained U-Net when available, else a
    heuristic indicator, never a diagnosis). The frontend viewer colors
    these groups differently (teal vs red/orange) so the flagged region
    is visually distinct.
    """
    if bone_volume.max() == 0:
        raise ValueError("Empty volume — segmentation produced no foreground pixels.")

    row_max = bone_volume.shape[1] - 1

    obj_path = os.path.join(MESH_DIR, f"{mesh_id}.obj")
    with open(obj_path, "w") as f:
        f.write("# MED-HOLO 3D — real marching cubes output\n")
        f.write("# 'bone' = full segmented structure (Otsu). 'highlight' =\n")
        f.write("# fracture region (trained U-Net, or heuristic fallback).\n")
        offset, n_bone_verts = _write_obj_group(f, bone_volume, "bone", row_max, 0)
        offset, n_highlight_verts = _write_obj_group(f, highlight_volume, "highlight", row_max, offset)

    return obj_path, n_bone_verts, n_highlight_verts


# ---------- API ----------
@app.post("/api/upload")
async def upload_scan(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename)[1] or ".png"
    file_id = str(uuid.uuid4())
    path = os.path.join(UPLOAD_DIR, f"{file_id}{ext}")
    contents = await file.read()
    with open(path, "wb") as f:
        f.write(contents)
    return {"file_id": file_id, "path": f"/uploads/{file_id}{ext}"}


@app.post("/api/segment")
async def segment(file: UploadFile = File(...)):
    """Segmentation endpoint: full-structure mask always via Otsu (see note
    at top of file for why), fracture highlight via the trained U-Net when
    available, else the Sobel heuristic. Both masks are cleaned up
    (mask_postprocessing.clean_mask) before being returned."""
    contents = await file.read()
    img = Image.open(io.BytesIO(contents)).convert("L").resize((256, 256))
    arr = np.array(img)
    raw_mask = segment_image(arr)
    mask = clean_mask(raw_mask)

    highlight_mask, highlight_method = get_fracture_highlight(arr, mask)

    mask_id = str(uuid.uuid4())
    mask_path = os.path.join(UPLOAD_DIR, f"{mask_id}_mask.png")
    Image.fromarray(mask).save(mask_path)

    highlight_path = os.path.join(UPLOAD_DIR, f"{mask_id}_highlight.png")
    Image.fromarray(highlight_mask).save(highlight_path)

    proc_path = os.path.join(UPLOAD_DIR, f"{mask_id}_proc.png")
    Image.fromarray(arr).save(proc_path)

    foreground_pct = round(float(np.mean(mask > 0)) * 100, 1)
    highlight_pct = round(float(np.mean(highlight_mask > 0)) * 100, 2)

    return {
        "mask_id": mask_id,
        "processed_url": f"/uploads/{mask_id}_proc.png",
        "mask_url": f"/uploads/{mask_id}_mask.png",
        "highlight_url": f"/uploads/{mask_id}_highlight.png",
        "foreground_percent": foreground_pct,
        "highlight_percent": highlight_pct,
        "method": f"otsu_threshold (full structure) + {highlight_method} (highlight) + morphological cleanup"
    }


@app.post("/api/reconstruct")
async def reconstruct(mask_id: str):
    """
    Real 3D reconstruction: loads the full-structure segmentation mask
    produced by /api/segment (Otsu), lofts it into a volume, runs REAL
    marching cubes (with mesh-space Laplacian smoothing), and additionally
    lofts the previously-computed fracture highlight mask (trained U-Net,
    or heuristic fallback — see get_fracture_highlight, NOT a validated
    diagnosis) as a separately-colored mesh group.
    """
    mask_path = os.path.join(UPLOAD_DIR, f"{mask_id}_mask.png")
    proc_path = os.path.join(UPLOAD_DIR, f"{mask_id}_proc.png")
    highlight_path = os.path.join(UPLOAD_DIR, f"{mask_id}_highlight.png")
    if not os.path.exists(mask_path):
        raise HTTPException(status_code=404, detail="Mask not found. Call /api/segment first.")

    mask = np.array(Image.open(mask_path).convert("L"))
    volume = build_volume_from_mask(mask, depth=48)

    highlight_volume = np.zeros_like(volume)
    highlight_pct = 0.0
    if os.path.exists(highlight_path):
        highlight_mask = np.array(Image.open(highlight_path).convert("L"))
        highlight_volume = build_volume_from_mask(highlight_mask, depth=48)
        highlight_pct = round(float(np.mean(highlight_mask > 0)) * 100, 2)
    elif os.path.exists(proc_path):
        # backward-compat path if /api/segment wasn't called with the new
        # highlight-saving logic (older mask_id from before this change)
        proc_img = np.array(Image.open(proc_path).convert("L"))
        highlight_mask, _ = get_fracture_highlight(proc_img, mask)
        highlight_volume = build_volume_from_mask(highlight_mask, depth=48)
        highlight_pct = round(float(np.mean(highlight_mask > 0)) * 100, 2)

    mesh_id = str(uuid.uuid4())
    try:
        obj_path, n_bone_verts, n_highlight_verts = volume_to_obj_with_highlight(
            volume, highlight_volume, mesh_id
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return {
        "mesh_id": mesh_id,
        "obj_url": f"/meshes/{mesh_id}.obj",
        "vertex_count": n_bone_verts + n_highlight_verts,
        "face_count": None,
        "bone_vertex_count": n_bone_verts,
        "highlight_vertex_count": n_highlight_verts,
        "highlight_percent": highlight_pct,
        "method": "marching_cubes (skimage.measure) on lofted single-slice volume, "
                  "mesh-smoothed, full structure from Otsu with fracture highlighting"
    }


@app.post("/api/reconstruct-volume")
async def reconstruct_volume(files: List[UploadFile] = File(...), interpolate: int = 2):
    """
    REAL multi-slice 3D reconstruction. Accepts an ordered stack of 2D scan
    slice images (e.g. sequential CT/MRI slices from one study), segments
    each slice's full structure via Otsu and cleans each mask, stacks the
    genuine per-slice masks into a true volumetric array — optionally
    spline-interpolating `interpolate`x extra slices between the real ones
    to reduce z-axis stair-stepping when the upload is sparse — then runs
    marching cubes (with mesh smoothing) on that volume.

    Unlike /api/reconstruct (which lofts a single 2D mask into an
    approximated volume), this endpoint builds actual depth from real
    slice data — this is true multi-slice reconstruction. Pass
    interpolate=1 to disable interpolation and use only the real slices.
    """
    if len(files) < 2:
        raise HTTPException(
            status_code=400,
            detail="Upload at least 2 ordered slices for real volumetric reconstruction."
        )

    masks = []
    for f in files:
        contents = await f.read()
        img = Image.open(io.BytesIO(contents)).convert("L").resize((256, 256))
        arr = np.array(img)
        raw_mask = segment_image(arr)
        mask = clean_mask(raw_mask)
        masks.append(mask)

    volume = build_volume_from_slices(masks, interpolation_factor=max(1, interpolate))

    mesh_id = str(uuid.uuid4())
    try:
        obj_path, n_verts, n_faces = volume_to_obj(volume, mesh_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return {
        "mesh_id": mesh_id,
        "obj_url": f"/meshes/{mesh_id}.obj",
        "vertex_count": n_verts,
        "face_count": n_faces,
        "slice_count": len(files),
        "method": f"marching_cubes (skimage.measure) on REAL multi-slice volume "
                  f"({'spline-interpolated ' + str(interpolate) + 'x, ' if interpolate > 1 else ''}mesh-smoothed)"
    }


@app.get("/api/health")
async def health():
    return {"status": "ok"}


app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")
app.mount("/meshes", StaticFiles(directory=MESH_DIR), name="meshes")
