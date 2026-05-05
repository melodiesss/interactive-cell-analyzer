#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
HYBRID ANALYZER v47.0 FAST TUNER + EXACT FINAL — saved results unchanged — RNA / MBNL1 CLUSTER + COLOCALIZATION QC TOOL
================================================================================

Kanal mapping:
  chn0 = Hoechst / nucleus
  chn1 = EGFP
  chn2 = RNA clusters
  chn3 = MBNL1 protein

Ana amaç:
  - Her LIF image için manuel nucleus + cytoplasm ROI seçimi
  - RNA ve MBNL1 clusterlarını nucleus/cytoplasm içinde ayrı quantify etmek
  - Pixel-level coloc ve cluster-level coloc hesaplamak
  - Her image için doğrulama overlay PNG kaydetmek
  - Excel çıktısında hem image-level summary hem cluster-level tablo üretmek

Not:
  - Cytoplasm ROI dış sınır olarak çizilir; nucleus otomatik çıkarılır.
  - Threshold tuner Otsu baseline + manuel factor mantığını korur.
================================================================================
"""

import os
import re
import glob
import json
import time
import platform
import subprocess
import warnings
import argparse
import gc
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
np.random.seed(42)  # v40 FASTCONFIRM SAFE MODE: deterministic behavior for any legacy numpy-random calls
import pandas as pd
import cv2
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, LassoSelector, Slider
from matplotlib.patches import Circle
import matplotlib.patheffects as pe
from readlif.reader import LifFile
from skimage import filters, feature, morphology, measure
from scipy import stats
from scipy.spatial import cKDTree


MAX_DISPLAY_BLOBS = 120  # v47: lighter tuner drawing only; saved counts unchanged
MAX_OVERLAY_MARKERS_PER_SET = 120  # v44: faster overlay saving on dense MBNL1 images
MAX_OVERLAY_TEXT_LABELS_PER_SET = 20  # v44: text labels are slow; full IDs remain in CSV/Excel


def _as_blob_array(blobs):
    """Return blobs as an (N, 3) float array. Safe for list, tuple, np.array, or None."""
    if blobs is None:
        return np.empty((0, 3), dtype=float)
    arr = np.asarray(blobs, dtype=float)
    if arr.size == 0:
        return np.empty((0, 3), dtype=float)
    return arr.reshape((-1, 3))


def _blob_count(blobs):
    return int(_as_blob_array(blobs).shape[0])

# ============================================================================
# v40 FASTCONFIRM NOTE
# ============================================================================
# This version intentionally keeps the v36 balanced detection behavior for MBNL1.
# v37 was too conservative for protein puncta/texture-rich MBNL1 staining.
# Therefore, v38 should be used when MBNL1 foci/cluster counts from v36 look
# biologically reasonable, while still retaining the v34+ safety rule:
# tuner preview count == final exact detect_foci() count used for Excel/overlay.
# ============================================================================


# ============================================================================
# CONFIGURATION
# ============================================================================
class Config:
    # These can be set from command line or by folder/file picker at startup.
    LIF_FOLDER    = ""
    OUTPUT_FILE   = "MBNL1_RNA_Cluster_Analysis_v47_FASTTUNER_EXACTFINAL.xlsx"
    EXCEL_WRITE_EVERY_N_SAVES = 10  # v45: full Excel rewrite every N saves; CSV always written
    PROGRESS_FILE = "progress_v47_fasttuner_exactfinal.json"
    OVERLAY_DIR   = "cluster_overlays_v47_FASTTUNER_EXACTFINAL"

    # v44 workflow controls: speed/continuation only; quantification parameters unchanged.
    START_LIF_INDEX = None
    START_IMAGE_INDEX = None
    END_IMAGE_INDEX = None
    START_IMAGE_NAME = None
    GLOBAL_NORM_CACHE_FILE = ""
    RECOMPUTE_GLOBAL_NORM_CACHE = False
    CSV_FIRST_NO_OLD_EXCEL_LOAD = True
    AUTO_RESUME_PROGRESS = True

    # Kanal mapping: Python/readlif 0-index
    CH_HOECHST = 0
    CH_EGFP    = 1
    CH_RNA     = 2
    CH_MBNL1   = 3

    PERCENTILE_LOW  = 2
    PERCENTILE_HIGH = 99.5

    # Cross-LIF comparability
    # "global" uses one percentile reference per channel estimated from all LIF files.
    # This is recommended when different LIF files were acquired with nominally similar settings.
    # "per_image" keeps the old behavior and normalizes every image independently.
    NORMALIZATION_MODE = "global"   # "global" or "per_image"
    GLOBAL_NORM_SAMPLE_IMAGES_PER_LIF = 6
    GLOBAL_NORM_MAX_PIXELS_PER_IMAGE  = 30000
    BACKGROUND_SUBTRACT = True
    BACKGROUND_PERCENTILE = 10

    # Threshold consistency across images/LIFs.
    # False = every image gets tuner. True = first approved factor is reused for following images.
    LOCK_THRESHOLD_FACTOR_AFTER_FIRST_APPROVAL = True


    # v40 FASTCONFIRM SAFE MODE rationale:
    # - v34 was reproducible but too permissive (diffuse/texture counted as foci).
    # - v35 was too strict for this dataset (0 clusters at default 1.8x Otsu).
    # - v38 keeps preview=final exact detection, disables global auto thresholds,
    #   starts at 1.25x Otsu, and uses softer local-background filters.

    # Foci detection
    BLOB_MIN_SIGMA      = 1.2
    BLOB_MAX_SIGMA      = 5.0
    BLOB_NUM_SIGMA      = 6
    MIN_PEAK_INTENSITY  = 0.06

    # Threshold tuner: abs_threshold = Otsu x factor
    SLIDER_MIN_FACTOR     = 0.5
    SLIDER_MAX_FACTOR     = 6.0
    SLIDER_DEFAULT_FACTOR = 1.25

    # v40 FASTCONFIRM SAFE MODE:
    # Do NOT start from dataset-wide auto thresholds. For troubleshooting and
    # reproducible cell-by-cell counting, the tuner starts from ROI-local Otsu
    # and then locks the approved RNA/MBNL1 factors for following cells.
    USE_GLOBAL_AUTO_THRESHOLDS = False
    AUTO_THRESHOLD_METHOD = "otsu_positive"  # "otsu_positive", "yen_positive", "percentile"
    AUTO_THRESHOLD_POSITIVE_FLOOR = 0.01
    AUTO_THRESHOLD_PERCENTILE_RNA = 99.2
    AUTO_THRESHOLD_PERCENTILE_MBNL1 = 99.0
    AUTO_THRESHOLD_MAX_SAMPLE_PIXELS = 2_000_000
    AUTO_THRESHOLD_CLIP_MIN = 0.02
    AUTO_THRESHOLD_CLIP_MAX = 0.95

    # QC saturation should be calculated on raw detector values, not on normalized
    # 0-1 images, otherwise global normalization/clipping creates false saturation flags.
    RAW_SATURATION_LEVEL_FRACTION = 0.995

    # Cluster-level colocalization
    COLOC_DISTANCE_UM = 0.50

    # UI display speed/visibility.
    # Analysis is always done on the full-resolution image; these only affect the GUI preview.
    DISPLAY_MAX_DIM = 950  # v47: lighter GUI display only; quantification unchanged

    # v31 performance:
    # Tuner analyzes only the selected ROI crop, not the whole image.
    TUNER_USE_LOCAL_ROI_CROP = True
    TUNER_CROP_PADDING_PX = 96

    # v40 FASTCONFIRM SAFE MODE:
    # Live tuner display uses the exact same detect_foci() path as final Excel.
    # This is slower than v33, but removes preview/final mismatch.
    TUNER_FAST_PREVIEW = False
    TUNER_PRECOMPUTE_THRESHOLD_FRACTION = 1.00  # ignored in v38 balanced safe mode
    TUNER_SLIDER_DEBOUNCE_SEC = 0.08
    TUNER_SHOW_PROCESSING_TITLE = True

    # v40 FASTCONFIRM SAFE MODE:
    # Disable connected-component quick preview. Tuner counts must equal final
    # Excel/overlay counts for the same threshold.
    TUNER_QUICK_PREVIEW_ON_OPEN = True   # v47: FAST TUNER; ONAYLA still recomputes exact final results
    TUNER_QUICK_PREVIEW_MAX_COMPONENTS = 600
    TUNER_QUICK_PREVIEW_MIN_AREA_PX = 3
    TUNER_QUICK_PREVIEW_MAX_AREA_PX = 500

    # v40 FASTCONFIRM SAFE MODE diagnostics:
    # Re-run exact foci detection on ONAYLA and record whether repeat detection
    # gives the same counts/coordinates. If this fails, the image is flagged.
    DEBUG_RERUN_EXACT_DETECTION_CHECK = False  # v40: keep ONAYLA responsive; exact repeat test was doubling wait time
    DEBUG_PRINT_TUNER_COUNTS = True

    # Excel rewriting is expensive on Windows. Save rows in memory every cell,
    # write fast CSV journal every cell, and rebuild the full Excel workbook
    # every N cells or when EXCEL AÇ / final save is used.
    EXCEL_WRITE_EVERY_N = 999999  # v44: routine Kaydet ve Geç writes CSV journal; full XLSX rebuild is delayed
    CSV_JOURNAL_EVERY_SAVE = True
    ROI_BRUSH_RADIUS_UM = 0.75
    # v27: after manual brush edits, remove disconnected cytoplasm islands
    # that do not touch the selected cell/nucleus. This prevents background
    # patches from being quantified as cytoplasm when correcting ROI by hand.
    CLEAN_MANUAL_ROI_AFTER_BRUSH = True
    # Do not auto-close/clean after erasing; cleanup can accidentally fill erased cuts.
    CLEAN_MANUAL_ROI_AFTER_ERASE = False
    CLEAN_MANUAL_ROI_BEFORE_TUNER = True
    CYTO_CONNECT_TO_NUCLEUS_UM = 1.5
    CYTO_MIN_ISLAND_AREA_UM2 = 0.25
    AUTO_OPEN_TUNER_AFTER_ROI = False  # False: ROI önerildikten sonra önce düzeltme şansı verilir
    DISPLAY_PERCENTILE_LOW = 0.5
    DISPLAY_PERCENTILE_HIGH = 99.8
    DISPLAY_GAMMA = 0.65

    # Image filtering: analyze only Lightning-processed images whose name contains this text.
    # Set to "" to include every image in the LIF files.
    IMAGE_NAME_REQUIRED_SUBSTRING = "_LNG"
    IMAGE_NAME_FILTER_CASE_INSENSITIVE = True

    # Click-to-nucleus speed optimization.
    # Instead of segmenting the whole full-resolution image after a click, analyze only a
    # local crop around the clicked nucleus, then map the ROI back to the full image.
    CLICK_SEGMENT_LOCAL_CROP = True
    CLICK_SEGMENT_CROP_RADIUS_UM = 70.0
    CLICK_SEGMENT_MIN_CROP_RADIUS_PX = 192

    # Overlay
    OVERLAY_DPI = 100  # v44: faster overlay export; quantification is unchanged

    # Semi-automatic expert review workflow
    AUTO_NUC_MIN_AREA_UM2 = 20
    AUTO_NUC_MAX_AREA_UM2 = 800
    AUTO_CELL_MIN_AREA_UM2 = 80
    AUTO_CYTO_DILATION_UM = 3.0
    AUTO_SIGNAL_CHANNEL_FOR_CELL = "EGFP"

    # v15 safe quantification mode:
    # Cytoplasm is intentionally conservative to avoid background expansion.
    # The outline is eroded slightly and filtered by local EGFP support.
    SAFE_QUANTIFICATION_MODE = True
    CYTO_EROSION_PX = 0
    CYTO_EGFP_SUPPORT_FACTOR = 0.12
    CYTO_MAX_TO_NUC_RATIO_FOR_AUTO_SHRINK = 9.0
    CYTO_INCLUDE_PROTRUSIONS = True
    CYTO_PROTRUSION_DILATION_PX = 2
    NUCLEUS_FILL_HOLES = True
    NUCLEUS_DILATION_PX = 1

    # Foci filtering after blob_log. These reduce noise-driven over-counting.
    FOCI_MIN_LOCAL_MEAN_ABOVE_THRESHOLD = 1.08
    FOCI_MIN_AREA_PX = 4
    FOCI_MAX_AREA_PX = 180
    FOCI_DEDUP_DISTANCE_PX = 3.0
    # v35: General local-contrast filter for BOTH RNA and MBNL1.
    # This suppresses low-texture background speckles that pass LoG/Otsu but are
    # not visually plausible clusters.
    FOCI_ENABLE_LOCAL_CONTRAST_FILTER = True
    FOCI_MIN_PEAK_OVER_THRESHOLD = 1.08
    FOCI_MIN_DISK_MEAN_OVER_THRESHOLD = 1.03
    FOCI_MIN_PEAK_TO_RING_RATIO = 1.12
    FOCI_MIN_DISK_TO_RING_CONTRAST = 0.07
    FOCI_RING_INNER_RADIUS_FACTOR = 1.8
    FOCI_RING_OUTER_RADIUS_FACTOR = 3.2
    FOCI_MIN_PROMINENCE_ABS = 0.015
    FOCI_MIN_PROMINENCE_FRACTION_OF_ABS = 0.05


    # v19: MBNL1 is a protein channel and often has diffuse signal.
    # A pure LoG detector can over-count diffuse texture as "foci".
    # These filters keep sharp/local puncta while suppressing broad diffuse signal.
    MBNL1_DIFFUSE_FILTER_ENABLE = True
    MBNL1_MIN_PEAK_OVER_THRESHOLD = 1.18
    MBNL1_MIN_DISK_MEAN_OVER_THRESHOLD = 1.06
    MBNL1_MIN_PEAK_TO_RING_RATIO = 1.18
    MBNL1_MIN_DISK_TO_RING_CONTRAST = 0.10
    MBNL1_RING_INNER_RADIUS_FACTOR = 1.8
    MBNL1_RING_OUTER_RADIUS_FACTOR = 3.2

    # v23: stricter MBNL1 object detection.
    # MBNL1 is also quantified as mean intensity and positive-pixel fraction,
    # but foci count should only represent sharp/punctate enrichment, not diffuse protein.
    MBNL1_STRICT_PUNCTA_MODE = False  # v38: balanced; use diffuse/background filters without zeroing genuine puncta
    MBNL1_ENHANCE_SMOOTH_SIGMA = 0.7
    MBNL1_ENHANCE_BACKGROUND_SIGMA = 3.0
    MBNL1_ENHANCED_THRESHOLD_PERCENTILE = 99.0
    MBNL1_ENHANCED_THRESHOLD_FRACTION_OF_ABS = 0.12
    MBNL1_ENHANCED_MIN_ABS = 0.012
    MBNL1_MIN_ENHANCED_PEAK_OVER_THRESHOLD = 1.35
    MBNL1_MIN_ORIGINAL_PEAK_OVER_ABS_THRESHOLD = 1.35
    MBNL1_MIN_PROMINENCE_ABS = 0.060
    MBNL1_MIN_PROMINENCE_FRACTION_OF_ABS = 0.20
    MBNL1_STRICT_DEDUP_DISTANCE_PX = 4.0

    CLICK_NUCLEUS_SEARCH_RADIUS_UM = 25.0
    BORDER_MARGIN_PX = 5

    # QC / review queue thresholds. Images are saved but marked for review.
    QC_MAX_SATURATED_FRACTION = 0.005
    QC_MIN_CYTO_TO_NUC_AREA_RATIO = 0.15
    QC_MAX_CYTO_TO_NUC_AREA_RATIO = 8.0
    QC_MIN_SIGNAL_P99 = 0.08
    QC_MAX_THRESHOLD_FACTOR_FOR_AUTO_OK = 2.5
    QC_MIN_THRESHOLD_FACTOR_FOR_AUTO_OK = 0.35


# ============================================================================

def get_output_path():
    """Return absolute Excel path next to this script, not dependent on current working directory."""
    try:
        base = os.path.dirname(os.path.abspath(__file__))
    except Exception:
        base = os.getcwd()
    return os.path.abspath(os.path.join(base, Config.OUTPUT_FILE))


def open_file_cross_platform(path):
    """Open a file robustly; on Windows fallback to Explorer selection."""
    path = os.path.abspath(path)
    if not os.path.exists(path):
        return False, f"File not found: {path}"
    try:
        system = platform.system()
        if system == "Windows":
            try:
                os.startfile(path)
            except Exception:
                subprocess.Popen(["explorer", "/select,", path])
        elif system == "Darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
        return True, path
    except Exception as exc:
        return False, str(exc)



# HELPERS
# ============================================================================
def safe_name(s):
    s = re.sub(r"[\\/:*?\"<>|]+", "_", str(s))
    s = re.sub(r"\s+", "_", s)
    return s[:180]


def norm(img, p0=2, p1=99.5):
    img = img.astype(np.float32)
    v0, v1 = np.percentile(img, [p0, p1])
    if v1 <= v0:
        return np.zeros_like(img, dtype=np.float32)
    return np.clip((img - v0) / (v1 - v0 + 1e-8), 0, 1)




def display_channel(img):
    """
    UI-only contrast stretch. Does not affect quantification.
    Makes faint Hoechst/RNA/MBNL1 easier to see when global normalization is used.
    """
    arr = np.asarray(img, dtype=np.float32)
    vals = arr[np.isfinite(arr)]
    if vals.size == 0:
        return np.zeros_like(arr, dtype=np.float32)
    lo, hi = np.percentile(vals, [Config.DISPLAY_PERCENTILE_LOW, Config.DISPLAY_PERCENTILE_HIGH])
    if hi <= lo:
        out = np.clip(arr, 0, 1)
    else:
        out = np.clip((arr - lo) / (hi - lo + 1e-8), 0, 1)
    gamma = max(float(Config.DISPLAY_GAMMA), 1e-6)
    return np.power(out, gamma).astype(np.float32)


def downsample_for_display(img, scale):
    if scale <= 1:
        return img
    return img[::scale, ::scale]


def downsample_mask_for_display(mask, scale):
    """Downsample a boolean mask for display/contour drawing.

    Keeps mask dtype boolean and safely handles None.
    """
    if mask is None:
        return None
    arr = np.asarray(mask)
    if scale <= 1:
        return arr.astype(bool)
    return arr[::scale, ::scale].astype(bool)


def poly_full_to_display(poly, scale):
    if poly is None:
        return None
    return np.asarray(poly, dtype=float) / max(scale, 1)


def normalize_with_reference(img, ref_low, ref_high, background_subtract=True):
    """
    Normalize raw channel using a fixed reference range.
    This preserves comparability across different images/LIF files better than
    normalizing every image independently.
    """
    img = img.astype(np.float32)
    if background_subtract:
        bg = np.percentile(img, Config.BACKGROUND_PERCENTILE)
        img = np.maximum(img - bg, 0)

    if ref_high <= ref_low:
        return np.zeros_like(img, dtype=np.float32)

    return np.clip((img - ref_low) / (ref_high - ref_low + 1e-8), 0, 1)


def poly_to_mask(poly, shape):
    if poly is None or len(poly) < 3:
        return np.zeros(shape, dtype=bool)
    mask = np.zeros(shape, dtype=np.uint8)
    pts = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(mask, [pts], 1)
    return mask.astype(bool)


def mask_to_poly(mask):
    """Convert a binary mask to a display/edit polygon using the largest contour."""
    mask_u8 = mask.astype(np.uint8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    eps = max(1.0, 0.004 * cv2.arcLength(cnt, True))
    approx = cv2.approxPolyDP(cnt, eps, True)
    if approx.shape[0] < 3:
        return None
    return approx[:, 0, :].astype(float)


def _clean_mask(mask, min_area_px):
    mask = morphology.remove_small_objects(mask.astype(bool), min_size=max(8, int(min_area_px)))
    mask = morphology.binary_closing(mask, morphology.disk(2))
    mask = morphology.remove_small_holes(mask, area_threshold=max(16, int(min_area_px // 3)))
    return mask.astype(bool)


def refine_nucleus_mask(n_mask):
    """
    v15: fill dim Hoechst holes and recover the immediate nuclear edge.
    This prevents hollow/partial nucleus ROIs after Otsu thresholding.
    """
    n_mask = np.asarray(n_mask, dtype=bool)
    if not np.any(n_mask):
        return n_mask
    if getattr(Config, "NUCLEUS_FILL_HOLES", True):
        n_mask = morphology.remove_small_holes(n_mask, area_threshold=256)
    dil = int(getattr(Config, "NUCLEUS_DILATION_PX", 1))
    if dil > 0:
        n_mask = morphology.binary_dilation(n_mask, morphology.disk(dil))
    n_mask = morphology.binary_closing(n_mask, morphology.disk(1))
    return n_mask.astype(bool)






def clean_manual_roi_masks(n_mask, c_mask, pixel_size):
    """
    Clean user-edited ROI masks without changing the selected nucleus.

    Main goal for v27:
      - Keep cytoplasm connected to the chosen cell/nucleus.
      - Remove accidentally painted disconnected background islands.
      - Keep thin protrusions if they are connected to the main cytoplasm body.
    """
    if n_mask is None or c_mask is None:
        return n_mask, c_mask

    n_mask = np.asarray(n_mask, dtype=bool)
    c_mask = np.asarray(c_mask, dtype=bool) & ~n_mask

    if not np.any(c_mask):
        return n_mask, c_mask

    min_area_px = max(
        4,
        int(round(float(getattr(Config, "CYTO_MIN_ISLAND_AREA_UM2", 0.25)) / max(pixel_size ** 2, 1e-12)))
    )
    c_mask = morphology.remove_small_objects(c_mask, min_size=min_area_px)

    if not np.any(c_mask):
        return n_mask, c_mask

    # Cytoplasm should belong to the same selected cell. We keep components that
    # touch a slightly dilated nucleus OR the component closest to the nucleus.
    connect_px = max(
        1,
        int(round(float(getattr(Config, "CYTO_CONNECT_TO_NUCLEUS_UM", 1.5)) / max(pixel_size, 1e-9)))
    )
    nuc_contact = morphology.binary_dilation(n_mask, morphology.disk(connect_px))

    lab = measure.label(c_mask, connectivity=2)
    keep = np.zeros_like(c_mask, dtype=bool)
    kept_any = False

    for region in measure.regionprops(lab):
        comp = lab == region.label
        if np.any(comp & nuc_contact):
            keep |= comp
            kept_any = True

    if not kept_any:
        # Fallback: keep the cytoplasm component nearest to the nucleus centroid.
        nuc_coords = np.column_stack(np.nonzero(n_mask))
        if nuc_coords.size > 0:
            nuc_center = nuc_coords.mean(axis=0)
            best_label = None
            best_dist = np.inf
            for region in measure.regionprops(lab):
                cy, cx = region.centroid
                d = (cy - nuc_center[0]) ** 2 + (cx - nuc_center[1]) ** 2
                if d < best_dist:
                    best_dist = d
                    best_label = region.label
            if best_label is not None:
                keep = lab == best_label
        else:
            # Last-resort fallback: largest component.
            regions = measure.regionprops(lab)
            if regions:
                keep = lab == max(regions, key=lambda r: r.area).label

    # Light cleanup only: avoid erasing real protrusions.
    keep = morphology.remove_small_objects(keep, min_size=min_area_px)
    keep = morphology.binary_closing(keep, morphology.disk(1))
    keep = keep & ~n_mask

    return n_mask.astype(bool), keep.astype(bool)


def refine_cytoplasm_mask_safe(cell_mask, n_mask, signal, pixel_size, min_cell_px):
    """
    v15 cytoplasm refinement.

    Principle:
      - Preserve the full cell outline/protrusions for cytoplasmic localization.
      - Avoid obvious background by weak EGFP support and morphology cleanup.
      - Do NOT globally erode by default; erosion caused loss of thin neurite-like extensions.
    """
    cell_mask = np.asarray(cell_mask, dtype=bool) | np.asarray(n_mask, dtype=bool)
    n_mask = np.asarray(n_mask, dtype=bool)
    cyto = cell_mask & ~n_mask
    if not np.any(cyto):
        return cyto, cell_mask, "empty"

    method_bits = []

    if getattr(Config, "SAFE_QUANTIFICATION_MODE", True):
        nuc_area = max(int(np.sum(n_mask)), 1)
        ratio = float(np.sum(cyto)) / nuc_area

        # Only shrink if the cell is extremely large relative to nucleus.
        # This protects against neighbouring-cell leakage but keeps real protrusions.
        if ratio > getattr(Config, "CYTO_MAX_TO_NUC_RATIO_FOR_AUTO_SHRINK", 9.0):
            er = max(1, int(getattr(Config, "CYTO_PROTRUSION_DILATION_PX", 2)))
            shrunk = morphology.binary_erosion(cell_mask, morphology.disk(er))
            if np.sum(shrunk & ~n_mask) > max(8, min_cell_px * 0.05):
                cell_mask = shrunk | n_mask
                cyto = cell_mask & ~n_mask
                method_bits.append(f"extreme_ratio_shrink{er}px")

        # Optional erosion. Default is 0 in v15 because protrusions are biologically important here.
        er = max(0, int(getattr(Config, "CYTO_EROSION_PX", 0)))
        if er > 0:
            eroded_cyto = morphology.binary_erosion(cyto, morphology.disk(er))
            if np.sum(eroded_cyto) > max(8, min_cell_px * 0.05):
                cyto = eroded_cyto
                method_bits.append(f"cyto_erode{er}px")

        # Weak EGFP support: permissive enough to keep thin extensions.
        vals = signal[np.isfinite(signal)]
        if vals.size > 20:
            try:
                base_thr = filters.threshold_otsu(vals)
            except Exception:
                base_thr = np.percentile(vals, 80)
            support_thr = float(base_thr) * float(getattr(Config, "CYTO_EGFP_SUPPORT_FACTOR", 0.12))
            support = signal > support_thr
            support = morphology.binary_dilation(support, morphology.disk(
                max(1, int(getattr(Config, "CYTO_PROTRUSION_DILATION_PX", 2)))
            ))
            refined = cyto & support
            # Keep support-filtered mask only if it does not destroy most protrusions.
            if np.sum(refined) > max(8, np.sum(cyto) * 0.45):
                cyto = refined
                method_bits.append("weak_egfp_support")

    cyto = morphology.remove_small_holes(cyto.astype(bool), area_threshold=200)
    cyto = morphology.remove_small_objects(cyto.astype(bool), min_size=8)
    cyto = morphology.binary_closing(cyto, morphology.disk(1))

    cell_mask = (cyto | n_mask).astype(bool)
    return cyto.astype(bool), cell_mask.astype(bool), "+".join(method_bits) if method_bits else "full_outline"

def image_name_passes_filter(image_name):
    required = getattr(Config, "IMAGE_NAME_REQUIRED_SUBSTRING", "")
    if required is None or str(required) == "":
        return True
    name = str(image_name)
    req = str(required)
    if getattr(Config, "IMAGE_NAME_FILTER_CASE_INSENSITIVE", True):
        return req.lower() in name.lower()
    return req in name


def auto_segment_cell(ch_hoechst, ch_egfp, ch_rna, ch_mbnl, pixel_size, seed_rc=None):
    """
    Fast wrapper around the automatic cell segmentation.

    In click mode, running segmentation on an entire LIF image can make the GUI look
    frozen. For interactive use we segment only a local crop around the clicked nucleus,
    then paste the selected masks back into the full-resolution coordinate system.
    """
    if (
        seed_rc is not None
        and getattr(Config, "CLICK_SEGMENT_LOCAL_CROP", True)
        and ch_hoechst is not None
        and ch_hoechst.ndim == 2
    ):
        h, w = ch_hoechst.shape
        row, col = seed_rc
        crop_radius_px = int(round(getattr(Config, "CLICK_SEGMENT_CROP_RADIUS_UM", 70.0) / max(pixel_size, 1e-12)))
        crop_radius_px = max(crop_radius_px, int(getattr(Config, "CLICK_SEGMENT_MIN_CROP_RADIUS_PX", 192)))

        r0 = max(0, int(round(row)) - crop_radius_px)
        r1 = min(h, int(round(row)) + crop_radius_px + 1)
        c0 = max(0, int(round(col)) - crop_radius_px)
        c1 = min(w, int(round(col)) + crop_radius_px + 1)

        # If the crop is essentially the whole image, fall back to the core function.
        if (r1 - r0) < h * 0.95 or (c1 - c0) < w * 0.95:
            seed_local = (float(row - r0), float(col - c0))
            n_local, c_local, meta = _auto_segment_cell_core(
                ch_hoechst[r0:r1, c0:c1],
                ch_egfp[r0:r1, c0:c1],
                ch_rna[r0:r1, c0:c1],
                ch_mbnl[r0:r1, c0:c1],
                pixel_size,
                seed_rc=seed_local,
            )
            if n_local is None or c_local is None:
                return n_local, c_local, meta

            n_mask = np.zeros_like(ch_hoechst, dtype=bool)
            c_mask = np.zeros_like(ch_hoechst, dtype=bool)
            n_mask[r0:r1, c0:c1] = n_local
            c_mask[r0:r1, c0:c1] = c_local

            meta = dict(meta or {})
            meta.update({
                "AutoROI_Local_Crop": True,
                "AutoROI_Crop_r0": int(r0),
                "AutoROI_Crop_r1": int(r1),
                "AutoROI_Crop_c0": int(c0),
                "AutoROI_Crop_c1": int(c1),
                "AutoROI_Crop_Radius_px": int(crop_radius_px),
            })
            return n_mask, c_mask, meta

    n_mask, c_mask, meta = _auto_segment_cell_core(
        ch_hoechst, ch_egfp, ch_rna, ch_mbnl, pixel_size, seed_rc=seed_rc)
    meta = dict(meta or {})
    meta["AutoROI_Local_Crop"] = False
    return n_mask, c_mask, meta


def _auto_segment_cell_core(ch_hoechst, ch_egfp, ch_rna, ch_mbnl, pixel_size, seed_rc=None):
    """
    Propose one analyzable cell ROI.
    If seed_rc=(row, col) is given, the nucleus closest to the clicked point is prioritized.
    Nucleus is detected from Hoechst. Cell outline is preferably estimated from EGFP;
    if EGFP is not reliable, cytoplasm is approximated by nuclear dilation.
    """
    shape = ch_hoechst.shape
    px_area = max(pixel_size ** 2, 1e-12)
    min_nuc_px = Config.AUTO_NUC_MIN_AREA_UM2 / px_area
    max_nuc_px = Config.AUTO_NUC_MAX_AREA_UM2 / px_area
    min_cell_px = Config.AUTO_CELL_MIN_AREA_UM2 / px_area

    h = cv2.GaussianBlur(ch_hoechst.astype(np.float32), (0, 0), 1.0)
    try:
        t_h = filters.threshold_otsu(h[np.isfinite(h)])
    except Exception:
        t_h = np.percentile(h, 85)

    nuc_all = _clean_mask(h > t_h, min_nuc_px)
    labels = measure.label(nuc_all)
    props = measure.regionprops(labels, intensity_image=ch_egfp)

    candidates = []
    cy, cx = np.array(shape) / 2.0
    if seed_rc is not None:
        seed_r, seed_c = seed_rc
        search_radius_px = Config.CLICK_NUCLEUS_SEARCH_RADIUS_UM / max(pixel_size, 1e-12)
    else:
        seed_r = seed_c = None
        search_radius_px = None

    for pr in props:
        area = pr.area
        if area < min_nuc_px or area > max_nuc_px:
            continue
        minr, minc, maxr, maxc = pr.bbox
        touches_border = (minr <= Config.BORDER_MARGIN_PX or minc <= Config.BORDER_MARGIN_PX or
                          maxr >= shape[0] - Config.BORDER_MARGIN_PX or
                          maxc >= shape[1] - Config.BORDER_MARGIN_PX)
        if touches_border:
            continue
        rr, cc = pr.centroid
        center_score = 1.0 - (np.hypot(rr - cy, cc - cx) / np.hypot(cy, cx))
        intensity_score = float(np.mean(ch_egfp[labels == pr.label])) if np.any(labels == pr.label) else 0.0
        area_score = min(area / max(min_nuc_px, 1), 5.0) / 5.0

        if seed_rc is not None:
            dist_px = float(np.hypot(rr - seed_r, cc - seed_c))
            if dist_px > search_radius_px:
                continue
            # In click mode, proximity to the clicked nucleus dominates.
            click_score = max(0.0, 1.0 - dist_px / max(search_radius_px, 1.0))
            score = 0.75 * click_score + 0.15 * intensity_score + 0.10 * area_score
        else:
            dist_px = np.nan
            score = 0.45 * center_score + 0.35 * intensity_score + 0.20 * area_score

        candidates.append((score, pr.label, pr.area, pr.centroid, dist_px))

    if not candidates:
        return None, None, {
            "AutoROI_Status": "failed",
            "AutoROI_Reason": "No nucleus candidate passed area/border/click filters",
            "AutoROI_N_Candidates": 0,
        }

    candidates.sort(reverse=True, key=lambda x: x[0])
    best_score, best_label, best_area, best_centroid, best_click_dist_px = candidates[0]
    n_mask = refine_nucleus_mask(labels == best_label)

    signal = ch_egfp if Config.AUTO_SIGNAL_CHANNEL_FOR_CELL.upper() == "EGFP" else np.maximum(ch_rna, ch_mbnl)
    try:
        sig_thr = filters.threshold_otsu(signal[np.isfinite(signal)])
    except Exception:
        sig_thr = np.percentile(signal, 80)

    sig_mask = _clean_mask(signal > sig_thr, min_cell_px)
    sig_labels = measure.label(sig_mask)
    overlap_labels, counts = np.unique(sig_labels[n_mask & (sig_labels > 0)], return_counts=True)

    if len(overlap_labels) > 0:
        selected_label = overlap_labels[np.argmax(counts)]
        cell_mask = sig_labels == selected_label
        method = f"{Config.AUTO_SIGNAL_CHANNEL_FOR_CELL}_component"
    else:
        dil_px = max(3, int(round(Config.AUTO_CYTO_DILATION_UM / max(pixel_size, 1e-12))))
        cell_mask = morphology.binary_dilation(n_mask, morphology.disk(dil_px))
        method = "nucleus_dilation_fallback"

    cell_mask = morphology.binary_closing(cell_mask | n_mask, morphology.disk(2))
    cell_mask = morphology.remove_small_holes(cell_mask, area_threshold=max(64, int(min_cell_px // 4)))

    c_mask, cell_mask, safe_refine = refine_cytoplasm_mask_safe(
        cell_mask, n_mask, signal, pixel_size, min_cell_px
    )
    if safe_refine and safe_refine != "none":
        method = f"{method}+safe_{safe_refine}"

    meta = {
        "AutoROI_Status": "ok",
        "AutoROI_Method": method,
        "AutoROI_Score": float(best_score),
        "AutoROI_N_Candidates": int(len(candidates)),
        "AutoROI_Click_Mode": bool(seed_rc is not None),
        "AutoROI_Click_Distance_px": None if np.isnan(best_click_dist_px) else float(best_click_dist_px),
        "AutoROI_Nucleus_Area_um2": float(np.sum(n_mask) * px_area),
        "AutoROI_Cell_Area_um2": float(np.sum(cell_mask) * px_area),
        "AutoROI_Cytoplasm_Area_um2": float(np.sum(c_mask) * px_area),
    }
    return n_mask.astype(bool), c_mask.astype(bool), meta


def compute_review_flags(ch_hoechst, ch_egfp, ch_rna, ch_mbnl, n_mask, c_mask,
                         result=None, raw_channels=None):
    """Return (review_needed, reason_string, qc_dict).

    v18: signal strength is still assessed on normalized analysis images, but
    saturation is assessed on the raw detector images when available. This avoids
    false saturation flags caused by global normalization clipping values to 1.0.
    """
    reasons = []
    roi = n_mask | c_mask
    qc = {}

    if not np.any(n_mask):
        reasons.append("missing nucleus mask")
    if not np.any(c_mask):
        reasons.append("missing cytoplasm mask")

    nuc_area = int(np.sum(n_mask))
    cyto_area = int(np.sum(c_mask))
    qc["QC_Nucleus_px"] = nuc_area
    qc["QC_Cytoplasm_px"] = cyto_area
    qc["QC_Cyto_to_Nuc_area_ratio"] = float(cyto_area / max(nuc_area, 1))

    if qc["QC_Cyto_to_Nuc_area_ratio"] < Config.QC_MIN_CYTO_TO_NUC_AREA_RATIO:
        reasons.append("cytoplasm/nucleus area ratio too low")
    if qc["QC_Cyto_to_Nuc_area_ratio"] > Config.QC_MAX_CYTO_TO_NUC_AREA_RATIO:
        reasons.append("cytoplasm/nucleus area ratio too high")

    border = np.zeros_like(n_mask, dtype=bool)
    m = Config.BORDER_MARGIN_PX
    border[:m, :] = True
    border[-m:, :] = True
    border[:, :m] = True
    border[:, -m:] = True
    if np.any((n_mask | c_mask) & border):
        reasons.append("ROI touches image border")

    norm_channels = [("Hoechst", ch_hoechst), ("EGFP", ch_egfp), ("RNA", ch_rna), ("MBNL1", ch_mbnl)]
    for name, ch in norm_channels:
        vals = ch[roi] if np.any(roi) else ch.ravel()
        qc[f"QC_{name}_p99_norm"] = float(np.percentile(vals, 99)) if vals.size else np.nan
        qc[f"QC_{name}_mean_norm"] = float(np.mean(vals)) if vals.size else np.nan

        # Legacy columns retained, but now explicitly normalized signal QC.
        qc[f"QC_{name}_p99"] = qc[f"QC_{name}_p99_norm"]

        raw = None
        if isinstance(raw_channels, dict):
            raw = raw_channels.get(name)
        if raw is not None:
            rvals = raw[roi] if np.any(roi) else raw.ravel()
            rvals = rvals[np.isfinite(rvals)]
            qc[f"QC_{name}_raw_p99"] = float(np.percentile(rvals, 99)) if rvals.size else np.nan
            qc[f"QC_{name}_raw_max"] = float(np.max(rvals)) if rvals.size else np.nan

            # Detector saturation: infer dtype/max when possible; otherwise use the
            # image max as a conservative fallback and do not over-call saturation.
            raw_max_possible = None
            if np.issubdtype(raw.dtype, np.integer):
                raw_max_possible = float(np.iinfo(raw.dtype).max)
            elif np.nanmax(raw) > 1.5:
                # LIF often arrives as float-converted integer data.
                observed = float(np.nanmax(raw))
                if observed <= 255:
                    raw_max_possible = 255.0
                elif observed <= 4095:
                    raw_max_possible = 4095.0
                elif observed <= 65535:
                    raw_max_possible = 65535.0

            if raw_max_possible is not None and rvals.size:
                sat_level = raw_max_possible * float(Config.RAW_SATURATION_LEVEL_FRACTION)
                sat_frac = float(np.mean(rvals >= sat_level))
            else:
                sat_frac = 0.0
            qc[f"QC_{name}_saturated_fraction"] = sat_frac
        else:
            # Fallback when raw data are unavailable.
            qc[f"QC_{name}_saturated_fraction"] = float(np.mean(vals >= 0.999)) if vals.size else np.nan

        if qc[f"QC_{name}_saturated_fraction"] > Config.QC_MAX_SATURATED_FRACTION:
            reasons.append(f"{name} raw saturation high")

    if qc.get("QC_RNA_p99_norm", 0) < Config.QC_MIN_SIGNAL_P99:
        reasons.append("RNA signal weak")
    if qc.get("QC_MBNL1_p99_norm", 0) < Config.QC_MIN_SIGNAL_P99:
        reasons.append("MBNL1 signal weak")

    if result is not None:
        fac_rna = float(result.get("factor_rna", result.get("factor", np.nan)))
        fac_mbnl = float(result.get("factor_mbnl", result.get("factor", np.nan)))
        qc["QC_Threshold_Factor_RNA"] = fac_rna
        qc["QC_Threshold_Factor_MBNL1"] = fac_mbnl
        qc["QC_Threshold_Factor"] = fac_rna  # legacy column
        if np.isfinite(fac_rna) and (fac_rna > Config.QC_MAX_THRESHOLD_FACTOR_FOR_AUTO_OK or
                                     fac_rna < Config.QC_MIN_THRESHOLD_FACTOR_FOR_AUTO_OK):
            reasons.append("RNA threshold factor outside usual range")
        if np.isfinite(fac_mbnl) and (fac_mbnl > Config.QC_MAX_THRESHOLD_FACTOR_FOR_AUTO_OK or
                                      fac_mbnl < Config.QC_MIN_THRESHOLD_FACTOR_FOR_AUTO_OK):
            reasons.append("MBNL1 threshold factor outside usual range")
        total_foci = (len(result.get("rna_nuc", [])) + len(result.get("rna_cyto", [])) +
                      len(result.get("mbnl_nuc", [])) + len(result.get("mbnl_cyto", [])))
        qc["QC_Total_Foci"] = int(total_foci)
        if total_foci == 0:
            reasons.append("no foci detected")

    return bool(reasons), "; ".join(dict.fromkeys(reasons)), qc


def _split_blobs(blobs, n_mask, c_mask):
    """v45: Split a combined-ROI blob list into nucleus and cytoplasm subsets."""
    nuc_blobs, cyto_blobs = [], []
    for blob in blobs:
        r, c, s = float(blob[0]), float(blob[1]), float(blob[2])
        ri = max(0, min(int(round(r)), n_mask.shape[0] - 1))
        ci = max(0, min(int(round(c)), n_mask.shape[1] - 1))
        if n_mask[ri, ci]:
            nuc_blobs.append(blob)
        elif c_mask[ri, ci]:
            cyto_blobs.append(blob)
    return nuc_blobs, cyto_blobs

def compute_otsu_threshold(channel_norm, roi_mask):
    vals = channel_norm[roi_mask]
    if vals.size < 10:
        return 0.1
    try:
        return float(filters.threshold_otsu(vals))
    except Exception:
        return float(np.percentile(vals, 80))


def detect_foci(channel_norm, roi_mask, abs_threshold, channel_name=""):
    """
    Detect RNA/MBNL1 foci inside an ROI.

    RNA:
      - LoG directly on the normalized channel.

    MBNL1 v23:
      - LoG on a high-pass / local-enrichment image.
      - Original intensity is still used for measurements.
      - This intentionally makes MBNL1 foci count conservative, because diffuse
        protein staining should not be counted as hundreds of puncta.
    Return: list of [row_y, col_x, sigma]
    """
    if not np.any(roi_mask):
        return []

    rows = np.where(np.any(roi_mask, axis=1))[0]
    cols = np.where(np.any(roi_mask, axis=0))[0]
    r0 = max(0, rows[0] - 5)
    r1 = min(channel_norm.shape[0], rows[-1] + 6)
    c0 = max(0, cols[0] - 5)
    c1 = min(channel_norm.shape[1], cols[-1] + 6)

    crop_mask = roi_mask[r0:r1, c0:c1].astype(bool)
    crop_ch = channel_norm[r0:r1, c0:c1].astype(np.float32) * crop_mask

    is_mbnl1 = str(channel_name).upper() == "MBNL1"
    detection_img = crop_ch.copy()
    detection_threshold = float(abs_threshold)

    if is_mbnl1 and bool(getattr(Config, "MBNL1_STRICT_PUNCTA_MODE", True)):
        # Smooth tiny shot noise, subtract a broader local background, then keep
        # only local positive enrichment. This suppresses diffuse MBNL1 texture.
        sigma_s = float(getattr(Config, "MBNL1_ENHANCE_SMOOTH_SIGMA", 0.7))
        sigma_bg = float(getattr(Config, "MBNL1_ENHANCE_BACKGROUND_SIGMA", 3.0))
        sm = cv2.GaussianBlur(crop_ch, (0, 0), sigmaX=sigma_s, sigmaY=sigma_s)
        bg = cv2.GaussianBlur(crop_ch, (0, 0), sigmaX=sigma_bg, sigmaY=sigma_bg)
        detection_img = np.clip(sm - bg, 0, None).astype(np.float32) * crop_mask

        valid_enh = detection_img[(crop_mask) & (crop_ch >= float(abs_threshold))]
        if valid_enh.size >= 20 and np.max(valid_enh) > 0:
            pct = float(getattr(Config, "MBNL1_ENHANCED_THRESHOLD_PERCENTILE", 97.5))
            detection_threshold = float(np.percentile(valid_enh, pct))
        else:
            detection_threshold = 0.0
        detection_threshold = max(
            detection_threshold,
            float(abs_threshold) * float(getattr(Config, "MBNL1_ENHANCED_THRESHOLD_FRACTION_OF_ABS", 0.12)),
            float(getattr(Config, "MBNL1_ENHANCED_MIN_ABS", 0.012)),
        )

    try:
        blobs = feature.blob_log(
            detection_img,
            min_sigma=Config.BLOB_MIN_SIGMA,
            max_sigma=Config.BLOB_MAX_SIGMA,
            num_sigma=Config.BLOB_NUM_SIGMA,
            threshold=detection_threshold,
        )
    except Exception:
        return []

    valid = []
    yy, xx = np.ogrid[:crop_ch.shape[0], :crop_ch.shape[1]]

    for r, c, s in blobs:
        ri, ci = int(round(r)), int(round(c))
        if not (0 <= ri < crop_ch.shape[0] and 0 <= ci < crop_ch.shape[1]):
            continue
        if not crop_mask[ri, ci]:
            continue

        original_peak_at_center = float(crop_ch[ri, ci])
        detection_peak_at_center = float(detection_img[ri, ci])

        if original_peak_at_center < Config.MIN_PEAK_INTENSITY:
            continue

        radius_px = max(2.0, float(s) * np.sqrt(2))
        disk_m = ((yy - r) ** 2 + (xx - c) ** 2) <= radius_px ** 2
        disk_m &= crop_mask
        area_px = int(np.sum(disk_m))
        if area_px < int(getattr(Config, "FOCI_MIN_AREA_PX", 4)):
            continue
        if area_px > int(getattr(Config, "FOCI_MAX_AREA_PX", 250)):
            continue

        local_vals = crop_ch[disk_m]
        detect_vals = detection_img[disk_m]
        if local_vals.size == 0:
            continue

        local_mean = float(np.mean(local_vals))
        local_peak = float(np.max(local_vals))
        enhanced_peak = float(np.max(detect_vals)) if detect_vals.size else detection_peak_at_center

        if local_mean < abs_threshold * float(getattr(Config, "FOCI_MIN_LOCAL_MEAN_ABOVE_THRESHOLD", 1.08)):
            continue

        # v35: General local-contrast gate for both RNA and MBNL1.
        # Otsu + LoG alone can convert diffuse texture/background granularity into
        # many small "clusters". A true cluster should be brighter than its local
        # ring/background, not just barely above threshold.
        general_ring_bg = 0.0
        if bool(getattr(Config, "FOCI_ENABLE_LOCAL_CONTRAST_FILTER", False)):
            if local_peak < abs_threshold * float(getattr(Config, "FOCI_MIN_PEAK_OVER_THRESHOLD", 1.25)):
                continue
            if local_mean < abs_threshold * float(getattr(Config, "FOCI_MIN_DISK_MEAN_OVER_THRESHOLD", 1.10)):
                continue

            g_inner = radius_px * float(getattr(Config, "FOCI_RING_INNER_RADIUS_FACTOR", 1.8))
            g_outer = radius_px * float(getattr(Config, "FOCI_RING_OUTER_RADIUS_FACTOR", 3.2))
            g_ring_m = (((yy - r) ** 2 + (xx - c) ** 2) > g_inner ** 2) & (((yy - r) ** 2 + (xx - c) ** 2) <= g_outer ** 2)
            g_ring_m &= crop_mask
            g_ring_vals = crop_ch[g_ring_m]
            if g_ring_vals.size >= 8:
                general_ring_bg = float(np.median(g_ring_vals))
                eps = 1e-6
                peak_to_ring = local_peak / max(general_ring_bg, eps)
                disk_to_ring_contrast = (local_mean - general_ring_bg) / max(general_ring_bg, 0.03)
                prominence = local_peak - general_ring_bg
                min_prom = max(
                    float(getattr(Config, "FOCI_MIN_PROMINENCE_ABS", 0.045)),
                    float(abs_threshold) * float(getattr(Config, "FOCI_MIN_PROMINENCE_FRACTION_OF_ABS", 0.12)),
                )
                if peak_to_ring < float(getattr(Config, "FOCI_MIN_PEAK_TO_RING_RATIO", 1.30)):
                    continue
                if disk_to_ring_contrast < float(getattr(Config, "FOCI_MIN_DISK_TO_RING_CONTRAST", 0.22)):
                    continue
                if prominence < min_prom:
                    continue

        if is_mbnl1 and bool(getattr(Config, "MBNL1_DIFFUSE_FILTER_ENABLE", True)):
            if local_peak < abs_threshold * float(getattr(Config, "MBNL1_MIN_PEAK_OVER_THRESHOLD", 1.10)):
                continue
            if local_mean < abs_threshold * float(getattr(Config, "MBNL1_MIN_DISK_MEAN_OVER_THRESHOLD", 1.03)):
                continue

            inner = radius_px * float(getattr(Config, "MBNL1_RING_INNER_RADIUS_FACTOR", 1.8))
            outer = radius_px * float(getattr(Config, "MBNL1_RING_OUTER_RADIUS_FACTOR", 3.2))
            ring_m = (((yy - r) ** 2 + (xx - c) ** 2) > inner ** 2) & (((yy - r) ** 2 + (xx - c) ** 2) <= outer ** 2)
            ring_m &= crop_mask
            ring_vals = crop_ch[ring_m]
            ring_bg = 0.0
            if ring_vals.size >= 8:
                ring_bg = float(np.median(ring_vals))
                eps = 1e-6
                peak_to_ring = local_peak / max(ring_bg, eps)
                disk_to_ring_contrast = (local_mean - ring_bg) / max(ring_bg, 0.03)
                if peak_to_ring < float(getattr(Config, "MBNL1_MIN_PEAK_TO_RING_RATIO", 1.18)):
                    continue
                if disk_to_ring_contrast < float(getattr(Config, "MBNL1_MIN_DISK_TO_RING_CONTRAST", 0.12)):
                    continue

            if bool(getattr(Config, "MBNL1_STRICT_PUNCTA_MODE", True)):
                if enhanced_peak < detection_threshold * float(getattr(Config, "MBNL1_MIN_ENHANCED_PEAK_OVER_THRESHOLD", 1.15)):
                    continue
                if local_peak < abs_threshold * float(getattr(Config, "MBNL1_MIN_ORIGINAL_PEAK_OVER_ABS_THRESHOLD", 1.15)):
                    continue
                prominence = local_peak - ring_bg
                min_prom = max(
                    float(getattr(Config, "MBNL1_MIN_PROMINENCE_ABS", 0.035)),
                    float(abs_threshold) * float(getattr(Config, "MBNL1_MIN_PROMINENCE_FRACTION_OF_ABS", 0.10)),
                )
                if prominence < min_prom:
                    continue

        valid.append([float(r + r0), float(c + c0), float(s)])

    # Deduplicate near-identical LoG responses.
    if len(valid) > 1:
        valid_sorted = sorted(valid, key=lambda b: channel_norm[int(round(b[0])), int(round(b[1]))], reverse=True)
        kept = []
        if is_mbnl1 and bool(getattr(Config, "MBNL1_STRICT_PUNCTA_MODE", True)):
            min_d = float(getattr(Config, "MBNL1_STRICT_DEDUP_DISTANCE_PX", 3.0))
        else:
            min_d = float(getattr(Config, "FOCI_DEDUP_DISTANCE_PX", 2.0))
        for b in valid_sorted:
            if all(np.hypot(b[0] - k[0], b[1] - k[1]) >= min_d for k in kept):
                kept.append(b)
        valid = kept

    return valid

def _blob_disk_mask(shape, row, col, radius_px, roi_mask=None):
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    m = ((yy - row) ** 2 + (xx - col) ** 2) <= radius_px ** 2
    if roi_mask is not None:
        m &= roi_mask
    return m


def quantify_foci_fast(channel_norm, blobs, roi_mask, pixel_size, image_name,
                  channel_name, compartment, other_blobs=None,
                  coloc_distance_um=Config.COLOC_DISTANCE_UM):
    """
    Cluster-level measurements.
    Every blob gets one row.
    """
    rows = []
    blobs = _as_blob_array(blobs)
    other_xy = None
    tree = None
    other_arr = _as_blob_array(other_blobs)
    if other_arr.shape[0] > 0:
        other_xy = np.array([[b[1], b[0]] for b in other_arr], dtype=float)  # x, y
        if len(other_xy) > 0:
            tree = cKDTree(other_xy)

    coloc_distance_px = coloc_distance_um / max(pixel_size, 1e-12)

    # v45: pre-compute coordinate grids once for all blobs
    H, W = channel_norm.shape
    yy, xx = np.ogrid[:H, :W]

    for i, blob in enumerate(blobs, start=1):
        row_y, col_x, sigma = blob
        radius_px = max(2.0, float(sigma) * np.sqrt(2))
        # v45: vectorized disk mask (no _blob_disk_mask call overhead)
        foci_mask = ((yy - row_y) ** 2 + (xx - col_x) ** 2) <= radius_px ** 2
        foci_mask &= roi_mask
        if not np.any(foci_mask):
            continue

        vals = channel_norm[foci_mask]

        nearest_dist_px = np.nan
        nearest_dist_um = np.nan
        coloc_by_distance = False
        nearest_other_id = ""

        if tree is not None:
            dist_px, idx = tree.query([col_x, row_y], k=1)
            nearest_dist_px = float(dist_px)
            nearest_dist_um = float(dist_px * pixel_size)
            coloc_by_distance = bool(dist_px <= coloc_distance_px)
            nearest_other_id = int(idx) + 1

        rows.append({
            "Image": image_name,
            "Channel": channel_name,
            "Compartment": compartment,
            "Cluster_ID": f"{safe_name(image_name)}__{channel_name}_{compartment}_{i:04d}",
            "Cluster_Number": i,
            "Y_px": float(row_y),
            "X_px": float(col_x),
            "Sigma_px": float(sigma),
            "Radius_px": float(radius_px),
            "Radius_um": float(radius_px * pixel_size),
            "Area_px": int(np.sum(foci_mask)),
            "Area_um2": float(np.sum(foci_mask) * pixel_size ** 2),
            "Mean_Intensity_norm": float(np.mean(vals)),
            "Max_Intensity_norm": float(np.max(vals)),
            "Integrated_Density_norm": float(np.sum(vals)),
            "Nearest_Other_Channel_Cluster_Number": nearest_other_id,
            "Nearest_Other_Distance_px": nearest_dist_px,
            "Nearest_Other_Distance_um": nearest_dist_um,
            f"Coloc_by_distance_le_{coloc_distance_um:.2f}um": coloc_by_distance,
        })

    return rows


def coloc_metrics(ch_rna, ch_mbnl, mask, thr_rna, thr_mbnl):
    """
    Pixel-level coloc.
    Uses the same RNA/MBNL1 thresholds approved in the tuner.
    """
    if not np.any(mask):
        return dict(Pearson=np.nan, M1=np.nan, M2=np.nan, M1_M2=np.nan,
                    RNA_mean=np.nan, MBNL1_mean=np.nan,
                    RNA_positive_px=0, MBNL1_positive_px=0, Coloc_positive_px=0,
                    Coloc_fraction_of_ROI_px=np.nan,
                    Coloc_fraction_of_RNA_positive_px=np.nan,
                    Coloc_fraction_of_MBNL1_positive_px=np.nan)

    r_vals = ch_rna[mask]
    m_vals = ch_mbnl[mask]
    try:
        pcc, _ = stats.pearsonr(r_vals, m_vals)
    except Exception:
        pcc = np.nan

    r_pos = (ch_rna > thr_rna) & mask
    m_pos = (ch_mbnl > thr_mbnl) & mask
    coloc = r_pos & m_pos

    m1 = np.sum(ch_rna[coloc]) / (np.sum(ch_rna[r_pos]) + 1e-8)
    m2 = np.sum(ch_mbnl[coloc]) / (np.sum(ch_mbnl[m_pos]) + 1e-8)

    r_pos_n = int(np.sum(r_pos))
    m_pos_n = int(np.sum(m_pos))
    coloc_n = int(np.sum(coloc))
    roi_n = int(np.sum(mask))

    return dict(
        Pearson=float(pcc),
        M1=float(m1),
        M2=float(m2),
        M1_M2=float(m1 / (m2 + 1e-8)),
        RNA_mean=float(np.mean(r_vals)),
        MBNL1_mean=float(np.mean(m_vals)),
        RNA_positive_px=r_pos_n,
        MBNL1_positive_px=m_pos_n,
        Coloc_positive_px=coloc_n,
        Coloc_fraction_of_ROI_px=float(coloc_n / (roi_n + 1e-8)),
        Coloc_fraction_of_RNA_positive_px=float(coloc_n / (r_pos_n + 1e-8)),
        Coloc_fraction_of_MBNL1_positive_px=float(coloc_n / (m_pos_n + 1e-8)),
    )


def cluster_coloc_summary(rna_blobs, mbnl_blobs, pixel_size,
                          coloc_distance_um=Config.COLOC_DISTANCE_UM):
    """
    Distance-based cluster-level coloc summary.

    v39 fix:
    Previous versions sometimes passed numpy arrays here. Python expressions such as
    `if not rna_blobs` are ambiguous for arrays with more than one element and crash
    after ONAYLA. We therefore convert inputs to explicit (N, 3) arrays and use
    `.shape[0]` for all emptiness checks.
    """
    rna_arr = _as_blob_array(rna_blobs)
    mbnl_arr = _as_blob_array(mbnl_blobs)
    n_rna = int(rna_arr.shape[0])
    n_mbnl = int(mbnl_arr.shape[0])

    out = {
        "RNA_clusters": n_rna,
        "MBNL1_clusters": n_mbnl,
        "RNA_coloc_count": 0,
        "MBNL1_coloc_count": 0,
        "RNA_coloc_fraction": np.nan,
        "MBNL1_coloc_fraction": np.nan,
        "RNA_to_MBNL1_mean_NN_um": np.nan,
        "MBNL1_to_RNA_mean_NN_um": np.nan,
    }

    if n_rna == 0 or n_mbnl == 0:
        out["RNA_coloc_fraction"] = 0.0 if n_rna > 0 else np.nan
        out["MBNL1_coloc_fraction"] = 0.0 if n_mbnl > 0 else np.nan
        return out

    r_xy = np.array([[b[1], b[0]] for b in rna_arr], dtype=float)
    m_xy = np.array([[b[1], b[0]] for b in mbnl_arr], dtype=float)
    r_tree = cKDTree(r_xy)
    m_tree = cKDTree(m_xy)

    thr_px = coloc_distance_um / max(pixel_size, 1e-12)

    r_to_m_px, _ = m_tree.query(r_xy, k=1)
    m_to_r_px, _ = r_tree.query(m_xy, k=1)

    out.update({
        "RNA_coloc_count": int(np.sum(r_to_m_px <= thr_px)),
        "MBNL1_coloc_count": int(np.sum(m_to_r_px <= thr_px)),
        "RNA_coloc_fraction": float(np.mean(r_to_m_px <= thr_px)),
        "MBNL1_coloc_fraction": float(np.mean(m_to_r_px <= thr_px)),
        "RNA_to_MBNL1_mean_NN_um": float(np.mean(r_to_m_px) * pixel_size),
        "MBNL1_to_RNA_mean_NN_um": float(np.mean(m_to_r_px) * pixel_size),
    })
    return out

def save_cluster_overlay(out_path, ch_hoechst, ch_egfp, ch_rna, ch_mbnl,
                         n_mask, c_mask, result):
    """
    Saves QC image with ROIs and detected clusters.
    RGB composite: RNA=red, MBNL1=green, Hoechst=blue.
    EGFP is shown in a separate panel.
    """
    roi = n_mask | c_mask

    rgb = np.stack([ch_rna, ch_mbnl, ch_hoechst], axis=-1)
    rgb2 = rgb.copy()
    rgb2[~roi] *= 0.20

    # v45: cv2-based rendering — 10x faster than matplotlib Circle loops
    H, W = ch_rna.shape
    def _ch_u8(ch):
        return (np.clip(ch, 0, 1) * 255).astype(np.uint8)

    # Panel 1: RGB composite BGR=(MBNL1, RNA, Hoechst)
    rgb_bgr = np.stack([_ch_u8(ch_mbnl), _ch_u8(ch_rna), _ch_u8(ch_hoechst)], axis=-1)
    rgb_bgr[~roi] = (rgb_bgr[~roi] * 0.20).astype(np.uint8)

    nuc_ctrs = cv2.findContours(n_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    cyt_ctrs = cv2.findContours(c_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    cv2.drawContours(rgb_bgr, nuc_ctrs, -1, (255, 255, 0), 1)
    cv2.drawContours(rgb_bgr, cyt_ctrs, -1, (255,   0, 255), 1)

    overlay_sets_cv2 = [
        (result["rna_nuc"],   (0, 215, 255), "R-N"),
        (result["rna_cyto"],  (0,   0, 255), "R-C"),
        (result["mbnl_nuc"],  (255,255,255), "M-N"),
        (result["mbnl_cyto"], (0, 255,   0), "M-C"),
    ]
    marker_n_cv2 = int(globals().get("MAX_OVERLAY_MARKERS_PER_SET", 120))
    label_n_cv2  = int(globals().get("MAX_OVERLAY_TEXT_LABELS_PER_SET", 20))
    for blobs_o, color_bgr, prefix in overlay_sets_cv2:
        blobs_list_cv2 = list(blobs_o)
        for idx_cv2, blob_cv2 in enumerate(blobs_list_cv2[:marker_n_cv2], start=1):
            r_cv2, c_cv2, s_cv2 = blob_cv2
            rad_cv2 = max(2, int(round(s_cv2 * 1.4)))
            cv2.circle(rgb_bgr, (int(round(c_cv2)), int(round(r_cv2))), rad_cv2, color_bgr, 1)
            if idx_cv2 <= label_n_cv2:
                cv2.putText(rgb_bgr, f"{prefix}{idx_cv2}",
                            (int(round(c_cv2)) + rad_cv2 + 1, int(round(r_cv2)) - rad_cv2 - 1),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.28, color_bgr, 1, cv2.LINE_AA)

    # Panel 2: EGFP
    egfp_bgr = np.stack([_ch_u8(ch_egfp)]*3, axis=-1)
    cv2.drawContours(egfp_bgr, nuc_ctrs, -1, (255, 255, 0), 1)
    cv2.drawContours(egfp_bgr, cyt_ctrs, -1, (255,   0, 255), 1)

    # Panel 3: Pixel coloc
    coloc_mask_cv2 = ((ch_rna > result["abs_thr_rna"]) &
                      (ch_mbnl > result["abs_thr_mbnl"]) & roi).astype(np.uint8) * 255
    coloc_bgr = np.stack([coloc_mask_cv2]*3, axis=-1)
    cv2.drawContours(coloc_bgr, nuc_ctrs, -1, (255, 255, 0), 1)
    cv2.drawContours(coloc_bgr, cyt_ctrs, -1, (255,   0, 255), 1)

    for img_cv2, lbl_cv2 in [(rgb_bgr, "Overlay: RNA(red), MBNL1(green), Hoechst(blue)"),
                              (egfp_bgr, "EGFP channel QC"),
                              (coloc_bgr, "Pixel coloc mask")]:
        cv2.putText(img_cv2, lbl_cv2, (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)

    combined_cv2 = np.concatenate([rgb_bgr, egfp_bgr, coloc_bgr], axis=1)
    os.makedirs(os.path.dirname(out_path) if os.path.dirname(out_path) else ".", exist_ok=True)
    cv2.imwrite(str(out_path), combined_cv2)
    return  # v45: skip matplotlib rendering below

    # --- matplotlib fallback (unreachable in v45, kept for reference) ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    ax = axes[0]
    ax.imshow(rgb2, vmin=0, vmax=1)
    ax.contour(n_mask, levels=[0.5], colors="cyan", linewidths=1.0)
    ax.contour(c_mask, levels=[0.5], colors="magenta", linewidths=1.0)

    # v23: number labels are written into the saved PNG so cluster-level
    # Excel rows can be visually verified against the overlay.
    overlay_sets = [
        (result["rna_nuc"], "yellow", "R-N", "RNA nucleus"),
        (result["rna_cyto"], "red", "R-C", "RNA cytoplasm"),
        (result["mbnl_nuc"], "white", "M-N", "MBNL1 nucleus"),
        (result["mbnl_cyto"], "lime", "M-C", "MBNL1 cytoplasm"),
    ]
    total_note = []
    for blobs, color, prefix, label in overlay_sets:
        blobs_arr = list(blobs)
        total_n = len(blobs_arr)
        marker_n = min(total_n, int(globals().get("MAX_OVERLAY_MARKERS_PER_SET", 250)))
        label_n = min(total_n, int(globals().get("MAX_OVERLAY_TEXT_LABELS_PER_SET", 80)))
        if total_n > marker_n or total_n > label_n:
            total_note.append(f"{prefix}: shown {marker_n} circles/{total_n}, {label_n} labels")
        for i, (r, c, s) in enumerate(blobs_arr[:marker_n], start=1):
            radius = max(2, s * 1.4)
            ax.add_patch(Circle((c, r), radius, fill=False,
                                edgecolor=color, lw=0.9, alpha=0.85))
            # Text labels are very slow and unreadable when MBNL1 has many objects.
            # v40 therefore limits text labels while keeping full counts in Excel/CSV.
            if i <= label_n:
                ax.text(
                    c + radius + 1, r - radius - 1, f"{prefix}{i}",
                    color=color, fontsize=5.0, weight="bold",
                    ha="left", va="top",
                    path_effects=[pe.withStroke(linewidth=1.1, foreground="black")]
                )
    title_extra = "" if not total_note else " | " + "; ".join(total_note[:4])
    ax.set_title("Overlay: RNA(red), MBNL1(green), Hoechst(blue)" + title_extra, fontsize=8)
    ax.axis("off")

    ax = axes[1]
    ax.imshow(ch_egfp, cmap="gray", vmin=0, vmax=1)
    ax.contour(n_mask, levels=[0.5], colors="cyan", linewidths=1.0)
    ax.contour(c_mask, levels=[0.5], colors="magenta", linewidths=1.0)
    ax.set_title("EGFP channel QC")
    ax.axis("off")

    ax = axes[2]
    coloc = ((ch_rna > result["abs_thr_rna"]) &
             (ch_mbnl > result["abs_thr_mbnl"]) & roi)
    ax.imshow(coloc, cmap="gray")
    ax.contour(n_mask, levels=[0.5], colors="cyan", linewidths=1.0)
    ax.contour(c_mask, levels=[0.5], colors="magenta", linewidths=1.0)
    ax.set_title("Pixel coloc mask using approved thresholds")
    ax.axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=Config.OVERLAY_DPI, bbox_inches="tight")
    plt.close(fig)



# ============================================================================
# CROSS-LIF NORMALIZATION
# ============================================================================
class GlobalNormalizer:
    """
    Estimates one robust intensity reference per channel across all LIF files.
    This allows comparing images from different LIF files on the same normalized
    0-1 intensity scale.
    """
    def __init__(self, lif_files):
        self.lif_files = lif_files
        self.refs = {}
        self.qc_rows = []
        self.auto_abs_thresholds = {}
        self.auto_threshold_rows = []

    @staticmethod
    def _raw_channel(img, idx):
        d = np.array(img.get_frame(c=idx)).astype(np.float32)
        if d.ndim == 3:
            d = d.max(axis=2)
        return d

    def estimate(self):
        if Config.NORMALIZATION_MODE.lower() != "global":
            print("Normalization: per_image")
            return None

        channel_map = {
            "Hoechst": Config.CH_HOECHST,
            "EGFP": Config.CH_EGFP,
            "RNA": Config.CH_RNA,
            "MBNL1": Config.CH_MBNL1,
        }
        samples = {name: [] for name in channel_map}

        print("↻ Global normalization reference hesaplanıyor...")
        rng = np.random.default_rng(12345)

        for lif_path in self.lif_files:
            try:
                lif = LifFile(lif_path)
                imgs = [im for im in list(lif.get_iter_image()) if image_name_passes_filter(im.name)]
            except Exception as exc:
                print(f"⚠ LIF okunamadı: {lif_path} | {exc}")
                continue

            if not imgs:
                continue

            if len(imgs) <= Config.GLOBAL_NORM_SAMPLE_IMAGES_PER_LIF:
                selected = imgs
            else:
                idxs = np.linspace(0, len(imgs) - 1,
                                   Config.GLOBAL_NORM_SAMPLE_IMAGES_PER_LIF).astype(int)
                selected = [imgs[i] for i in idxs]

            for img in selected:
                for ch_name, ch_idx in channel_map.items():
                    try:
                        raw = self._raw_channel(img, ch_idx)
                        vals = raw.ravel()
                        vals = vals[np.isfinite(vals)]
                        if vals.size == 0:
                            continue

                        if Config.BACKGROUND_SUBTRACT:
                            bg = np.percentile(vals, Config.BACKGROUND_PERCENTILE)
                            vals = np.maximum(vals - bg, 0)

                        if vals.size > Config.GLOBAL_NORM_MAX_PIXELS_PER_IMAGE:
                            pick = rng.choice(vals.size,
                                              Config.GLOBAL_NORM_MAX_PIXELS_PER_IMAGE,
                                              replace=False)
                            vals = vals[pick]

                        samples[ch_name].append(vals.astype(np.float32, copy=False))
                    except Exception as exc:
                        print(f"⚠ Channel sample alınamadı: {os.path.basename(lif_path)} "
                              f"{img.name} ch={ch_idx} | {exc}")

        for ch_name, chunks in samples.items():
            if not chunks:
                self.refs[ch_name] = (0.0, 1.0)
                continue
            vals = np.concatenate(chunks)
            lo, hi = np.percentile(vals, [Config.PERCENTILE_LOW, Config.PERCENTILE_HIGH])
            self.refs[ch_name] = (float(lo), float(hi))
            self.qc_rows.append({
                "Channel": ch_name,
                "Ref_low": float(lo),
                "Ref_high": float(hi),
                "N_sampled_pixels": int(vals.size),
                "Normalization_Mode": Config.NORMALIZATION_MODE,
                "Background_Subtract": Config.BACKGROUND_SUBTRACT,
                "Background_Percentile": Config.BACKGROUND_PERCENTILE,
            })
            print(f"  {ch_name:7s}: low={lo:.3f}, high={hi:.3f}, n={vals.size:,}")

        self._estimate_auto_thresholds(samples)
        return self.refs

    def _estimate_auto_thresholds(self, samples):
        """Estimate dataset-wide absolute thresholds for RNA and MBNL1 on the normalized scale."""
        self.auto_abs_thresholds = {}
        self.auto_threshold_rows = []

        if not getattr(Config, "USE_GLOBAL_AUTO_THRESHOLDS", True):
            return self.auto_abs_thresholds

        print("↻ Global objective foci threshold hesaplanıyor (RNA ve MBNL1 ayrı)...")
        rng = np.random.default_rng(20240218)

        for ch_name in ("RNA", "MBNL1"):
            chunks = samples.get(ch_name, [])
            if not chunks or ch_name not in self.refs:
                continue
            vals = np.concatenate(chunks).astype(np.float32, copy=False)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue

            lo, hi = self.refs[ch_name]
            vals = np.clip((vals - lo) / (hi - lo + 1e-8), 0, 1)

            # Keep likely-positive pixels for objective thresholding. This prevents the
            # overwhelming black background from driving Otsu too low.
            vals_pos = vals[vals > float(Config.AUTO_THRESHOLD_POSITIVE_FLOOR)]
            if vals_pos.size < 1000:
                vals_pos = vals

            max_n = int(getattr(Config, "AUTO_THRESHOLD_MAX_SAMPLE_PIXELS", 2_000_000))
            if vals_pos.size > max_n:
                vals_pos = vals_pos[rng.choice(vals_pos.size, max_n, replace=False)]

            method = str(getattr(Config, "AUTO_THRESHOLD_METHOD", "otsu_positive")).lower()
            try:
                if method == "yen_positive":
                    thr = float(filters.threshold_yen(vals_pos))
                elif method == "percentile":
                    pct = (Config.AUTO_THRESHOLD_PERCENTILE_RNA if ch_name == "RNA"
                           else Config.AUTO_THRESHOLD_PERCENTILE_MBNL1)
                    thr = float(np.percentile(vals, pct))
                else:
                    thr = float(filters.threshold_otsu(vals_pos))
            except Exception:
                pct = (Config.AUTO_THRESHOLD_PERCENTILE_RNA if ch_name == "RNA"
                       else Config.AUTO_THRESHOLD_PERCENTILE_MBNL1)
                thr = float(np.percentile(vals, pct))

            thr = float(np.clip(thr, Config.AUTO_THRESHOLD_CLIP_MIN, Config.AUTO_THRESHOLD_CLIP_MAX))
            self.auto_abs_thresholds[ch_name] = thr
            row = {
                "Channel": ch_name,
                "Auto_Abs_Threshold": thr,
                "Auto_Threshold_Method": method,
                "N_sampled_positive_pixels": int(vals_pos.size),
                "Positive_Floor": float(Config.AUTO_THRESHOLD_POSITIVE_FLOOR),
                "Clip_Min": float(Config.AUTO_THRESHOLD_CLIP_MIN),
                "Clip_Max": float(Config.AUTO_THRESHOLD_CLIP_MAX),
            }
            self.auto_threshold_rows.append(row)
            print(f"  {ch_name:7s}: global_abs_threshold={thr:.4f} ({method}, n={vals_pos.size:,})")

        return self.auto_abs_thresholds

    def apply(self, raw, ch_name):
        if Config.NORMALIZATION_MODE.lower() == "global" and ch_name in self.refs:
            lo, hi = self.refs[ch_name]
            return normalize_with_reference(raw, lo, hi, Config.BACKGROUND_SUBTRACT)

        # fallback: old per-image normalization
        if Config.BACKGROUND_SUBTRACT:
            raw = np.maximum(raw - np.percentile(raw, Config.BACKGROUND_PERCENTILE), 0)
        return norm(raw, Config.PERCENTILE_LOW, Config.PERCENTILE_HIGH)


# ============================================================================
# THRESHOLD TUNER
# ============================================================================
class ThresholdTuner:
    def __init__(self, ch_rna, ch_mbnl, n_mask, c_mask, pixel_size, on_confirm,
                 locked_factor=None, auto_abs_thresholds=None):
        self.pixel_size = pixel_size
        self.on_confirm = on_confirm

        # v31 performance: the tuner should be fast and responsive. It only needs
        # to evaluate the selected cell/ROI, so crop the channels and masks to the
        # ROI bounding box with a small padding. Final saved coordinates are mapped
        # back to full-image coordinates in _confirm().
        full_combined = n_mask | c_mask
        self._crop_r0 = 0
        self._crop_c0 = 0
        if getattr(Config, "TUNER_USE_LOCAL_ROI_CROP", True) and np.any(full_combined):
            rr, cc = np.nonzero(full_combined)
            pad = int(max(0, getattr(Config, "TUNER_CROP_PADDING_PX", 96)))
            r0 = max(0, int(rr.min()) - pad)
            r1 = min(ch_rna.shape[0], int(rr.max()) + pad + 1)
            c0 = max(0, int(cc.min()) - pad)
            c1 = min(ch_rna.shape[1], int(cc.max()) + pad + 1)
            self._crop_r0 = r0
            self._crop_c0 = c0
            self.ch_rna = ch_rna[r0:r1, c0:c1]
            self.ch_mbnl = ch_mbnl[r0:r1, c0:c1]
            self.n_mask = n_mask[r0:r1, c0:c1]
            self.c_mask = c_mask[r0:r1, c0:c1]
        else:
            self.ch_rna = ch_rna
            self.ch_mbnl = ch_mbnl
            self.n_mask = n_mask
            self.c_mask = c_mask

        combined = self.n_mask | self.c_mask
        self.otsu_rna = compute_otsu_threshold(self.ch_rna, combined)
        self.otsu_mbnl = compute_otsu_threshold(self.ch_mbnl, combined)

        # v16: RNA ve MBNL1 threshold factorleri bağımsızdır.
        # locked_factor eski tek-float formatından da gelebilir; geriye uyumlu tut.
        self.auto_abs_thresholds = auto_abs_thresholds or {}

        if isinstance(locked_factor, (tuple, list)) and len(locked_factor) >= 2:
            self.factor_rna = float(locked_factor[0])
            self.factor_mbnl = float(locked_factor[1])
            self.threshold_source = "locked_factor"
        elif locked_factor is not None:
            self.factor_rna = float(locked_factor)
            self.factor_mbnl = float(locked_factor)
            self.threshold_source = "locked_factor_legacy"
        elif self.auto_abs_thresholds:
            # Convert global absolute thresholds to ROI-local Otsu factors so the
            # existing tuner and Excel columns remain interpretable.
            auto_rna = self.auto_abs_thresholds.get("RNA", None)
            auto_mbnl = self.auto_abs_thresholds.get("MBNL1", None)
            self.factor_rna = float(auto_rna / max(self.otsu_rna, 1e-8)) if auto_rna is not None else Config.SLIDER_DEFAULT_FACTOR
            self.factor_mbnl = float(auto_mbnl / max(self.otsu_mbnl, 1e-8)) if auto_mbnl is not None else Config.SLIDER_DEFAULT_FACTOR
            self.factor_rna = float(np.clip(self.factor_rna, Config.SLIDER_MIN_FACTOR, Config.SLIDER_MAX_FACTOR))
            self.factor_mbnl = float(np.clip(self.factor_mbnl, Config.SLIDER_MIN_FACTOR, Config.SLIDER_MAX_FACTOR))
            self.threshold_source = "global_auto_abs_threshold"
        else:
            self.factor_rna = Config.SLIDER_DEFAULT_FACTOR
            self.factor_mbnl = Config.SLIDER_DEFAULT_FACTOR
            self.threshold_source = "roi_otsu_default_factor"

        print(f"  Otsu RNA   : {self.otsu_rna:.4f}")
        print(f"  Otsu MBNL1 : {self.otsu_mbnl:.4f}")

        # v23: interactive tuner cluster labels must be stable while sliders move.
        # Each compartment/channel keeps its own ID registry so the user can see
        # which cluster appeared/disappeared during threshold tuning.
        self._cluster_trackers = {
            "rna_nuc": {"centers": [], "ids": [], "next_id": 1},
            "rna_cyto": {"centers": [], "ids": [], "next_id": 1},
            "mbnl_nuc": {"centers": [], "ids": [], "next_id": 1},
            "mbnl_cyto": {"centers": [], "ids": [], "next_id": 1},
        }

        self._last_tuner_update = 0.0
        self._preview_cache_ready = False
        self._preview_cache = {}

        self._build()
        # v40 FASTCONFIRM SAFE MODE: do not precompute quick/fast preview candidates.
        # Tuner display is computed by the exact detect_foci() path.
        if bool(getattr(Config, "TUNER_QUICK_PREVIEW_ON_OPEN", False)):
            self._preview_cache_ready = False
        else:
            self._prepare_fast_preview_cache()
        self._update()

    def _threshold_source_label(self):
        src = getattr(self, "threshold_source", "unknown")
        labels = {
            "global_auto_abs_threshold": "Global Auto Threshold",
            "locked_factor": "Locked Factor",
            "locked_factor_legacy": "Locked Factor (legacy single factor)",
            "roi_otsu_default_factor": "Otsu Default",
        }
        return labels.get(src, src)

    def _build(self):
        self.fig, (self.ax_rna, self.ax_mbnl) = plt.subplots(1, 2, figsize=(14, 7))
        self.fig.suptitle(
            "FOCI THRESHOLD AYARI\n"
            f"Threshold source: {self._threshold_source_label()}  |  "
            "RNA ve MBNL1 ayrı slider; cluster numaraları canlıdır; sarı=nucleus, kırmızı/cyan=cytoplasm",
            fontsize=11, fontweight="bold")
        plt.subplots_adjust(bottom=0.30)

        ax_rna_sl = plt.axes([0.12, 0.15, 0.60, 0.035])
        ax_mbnl_sl = plt.axes([0.12, 0.095, 0.60, 0.035])

        self.slider_rna = Slider(
            ax_rna_sl, "RNA Otsu ×",
            Config.SLIDER_MIN_FACTOR, Config.SLIDER_MAX_FACTOR,
            valinit=self.factor_rna, valstep=0.05,
            color="#D9534F")
        self.slider_mbnl = Slider(
            ax_mbnl_sl, "MBNL1 Otsu ×",
            Config.SLIDER_MIN_FACTOR, Config.SLIDER_MAX_FACTOR,
            valinit=self.factor_mbnl, valstep=0.05,
            color="#5CB85C")

        self.slider_rna.on_changed(self._on_slider_rna)
        self.slider_mbnl.on_changed(self._on_slider_mbnl)

        self.btn_ok = Button(plt.axes([0.76, 0.08, 0.10, 0.06]),
                             "ONAYLA", color="lightgreen")
        self.btn_can = Button(plt.axes([0.88, 0.08, 0.10, 0.06]),
                              "İPTAL", color="#FFB6C1")
        self.btn_reset = Button(plt.axes([0.76, 0.15, 0.22, 0.04]),
                                "İkisini Otsu'ya Döndür (1.0x)", color="lightyellow")

        self.btn_ok.on_clicked(self._confirm)
        self.btn_can.on_clicked(self._cancel)
        self.btn_reset.on_clicked(self._reset_both)

        self.info = self.fig.text(0.12, 0.03, "", fontsize=8.5, family="monospace")
        self.method_note = self.fig.text(
            0.12, 0.225,
            "● v46 SAFE: Tuner canlı sayımı ve ONAYLA/final Excel aynı compartment-specific exact detect_foci() yolunu kullanır "
            "● Yeni analizlerde Threshold_Factor_RNA ve Threshold_Factor_MBNL1 kullan; Threshold_Factor sadece legacy ortalamadır",
            fontsize=7.5, color="#555555", style="italic")
        plt.show(block=False)

    def _set_processing_title(self, message="Processing..."):
        if not bool(getattr(Config, "TUNER_SHOW_PROCESSING_TITLE", True)):
            return
        try:
            self.fig.suptitle(
                f"{message}\nThreshold source: {self._threshold_source_label()}",
                fontsize=11, fontweight="bold")
            self.fig.canvas.draw_idle()
            self.fig.canvas.flush_events()
        except Exception:
            pass

    def _prepare_fast_preview_cache(self):
        """
        v32: precompute broad candidate blob lists once so slider movement only
        filters existing candidates. This is only for live visualization.
        ONAYLA recomputes exact foci with detect_foci(), so saved results remain
        scientifically comparable with earlier versions.
        """
        if not bool(getattr(Config, "TUNER_FAST_PREVIEW", True)):
            return

        self._set_processing_title("Tuner hazırlanıyor — aday clusterlar hesaplanıyor...")
        frac = float(getattr(Config, "TUNER_PRECOMPUTE_THRESHOLD_FRACTION", 0.40))
        frac = float(np.clip(frac, 0.05, 1.0))

        base_rna = max(1e-8, self.otsu_rna * max(self.factor_rna, 0.1) * frac)
        base_mbnl = max(1e-8, self.otsu_mbnl * max(self.factor_mbnl, 0.1) * frac)

        try:
            self._preview_cache = {
                "rna_nuc": detect_foci(self.ch_rna, self.n_mask, base_rna, channel_name="RNA"),
                "rna_cyto": detect_foci(self.ch_rna, self.c_mask, base_rna, channel_name="RNA"),
                "mbnl_nuc": detect_foci(self.ch_mbnl, self.n_mask, base_mbnl, channel_name="MBNL1"),
                "mbnl_cyto": detect_foci(self.ch_mbnl, self.c_mask, base_mbnl, channel_name="MBNL1"),
            }
            self._preview_cache_ready = True
        except Exception as exc:
            print(f"Fast tuner preview cache failed; falling back to exact detection: {exc}")
            self._preview_cache = {}
            self._preview_cache_ready = False

    def _filter_preview_candidates(self, channel, roi_mask, candidates, abs_threshold):
        """
        Fast candidate filtering for tuner preview. Coordinates are crop-local.
        This intentionally mirrors the most important final filters:
        - center inside ROI
        - peak above threshold / min peak
        - disk mean above threshold
        Final saved values are still recomputed exactly in _confirm().
        """
        if candidates is None:
            return []
        if len(candidates) == 0:
            return []

        out = []
        yy, xx = np.ogrid[:channel.shape[0], :channel.shape[1]]
        min_mean_factor = float(getattr(Config, "FOCI_MIN_LOCAL_MEAN_ABOVE_THRESHOLD", 1.08))
        min_area = int(getattr(Config, "FOCI_MIN_AREA_PX", 4))
        max_area = int(getattr(Config, "FOCI_MAX_AREA_PX", 250))

        for b in candidates:
            r, c, s = float(b[0]), float(b[1]), float(b[2])
            ri, ci = int(round(r)), int(round(c))
            if not (0 <= ri < channel.shape[0] and 0 <= ci < channel.shape[1]):
                continue
            if not roi_mask[ri, ci]:
                continue
            if float(channel[ri, ci]) < max(float(abs_threshold), float(Config.MIN_PEAK_INTENSITY)):
                continue

            radius_px = max(2.0, s * np.sqrt(2))
            disk_m = ((yy - r) ** 2 + (xx - c) ** 2) <= radius_px ** 2
            disk_m &= roi_mask
            area = int(np.sum(disk_m))
            if area < min_area or area > max_area:
                continue
            vals = channel[disk_m]
            if vals.size == 0:
                continue
            if float(np.mean(vals)) < float(abs_threshold) * min_mean_factor:
                continue
            out.append([r, c, s])

        return out

    def _quick_preview_foci(self, channel, roi_mask, abs_threshold, channel_name=""):
        """
        v33 live-preview foci approximation.

        This is intentionally lightweight and is used only to make the tuner
        window open/respond quickly. It thresholds the current ROI and summarizes
        connected positive components. ONAYLA still recomputes exact LoG foci via
        detect_foci(), so Excel/overlay final values are not changed by this
        preview shortcut.
        """
        if channel is None or roi_mask is None or not np.any(roi_mask):
            return []

        m = (channel >= float(abs_threshold)) & roi_mask
        if not np.any(m):
            return []

        try:
            nlab, labels, stats, cents = cv2.connectedComponentsWithStats(
                m.astype(np.uint8), connectivity=8)
        except Exception:
            return []

        min_area = int(getattr(Config, "TUNER_QUICK_PREVIEW_MIN_AREA_PX", 3))
        max_area = int(getattr(Config, "TUNER_QUICK_PREVIEW_MAX_AREA_PX", 500))
        max_components = int(getattr(Config, "TUNER_QUICK_PREVIEW_MAX_COMPONENTS", 600))

        comps = []
        for lab in range(1, int(nlab)):
            area = int(stats[lab, cv2.CC_STAT_AREA])
            if area < min_area or area > max_area:
                continue
            x_cent, y_cent = cents[lab]  # cv2 order: x, y
            ri = int(round(y_cent))
            ci = int(round(x_cent))
            if not (0 <= ri < channel.shape[0] and 0 <= ci < channel.shape[1]):
                continue
            if not roi_mask[ri, ci]:
                # component centroid can rarely fall outside an irregular component;
                # use the brightest component pixel instead.
                ys, xs = np.nonzero(labels == lab)
                if ys.size == 0:
                    continue
                vals = channel[ys, xs]
                j = int(np.argmax(vals))
                ri, ci = int(ys[j]), int(xs[j])
            ys, xs = np.nonzero(labels == lab)
            if ys.size == 0:
                continue
            peak = float(np.max(channel[ys, xs]))
            # Approximate LoG sigma from component area: radius/sqrt(2)
            radius = max(2.0, np.sqrt(area / np.pi))
            sigma = max(float(Config.BLOB_MIN_SIGMA), min(float(Config.BLOB_MAX_SIGMA), radius / np.sqrt(2)))
            comps.append((peak, [float(ri), float(ci), float(sigma)]))

        if len(comps) > max_components:
            comps = sorted(comps, key=lambda t: t[0], reverse=True)[:max_components]

        return [b for _, b in comps]

    def _compute_preview_foci(self, abs_thr_rna, abs_thr_mbnl):
        # v33 default: instant live preview. This avoids expensive blob_log while
        # the tuner opens and while sliders move. Exact final detection still
        # happens in _confirm().
        if bool(getattr(Config, "TUNER_QUICK_PREVIEW_ON_OPEN", True)):
            self._rna_nuc = self._quick_preview_foci(self.ch_rna, self.n_mask, abs_thr_rna, channel_name="RNA")
            self._rna_cyto = self._quick_preview_foci(self.ch_rna, self.c_mask, abs_thr_rna, channel_name="RNA")
            self._mbnl_nuc = self._quick_preview_foci(self.ch_mbnl, self.n_mask, abs_thr_mbnl, channel_name="MBNL1")
            self._mbnl_cyto = self._quick_preview_foci(self.ch_mbnl, self.c_mask, abs_thr_mbnl, channel_name="MBNL1")
        elif bool(getattr(Config, "TUNER_FAST_PREVIEW", True)) and self._preview_cache_ready:
            self._rna_nuc = self._filter_preview_candidates(self.ch_rna, self.n_mask, self._preview_cache.get("rna_nuc", []), abs_thr_rna)
            self._rna_cyto = self._filter_preview_candidates(self.ch_rna, self.c_mask, self._preview_cache.get("rna_cyto", []), abs_thr_rna)
            self._mbnl_nuc = self._filter_preview_candidates(self.ch_mbnl, self.n_mask, self._preview_cache.get("mbnl_nuc", []), abs_thr_mbnl)
            self._mbnl_cyto = self._filter_preview_candidates(self.ch_mbnl, self.c_mask, self._preview_cache.get("mbnl_cyto", []), abs_thr_mbnl)
        else:
            self._rna_nuc = detect_foci(self.ch_rna, self.n_mask, abs_thr_rna, channel_name="RNA")
            self._rna_cyto = detect_foci(self.ch_rna, self.c_mask, abs_thr_rna, channel_name="RNA")
            self._mbnl_nuc = detect_foci(self.ch_mbnl, self.n_mask, abs_thr_mbnl, channel_name="MBNL1")
            self._mbnl_cyto = detect_foci(self.ch_mbnl, self.c_mask, abs_thr_mbnl, channel_name="MBNL1")

    def _compute_exact_foci_for_confirm(self, abs_thr_rna, abs_thr_mbnl):
        """
        Exact compartment-specific detection used for final saved results.

        v46 SAFE:
        This intentionally keeps the v40/v44 behavior: RNA/MBNL1 are detected
        separately in nucleus and cytoplasm. Do not use combined-ROI detection here,
        because the LoG crop/local-ring filters can change when nucleus+cytoplasm
        are merged into one mask.
        """
        return dict(
            rna_nuc=detect_foci(self.ch_rna, self.n_mask, abs_thr_rna, channel_name="RNA"),
            rna_cyto=detect_foci(self.ch_rna, self.c_mask, abs_thr_rna, channel_name="RNA"),
            mbnl_nuc=detect_foci(self.ch_mbnl, self.n_mask, abs_thr_mbnl, channel_name="MBNL1"),
            mbnl_cyto=detect_foci(self.ch_mbnl, self.c_mask, abs_thr_mbnl, channel_name="MBNL1"),
        )

    def _reset_both(self, event=None):
        self.slider_rna.set_val(1.0)
        self.slider_mbnl.set_val(1.0)

    def _on_slider_rna(self, val):
        self.factor_rna = float(val)
        self._update()

    def _on_slider_mbnl(self, val):
        self.factor_mbnl = float(val)
        self._update()

    def _assign_stable_ids(self, key, blobs, max_dist_px=7.0):
        """
        Assign stable, compartment-specific IDs to tuner blobs without allowing
        the tracker registry to grow indefinitely.

        v23 change:
        - The tracker stores only the currently visible blob centers/IDs from
          the most recent redraw.
        - Disappeared blobs are dropped immediately, so cKDTree size stays bounded
          by the current cluster count.
        - `next_id` is kept, so newly appearing blobs still get unique IDs during
          this tuner session.
        """
        tracker = self._cluster_trackers[key]
        blobs = np.asarray(blobs)
        if blobs.size == 0:
            tracker["centers"] = []
            tracker["ids"] = []
            return []

        curr_centers = blobs[:, :2].astype(float)  # row, col in full-res pixels
        prev_centers = np.asarray(tracker["centers"], dtype=float)
        prev_ids = list(tracker["ids"])

        assigned_ids = []
        assigned_centers = []
        used_prev = set()

        if prev_centers.size > 0:
            tree = cKDTree(prev_centers)
        else:
            tree = None

        for cen in curr_centers:
            cid = None

            if tree is not None and len(prev_centers) > 0:
                dist, idx = tree.query(cen)
                idx = int(idx)
                if dist <= max_dist_px and idx not in used_prev:
                    used_prev.add(idx)
                    cid = prev_ids[idx]

            if cid is None:
                cid = tracker["next_id"]
                tracker["next_id"] += 1

            assigned_ids.append(cid)
            assigned_centers.append(cen.copy())

        # Critical: keep only active/current blobs. This prevents unbounded growth
        # after many slider redraws.
        tracker["centers"] = assigned_centers
        tracker["ids"] = assigned_ids

        return assigned_ids

    def _draw_blob_labels(self, ax, blobs, ids, scale, prefix, edge_color, text_color="white"):
        """Draw tuner circles plus readable stable labels."""
        for (r, c, s), cid in zip(blobs[:MAX_DISPLAY_BLOBS], ids[:MAX_DISPLAY_BLOBS]):
            x = c / scale
            y = r / scale
            ax.add_patch(Circle(
                (x, y), max(2, s * 1.4 / scale),
                fill=False, edgecolor=edge_color, lw=1.2, alpha=0.88))
            ax.text(
                x, y, f"{prefix}{cid}",
                color=text_color, fontsize=6.5, fontweight="bold",
                ha="center", va="center", clip_on=True,
                path_effects=[pe.withStroke(linewidth=1.8, foreground="black")]
            )

    def _update(self):
        abs_thr_rna = self.otsu_rna * self.factor_rna
        abs_thr_mbnl = self.otsu_mbnl * self.factor_mbnl

        self._compute_preview_foci(abs_thr_rna, abs_thr_mbnl)

        roi = self.n_mask | self.c_mask

        tuner_panels = [
            dict(
                ax=self.ax_rna,
                channel=self.ch_rna,
                nuc_blobs=self._rna_nuc,
                cyto_blobs=self._rna_cyto,
                title=f"RNA chn2  factor={self.factor_rna:.2f}",
                nuc_tracker="rna_nuc",
                cyto_tracker="rna_cyto",
                nuc_prefix="R-N",
                cyto_prefix="R-C",
                nuc_color="#FFD700",
                cyto_color="#FF4444",
                nuc_text="#FFFF66",
                cyto_text="#FF7777",
            ),
            dict(
                ax=self.ax_mbnl,
                channel=self.ch_mbnl,
                nuc_blobs=self._mbnl_nuc,
                cyto_blobs=self._mbnl_cyto,
                title=f"MBNL1 chn3  factor={self.factor_mbnl:.2f}",
                nuc_tracker="mbnl_nuc",
                cyto_tracker="mbnl_cyto",
                nuc_prefix="M-N",
                cyto_prefix="M-C",
                nuc_color="#FFD700",
                cyto_color="#00FFFF",
                nuc_text="#FFFF66",
                cyto_text="#66FFFF",
            ),
        ]

        for panel in tuner_panels:
            ax = panel["ax"]
            ch = panel["channel"]
            nb = panel["nuc_blobs"]
            cb = panel["cyto_blobs"]
            title = panel["title"]

            ax.clear()
            scale = int(max(1, np.ceil(max(ch.shape) / Config.DISPLAY_MAX_DIM)))
            disp = display_channel(ch)
            disp[~roi] *= 0.12
            ddisp = downsample_for_display(disp, scale)
            dn = downsample_for_display(self.n_mask.astype(float), scale) > 0.5
            dc = downsample_for_display(self.c_mask.astype(float), scale) > 0.5
            ax.imshow(ddisp, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            # Faint ROI fill makes brush-added areas visible; contours alone can be hard to see.
            roi_fill = np.zeros((*ddisp.shape, 4), dtype=float)
            roi_fill[dc, :] = [1.0, 0.0, 1.0, 0.12]
            roi_fill[dn, :] = [0.0, 1.0, 1.0, 0.16]
            ax.imshow(roi_fill, interpolation="nearest")
            ax.contour(dn, levels=[0.5], colors="cyan", linewidths=1.2)
            ax.contour(dc, levels=[0.5], colors="magenta", linewidths=1.2)

            ids_n = self._assign_stable_ids(panel["nuc_tracker"], nb)
            ids_c = self._assign_stable_ids(panel["cyto_tracker"], cb)
            self._draw_blob_labels(
                ax, nb, ids_n, scale, panel["nuc_prefix"],
                panel["nuc_color"], text_color=panel["nuc_text"])
            self._draw_blob_labels(
                ax, cb, ids_c, scale, panel["cyto_prefix"],
                panel["cyto_color"], text_color=panel["cyto_text"])

            n_total = len(nb)
            c_total = len(cb)
            shown_n = min(n_total, MAX_DISPLAY_BLOBS)
            shown_c = min(c_total, MAX_DISPLAY_BLOBS)
            note = "" if (n_total <= MAX_DISPLAY_BLOBS and c_total <= MAX_DISPLAY_BLOBS) \
                else f"  [gösterilen: {shown_n}/{n_total}, {shown_c}/{c_total}]"

            ax.set_title(
                f"{title} — Nuc: {n_total} (sarı)  Cyto: {c_total}{note}",
                fontsize=9, fontweight="bold",
                color="white", backgroundcolor="#222")
            ax.axis("off")

        if bool(getattr(Config, "TUNER_QUICK_PREVIEW_ON_OPEN", False)):
            preview_mode = "QUICK PREVIEW"
        elif bool(getattr(Config, "TUNER_FAST_PREVIEW", False)) and self._preview_cache_ready:
            preview_mode = "FAST PREVIEW"
        else:
            preview_mode = "EXACT PREVIEW = FINAL"
        self.info.set_text(
            f"{preview_mode} | RNA factor={self.factor_rna:.2f}, MBNL1 factor={self.factor_mbnl:.2f} | "
            f"Abs threshold: RNA={abs_thr_rna:.4f} MBNL1={abs_thr_mbnl:.4f} | "
            f"RNA(nuc={len(self._rna_nuc)} cyto={len(self._rna_cyto)}) | "
            f"MBNL1(nuc={len(self._mbnl_nuc)} cyto={len(self._mbnl_cyto)})"
        )
        self.fig.canvas.draw_idle()

    def _offset_blobs_to_full_image(self, blobs):
        """Map tuner-crop blob coordinates back to full-image row/col coordinates."""
        blobs = np.asarray(blobs, dtype=float)
        if blobs.size == 0:
            return blobs.reshape((0, 3))
        out = blobs.copy()
        out[:, 0] += float(getattr(self, "_crop_r0", 0))
        out[:, 1] += float(getattr(self, "_crop_c0", 0))
        return out

    def _summarize_exact_counts(self, exact):
        """Small v34 diagnostic summary for exact detection output."""
        return {
            "rna_nuc": int(len(exact.get("rna_nuc", []))),
            "rna_cyto": int(len(exact.get("rna_cyto", []))),
            "mbnl_nuc": int(len(exact.get("mbnl_nuc", []))),
            "mbnl_cyto": int(len(exact.get("mbnl_cyto", []))),
        }

    def _exact_outputs_match(self, exact_a, exact_b, atol=1e-6):
        """Return True only if repeated exact detection yields identical counts and coordinates."""
        keys = ("rna_nuc", "rna_cyto", "mbnl_nuc", "mbnl_cyto")
        for key in keys:
            a = np.asarray(exact_a.get(key, []), dtype=float).reshape((-1, 3))
            b = np.asarray(exact_b.get(key, []), dtype=float).reshape((-1, 3))
            if a.shape != b.shape:
                return False
            if a.size and not np.allclose(a, b, atol=atol, rtol=0.0):
                return False
        return True

    def _confirm(self, event):
        abs_thr_rna = self.otsu_rna * self.factor_rna
        abs_thr_mbnl = self.otsu_mbnl * self.factor_mbnl

        # v40 FASTCONFIRM SAFE MODE: final quantification uses the same exact detect_foci()
        # path shown in the tuner. Optional repeat-check flags non-determinism.
        self._set_processing_title("Final exact detection hesaplanıyor...")
        exact = self._compute_exact_foci_for_confirm(abs_thr_rna, abs_thr_mbnl)
        exact_counts = self._summarize_exact_counts(exact)
        exact_repeat_counts = dict(exact_counts)
        exact_repeat_match = True

        if bool(getattr(Config, "DEBUG_RERUN_EXACT_DETECTION_CHECK", True)):
            exact_repeat = self._compute_exact_foci_for_confirm(abs_thr_rna, abs_thr_mbnl)
            exact_repeat_counts = self._summarize_exact_counts(exact_repeat)
            exact_repeat_match = self._exact_outputs_match(exact, exact_repeat)
            if not exact_repeat_match:
                print("⚠️ v34 DEBUG WARNING: repeated exact detection changed results!")
                print(f"    first : {exact_counts}")
                print(f"    second: {exact_repeat_counts}")

        if bool(getattr(Config, "DEBUG_PRINT_TUNER_COUNTS", True)):
            print("[v47 FAST TUNER EXACT FINAL DEBUG]")
            print(f"  RNA Otsu={self.otsu_rna:.6f} factor={self.factor_rna:.3f} abs={abs_thr_rna:.6f}")
            print(f"  MBNL1 Otsu={self.otsu_mbnl:.6f} factor={self.factor_mbnl:.3f} abs={abs_thr_mbnl:.6f}")
            print(f"  Exact counts: {exact_counts}")
            print(f"  Exact repeat match: {exact_repeat_match}")

        result = dict(
            factor_rna=self.factor_rna,
            factor_mbnl=self.factor_mbnl,
            factor=float(np.mean([self.factor_rna, self.factor_mbnl])),  # backwards-compatible summary only
            otsu_rna=self.otsu_rna,
            otsu_mbnl=self.otsu_mbnl,
            abs_thr_rna=abs_thr_rna,
            abs_thr_mbnl=abs_thr_mbnl,
            threshold_source=getattr(self, "threshold_source", "unknown"),
            safe_mode_v34=True,
            strict_mode_v35=True,
            tuner_preview_mode="EXACT_PREVIEW_EQUALS_FINAL_BALANCED_FILTERS",
            final_detection_mode="exact_detect_foci",
            exact_repeat_check_enabled=bool(getattr(Config, "DEBUG_RERUN_EXACT_DETECTION_CHECK", True)),
            exact_repeat_match=bool(exact_repeat_match),
            exact_counts_json=json.dumps(exact_counts, sort_keys=True),
            exact_repeat_counts_json=json.dumps(exact_repeat_counts, sort_keys=True),
            global_auto_abs_thr_rna=self.auto_abs_thresholds.get("RNA", np.nan),
            global_auto_abs_thr_mbnl=self.auto_abs_thresholds.get("MBNL1", np.nan),
            rna_nuc=self._offset_blobs_to_full_image(exact["rna_nuc"]),
            rna_cyto=self._offset_blobs_to_full_image(exact["rna_cyto"]),
            mbnl_nuc=self._offset_blobs_to_full_image(exact["mbnl_nuc"]),
            mbnl_cyto=self._offset_blobs_to_full_image(exact["mbnl_cyto"]),
        )
        plt.close(self.fig)
        self.on_confirm(result)

    def _cancel(self, event):
        plt.close(self.fig)
        self.on_confirm(None)


# ============================================================================
# MAIN GUI
# ============================================================================
class HybridAnalyzer:
    def __init__(self, lif_files, normalizer=None):
        self.lif_files = lif_files
        self.normalizer = normalizer
        self.current_lif_idx = 0
        self.current_img_idx = 0
        self.all_data = []
        self.all_foci_data = []
        self.batch_qc_rows = []
        self.locked_threshold_factors = None  # tuple: (rna_factor, mbnl1_factor)
        self.auto_abs_thresholds = getattr(normalizer, "auto_abs_thresholds", {}) if normalizer is not None else {}
        self.undo_stack = []

        self.nuc_poly = None
        self.cyto_poly = None
        self.mode = "NUCLEUS"
        self.last_results = None
        self.last_foci_rows = []
        self.auto_roi_meta = {}
        self.click_nucleus_mode = False
        self.brush_mode = None
        self.brush_dragging = False
        self._last_brush_mode_used = None
        self.brush_radius_um = Config.ROI_BRUSH_RADIUS_UM
        self.review_rows = []
        self._n_mask = None
        self._c_mask = None

        os.makedirs(Config.OVERLAY_DIR, exist_ok=True)

        self._build_ui()
        self._load_progress()

        # v44: explicit CLI start position overrides progress if provided.
        if getattr(Config, "START_LIF_INDEX", None) is not None:
            self.current_lif_idx = int(Config.START_LIF_INDEX)
        if getattr(Config, "START_IMAGE_INDEX", None) is not None:
            self.current_img_idx = int(Config.START_IMAGE_INDEX)
        if getattr(Config, "START_LIF_INDEX", None) is not None or getattr(Config, "START_IMAGE_INDEX", None) is not None:
            print(f"↻ v44 start override: LIF index={self.current_lif_idx}, image index={self.current_img_idx}")

        self._start_image_name_applied = False
        self.load_current()

    def _build_ui(self):
        self.fig = plt.figure(figsize=(20, 11))
        gs = self.fig.add_gridspec(2, 3, hspace=0.35, wspace=0.3,
                                   left=0.03, right=0.97, bottom=0.13, top=0.93)
        self.ax_main = self.fig.add_subplot(gs[:, 0:2])
        self.ax_hoechst = self.fig.add_subplot(gs[0, 2])
        self.ax_metrics = self.fig.add_subplot(gs[1, 2])
        self.ax_metrics.axis("off")

        by, bh = 0.01, 0.045
        self.btn_next = Button(plt.axes([0.80, by, 0.13, bh]), "KAYDET VE GEÇ", color="lightgreen")
        self.btn_auto = Button(plt.axes([0.66, by, 0.12, bh]), "AUTO ROI", color="#C7E9FF")
        self.btn_click = Button(plt.axes([0.53, by, 0.11, bh]), "NUC TIKLA", color="#D9D2FF")
        self.btn_reset = Button(plt.axes([0.40, by, 0.11, bh]), "SIFIRLA", color="orange")
        self.btn_undo = Button(plt.axes([0.27, by, 0.11, bh]), "GERİ AL", color="#FFB6C1")
        self.btn_excel = Button(plt.axes([0.03, by, 0.11, bh]), "EXCEL AÇ", color="#E8E8E8")

        # ROI correction brush controls. These are deliberately simple:
        # choose a mode, then click/drag on the image to add/remove pixels.
        by2 = 0.065
        self.btn_tuner = Button(plt.axes([0.84, by2, 0.10, bh]), "TUNER AÇ", color="#FFF3B0")
        # Polygon/lasso ROI editing for large corrections:
        # useful when the auto cytoplasm boundary must be cut away or neurites must be added.
        self.btn_cyto_poly_add = Button(plt.axes([0.03, by2, 0.10, bh]), "CYTO ÇİZ +", color="#F0ABFC")
        self.btn_cyto_poly_sub = Button(plt.axes([0.14, by2, 0.10, bh]), "CYTO ÇİZ -", color="#FBCFE8")
        self.btn_nuc_add = Button(plt.axes([0.27, by2, 0.075, bh]), "NUC +", color="#CFFAFE")
        self.btn_nuc_sub = Button(plt.axes([0.35, by2, 0.075, bh]), "NUC -", color="#E0F2FE")
        self.btn_cyto_add = Button(plt.axes([0.43, by2, 0.075, bh]), "CYTO +", color="#F5D0FE")
        self.btn_cyto_sub = Button(plt.axes([0.51, by2, 0.075, bh]), "CYTO -", color="#FCE7F3")
        self.btn_brush_off = Button(plt.axes([0.59, by2, 0.075, bh]), "FIRÇA OFF", color="#EEEEEE")
        self.brush_slider = Slider(
            plt.axes([0.68, by2 + 0.01, 0.13, 0.025]),
            "Fırça µm", 0.2, 3.0, valinit=self.brush_radius_um, valstep=0.1)

        self.btn_next.on_clicked(self.save_and_next)
        self.btn_auto.on_clicked(self.auto_roi)
        self.btn_click.on_clicked(self.enable_click_nucleus_mode)
        self.btn_reset.on_clicked(self.reset_ui)
        self.btn_undo.on_clicked(self.on_undo)
        self.btn_excel.on_clicked(self.open_excel)
        self.btn_tuner.on_clicked(self.open_threshold_tuner)
        self.btn_cyto_poly_add.on_clicked(lambda event: self.set_roi_lasso_mode("cyto_poly_add"))
        self.btn_cyto_poly_sub.on_clicked(lambda event: self.set_roi_lasso_mode("cyto_poly_sub"))
        self.btn_nuc_add.on_clicked(lambda event: self.set_brush_mode("nuc_add"))
        self.btn_nuc_sub.on_clicked(lambda event: self.set_brush_mode("nuc_sub"))
        self.btn_cyto_add.on_clicked(lambda event: self.set_brush_mode("cyto_add"))
        self.btn_cyto_sub.on_clicked(lambda event: self.set_brush_mode("cyto_sub"))
        self.btn_brush_off.on_clicked(lambda event: self.set_brush_mode(None))
        self.brush_slider.on_changed(self._on_brush_radius_changed)

        self.status_bar = self.fig.text(
            0.5, 0.97, "Hazırlanıyor...", ha="center", va="top",
            fontsize=11, fontweight="bold",
            bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.9))

        self.metrics_txt = self.ax_metrics.text(
            0.03, 0.99, "[ Nucleus çiz ]",
            transform=self.ax_metrics.transAxes,
            va="top", ha="left", fontsize=8, family="monospace",
            bbox=dict(boxstyle="round", facecolor="#EAEAEA", alpha=0.95))

        self.lasso = LassoSelector(self.ax_main, self.on_lasso_select, button=[1])
        self.fig.canvas.mpl_connect("button_press_event", self.on_canvas_click)
        self.fig.canvas.mpl_connect("motion_notify_event", self.on_canvas_motion)
        self.fig.canvas.mpl_connect("button_release_event", self.on_canvas_release)

    def _ask_resume_progress(self, progress):
        """
        Ask the user whether to resume from the saved progress file.
        Returns True = resume, False = start from beginning.
        """
        saved = progress.get("saved", "?")
        lif_i = progress.get("lif", 0)
        img_i = progress.get("img", 0)
        msg = (
            "Önceki analiz progress dosyası bulundu.\n\n"
            f"Kaydedilmiş image sayısı: {saved}\n"
            f"Devam edilecek pozisyon: LIF {lif_i}, image {img_i}\n\n"
            "Kaldığın yerden devam etmek ister misin?\n"
            "Hayır dersen baştan başlar ve yeni kayıtlar Excel'i yeniden yazar."
        )
        try:
            import tkinter as tk
            from tkinter import messagebox
            root = tk.Tk()
            root.withdraw()
            root.update()
            ans = messagebox.askyesnocancel("Progress bulundu", msg)
            root.destroy()
            if ans is None:
                raise SystemExit("Kullanıcı iptal etti.")
            return bool(ans)
        except SystemExit:
            raise
        except Exception:
            print("\n↻ Önceki progress bulundu.")
            print(msg)
            if bool(getattr(Config, "AUTO_RESUME_PROGRESS", True)):
                print("✓ v44 auto-resume açık: progress üzerinden devam ediliyor.")
                return True
            ans = input("Devam edilsin mi? [Y/n]: ").strip().lower()
            return ans not in ("n", "no", "hayir", "hayır")

    def _load_existing_workbook_rows(self):
        """
        Resume mode: load already-saved Excel rows into memory so the next save
        appends to the existing analysis instead of overwriting old rows.
        """
        path = get_output_path()
        if not os.path.exists(path):
            print("ℹ Excel dosyası bulunamadı; sadece progress index'ten devam edilecek.")
            return

        try:
            sheets = pd.read_excel(path, sheet_name=None, engine="openpyxl")
            if "Image_Summary" in sheets:
                self.all_data = sheets["Image_Summary"].replace({np.nan: None}).to_dict("records")
            if "Cluster_Level" in sheets:
                self.all_foci_data = sheets["Cluster_Level"].replace({np.nan: None}).to_dict("records")
            if "Batch_QC" in sheets:
                self.batch_qc_rows = sheets["Batch_QC"].replace({np.nan: None}).to_dict("records")
            print(
                f"✓ Mevcut Excel yüklendi: "
                f"{len(self.all_data)} image row, {len(self.all_foci_data)} cluster row"
            )
        except PermissionError:
            print("⚠ Excel açık olduğu için eski kayıtlar okunamadı. Excel'i kapatıp programı tekrar açman daha güvenli.")
        except Exception as exc:
            print(f"⚠ Eski Excel okunamadı: {exc}")

    def _load_progress(self):
        if not os.path.exists(Config.PROGRESS_FILE):
            return

        try:
            with open(Config.PROGRESS_FILE, "r", encoding="utf-8") as f:
                p = json.load(f)
        except Exception as exc:
            print(f"⚠ Progress dosyası okunamadı: {exc}")
            return

        if not self._ask_resume_progress(p):
            print("↻ Baştan başlatıldı.")
            self.current_lif_idx = 0
            self.current_img_idx = 0
            self.all_data = []
            self.all_foci_data = []
            self.batch_qc_rows = []
            return

        self.current_lif_idx = int(p.get("lif", 0) or 0)
        self.current_img_idx = int(p.get("img", 0) or 0)
        self._load_existing_workbook_rows()
        print(
            f"↻ Kaldığın yerden devam: LIF index={self.current_lif_idx}, "
            f"image index={self.current_img_idx}"
        )

    def _save_progress(self):
        payload = {
            "lif": int(self.current_lif_idx),
            "img": int(self.current_img_idx),
            "saved": int(len(self.all_data)),
            "output_file": get_output_path(),
            "lif_folder": Config.LIF_FOLDER,
            "ts": time.time(),
        }
        with open(Config.PROGRESS_FILE, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    def _raw_channel_dict(self):
        return {
            "Hoechst": getattr(self, "raw_hoechst", None),
            "EGFP": getattr(self, "raw_egfp", None),
            "RNA": getattr(self, "raw_rna", None),
            "MBNL1": getattr(self, "raw_mbnl", None),
        }

    def _read_channel_raw(self, img, idx, shape_hint=None):
        try:
            d = np.array(img.get_frame(c=idx)).astype(np.float32)
            if d.ndim == 3:
                d = d.max(axis=2)
            return d
        except Exception as exc:
            print(f"⚠ Kanal okunamadı c={idx}: {exc}")
            if shape_hint is None:
                raise
            return np.zeros(shape_hint, dtype=np.float32)

    def _read_channel(self, img, idx, ch_name, shape_hint=None):
        raw = self._read_channel_raw(img, idx, shape_hint)
        if self.normalizer is not None:
            return self.normalizer.apply(raw, ch_name)
        return norm(raw, Config.PERCENTILE_LOW, Config.PERCENTILE_HIGH)

    def load_current(self):
        if self.current_lif_idx >= len(self.lif_files):
            self.final_save()
            return

        lif_path = self.lif_files[self.current_lif_idx]
        lif = LifFile(lif_path)
        all_imgs = list(lif.get_iter_image())
        imgs = [im for im in all_imgs if image_name_passes_filter(im.name)]

        # v44: jump once to first image whose name contains START_IMAGE_NAME.
        if getattr(Config, "START_IMAGE_NAME", None) and not getattr(self, "_start_image_name_applied", False):
            needle = str(Config.START_IMAGE_NAME).lower()
            matches = [i for i, im in enumerate(imgs) if needle in str(im.name).lower()]
            if matches:
                self.current_img_idx = int(matches[0])
                print(f"↻ v44 image-name jump: {Config.START_IMAGE_NAME!r} -> image index {self.current_img_idx}")
            else:
                print(f"⚠ v44 image-name jump: {Config.START_IMAGE_NAME!r} bulunamadı; mevcut index kullanılacak.")
            self._start_image_name_applied = True

        end_idx = getattr(Config, "END_IMAGE_INDEX", None)
        if end_idx is not None and self.current_img_idx > int(end_idx):
            print(f"✓ v44 chunk bitti: image index {self.current_img_idx-1} sonrası durduruldu (end={end_idx}).")
            self.final_save()
            return

        if not imgs:
            print(f"⚠ {os.path.basename(lif_path)} içinde filtreye uyan image yok: "
                  f"{getattr(Config, 'IMAGE_NAME_REQUIRED_SUBSTRING', '')!r}")
            self.current_lif_idx += 1
            self.current_img_idx = 0
            self.load_current()
            return

        if self.current_img_idx >= len(imgs):
            self.current_lif_idx += 1
            self.current_img_idx = 0
            self.load_current()
            return

        img = imgs[self.current_img_idx]
        self.lif_file = os.path.basename(lif_path)
        self.image_id_in_lif = self.current_img_idx
        self.img_name = f"{self.lif_file}__{img.name}"
        self.pixel_size = 1.0 / img.scale[0] if img.scale[0] > 0 else 1.0

        self.raw_hoechst = self._read_channel_raw(img, Config.CH_HOECHST)
        shape = self.raw_hoechst.shape
        self.raw_egfp = self._read_channel_raw(img, Config.CH_EGFP, shape)
        self.raw_rna = self._read_channel_raw(img, Config.CH_RNA, shape)
        self.raw_mbnl = self._read_channel_raw(img, Config.CH_MBNL1, shape)

        if self.normalizer is not None:
            self.ch_hoechst = self.normalizer.apply(self.raw_hoechst, "Hoechst")
            self.ch_egfp = self.normalizer.apply(self.raw_egfp, "EGFP")
            self.ch_rna = self.normalizer.apply(self.raw_rna, "RNA")
            self.ch_mbnl = self.normalizer.apply(self.raw_mbnl, "MBNL1")
        else:
            self.ch_hoechst = norm(self.raw_hoechst, Config.PERCENTILE_LOW, Config.PERCENTILE_HIGH)
            self.ch_egfp = norm(self.raw_egfp, Config.PERCENTILE_LOW, Config.PERCENTILE_HIGH)
            self.ch_rna = norm(self.raw_rna, Config.PERCENTILE_LOW, Config.PERCENTILE_HIGH)
            self.ch_mbnl = norm(self.raw_mbnl, Config.PERCENTILE_LOW, Config.PERCENTILE_HIGH)

        # Full-resolution arrays are used for quantification.
        # GUI previews are downsampled + contrast-stretched to prevent Tk/Matplotlib freezing
        # and to make faint nuclei visible with global normalization.
        self.display_scale = int(max(1, np.ceil(max(shape) / Config.DISPLAY_MAX_DIM)))
        self.disp_hoechst = downsample_for_display(display_channel(self.ch_hoechst), self.display_scale)
        self.disp_egfp = downsample_for_display(display_channel(self.ch_egfp), self.display_scale)
        self.disp_rna = downsample_for_display(display_channel(self.ch_rna), self.display_scale)
        self.disp_mbnl = downsample_for_display(display_channel(self.ch_mbnl), self.display_scale)

        self.batch_qc_rows.append({
            "LIF_File": self.lif_file,
            "Image": self.img_name,
            "Image_Index_In_Filtered_LIF": self.image_id_in_lif,
            "Image_Filter": getattr(Config, "IMAGE_NAME_REQUIRED_SUBSTRING", ""),
            "Pixel_Size_um_per_px": float(self.pixel_size),
            "Normalization_Mode": Config.NORMALIZATION_MODE,
            "Mean_Hoechst_norm": float(np.mean(self.ch_hoechst)),
            "Mean_EGFP_norm": float(np.mean(self.ch_egfp)),
            "Mean_RNA_norm": float(np.mean(self.ch_rna)),
            "Mean_MBNL1_norm": float(np.mean(self.ch_mbnl)),
            "P99_RNA_norm": float(np.percentile(self.ch_rna, 99)),
            "P99_MBNL1_norm": float(np.percentile(self.ch_mbnl, 99)),
        })

        self.nuc_poly = None
        self.cyto_poly = None
        self._n_mask = None
        self._c_mask = None
        self.mode = "NUCLEUS"
        self.last_results = None
        self.last_foci_rows = []
        self.auto_roi_meta = {}
        self.click_nucleus_mode = False
        self.brush_mode = None
        self.brush_dragging = False
        self.roi_lasso_mode = None
        self.undo_stack = []

        self._set_status(
            f"{os.path.basename(lif_path)} ▶ {img.name} | "
            f"chn0 Hoechst, chn1 EGFP, chn2 RNA, chn3 MBNL1 | filter={Config.IMAGE_NAME_REQUIRED_SUBSTRING!r} | NÜKLEUSU ÇİZİN"
        )
        self._draw_main()
        self._update_metrics()



    def _on_brush_radius_changed(self, value):
        self.brush_radius_um = float(value)
        if self.brush_mode:
            self._set_status(f"Fırça modu: {self._brush_mode_label()} | yarıçap={self.brush_radius_um:.1f} µm")

    def _brush_mode_label(self):
        return {
            "nuc_add": "NUCLEUS EKLE",
            "nuc_sub": "NUCLEUS SİL",
            "cyto_add": "CYTOPLASM EKLE",
            "cyto_sub": "CYTOPLASM SİL",
            None: "Kapalı",
        }.get(self.brush_mode, str(self.brush_mode))

    def set_brush_mode(self, mode):
        self.brush_mode = mode
        self.brush_dragging = False
        self.roi_lasso_mode = None
        if mode is None:
            self._set_status("Fırça kapalı. Gerekirse NUC TIKLA/AUTO ROI kullanın veya TUNER AÇ ile devam edin.")
        else:
            self.click_nucleus_mode = False
            self.mode = "ROI_EDIT"
            self._set_status(
                f"Fırça modu: {self._brush_mode_label()} | "
                f"yarıçap={self.brush_radius_um:.1f} µm | "
                "sol tık/sürükle ile düzelt, sonra TUNER AÇ."
            )
        self._update_metrics()

    def set_roi_lasso_mode(self, mode):
        """
        Large ROI corrections with the lasso tool.
        CYTO ÇİZ +: draw around a missing cytoplasm/neurite region to add it.
        CYTO ÇİZ -: draw around a wrong cytoplasm region to remove it.
        """
        self.brush_mode = None
        self.brush_dragging = False
        self.click_nucleus_mode = False
        self.roi_lasso_mode = mode
        self.mode = "ROI_EDIT"
        label = "CYTOPLASM ÇİZEREK EKLE" if mode == "cyto_poly_add" else "CYTOPLASM ÇİZEREK SİL"
        self._set_status(
            f"{label}: sol tuşla bölgenin çevresini kapalı şekilde çiz. "
            "İşlem gerçek maskeye uygulanır; sonra gerekirse fırçayla ince düzelt ve TUNER AÇ."
        )
        self._update_metrics()

    def _apply_roi_lasso_edit(self, poly):
        if poly is None or len(poly) < 3:
            return False
        if self._n_mask is None:
            self._n_mask = np.zeros(self.ch_hoechst.shape, dtype=bool)
        if self._c_mask is None:
            self._c_mask = np.zeros(self.ch_hoechst.shape, dtype=bool)

        edit_mask = poly_to_mask(poly, self.ch_hoechst.shape)
        if not np.any(edit_mask):
            return False

        self.undo_stack.append(self._snapshot_roi_for_undo())

        if self.roi_lasso_mode == "cyto_poly_add":
            # Add cytoplasm but never overwrite nucleus.
            self._c_mask |= (edit_mask & ~self._n_mask)
            msg = "Çizilen bölge cytoplasm'a EKLENDİ. Eksik neuriteleri bu modla geniş alan olarak ekleyebilirsin."
        elif self.roi_lasso_mode == "cyto_poly_sub":
            # Hard erase: do not run cleanup/fill after subtracting.
            self._c_mask &= ~edit_mask
            msg = "Çizilen bölge cytoplasm'dan SİLİNDİ. Silinen alan otomatik geri doldurulmayacak."
        else:
            return False

        self._c_mask &= ~self._n_mask
        self._sync_polys_from_masks()
        self._draw_main()
        self._update_metrics()
        self._set_status(msg + " Mod aktif kalır; tekrar çizebilirsin veya FIRÇA OFF/TUNER AÇ.")
        return True

    def _snapshot_roi_for_undo(self):
        return (
            "ROI_EDIT",
            None if self.nuc_poly is None else self.nuc_poly.copy(),
            None if self.cyto_poly is None else self.cyto_poly.copy(),
            None if self._n_mask is None else self._n_mask.copy(),
            None if self._c_mask is None else self._c_mask.copy(),
        )

    def _sync_polys_from_masks(self):
        if self._n_mask is not None and np.any(self._n_mask):
            self.nuc_poly = mask_to_poly(self._n_mask)
        if self._c_mask is not None and np.any(self._c_mask):
            self.cyto_poly = mask_to_poly(self._n_mask | self._c_mask if self._n_mask is not None else self._c_mask)

    def _paint_roi_at_display_xy(self, xdata, ydata):
        if self.brush_mode is None:
            return False
        if xdata is None or ydata is None:
            return False
        if self._n_mask is None:
            self._n_mask = np.zeros(self.ch_hoechst.shape, dtype=bool)
        if self._c_mask is None:
            self._c_mask = np.zeros(self.ch_hoechst.shape, dtype=bool)

        scale = max(getattr(self, "display_scale", 1), 1)
        row = int(round(float(ydata) * scale))
        col = int(round(float(xdata) * scale))
        h, w = self._n_mask.shape
        if row < 0 or col < 0 or row >= h or col >= w:
            return False

        radius_px = max(2, int(round(self.brush_radius_um / max(self.pixel_size, 1e-9))))
        r0, r1 = max(0, row - radius_px), min(h, row + radius_px + 1)
        c0, c1 = max(0, col - radius_px), min(w, col + radius_px + 1)
        yy, xx = np.ogrid[r0:r1, c0:c1]
        disk_mask = (yy - row) ** 2 + (xx - col) ** 2 <= radius_px ** 2

        n_sub = self._n_mask[r0:r1, c0:c1]
        c_sub = self._c_mask[r0:r1, c0:c1]

        self._last_brush_mode_used = self.brush_mode

        if self.brush_mode == "nuc_add":
            n_sub[disk_mask] = True
            c_sub[disk_mask] = False
        elif self.brush_mode == "nuc_sub":
            # Erasing nucleus should also prevent cytoplasm from being auto-filled here.
            n_sub[disk_mask] = False
        elif self.brush_mode == "cyto_add":
            add_mask = disk_mask & (~n_sub)
            c_sub[add_mask] = True
        elif self.brush_mode == "cyto_sub":
            # Hard erase. This deliberately bypasses ROI cleanup on release by default,
            # because closing/cleanup can visually refill small erased cuts.
            c_sub[disk_mask] = False
        else:
            return False

        # Keep compartments mutually exclusive.
        self._c_mask &= ~self._n_mask
        return True

    def on_canvas_motion(self, event):
        if not self.brush_dragging or self.brush_mode is None:
            return
        if event.inaxes != self.ax_main:
            return
        if plt.get_current_fig_manager().toolbar.mode != "":
            return
        if self._paint_roi_at_display_xy(event.xdata, event.ydata):
            self._draw_main()
            self._update_metrics()

    def on_canvas_release(self, event):
        if not self.brush_dragging:
            return
        self.brush_dragging = False
        if self.brush_mode is not None:
            erase_mode = self._last_brush_mode_used in ("cyto_sub", "nuc_sub")
            should_clean = bool(getattr(Config, "CLEAN_MANUAL_ROI_AFTER_BRUSH", True))
            if erase_mode and not bool(getattr(Config, "CLEAN_MANUAL_ROI_AFTER_ERASE", False)):
                should_clean = False

            if should_clean:
                old_px = int(np.sum(self._c_mask)) if self._c_mask is not None else 0
                self._n_mask, self._c_mask = clean_manual_roi_masks(
                    self._n_mask, self._c_mask, self.pixel_size)
                new_px = int(np.sum(self._c_mask)) if self._c_mask is not None else 0
                if new_px < old_px:
                    self._set_status(
                        f"ROI temizlendi: bağlantısız/background cytoplasm adaları kaldırıldı "
                        f"({old_px-new_px:,} px).")
            elif erase_mode:
                self._set_status("Silme uygulandı. Kesilen alan otomatik doldurulmadı.")

            self._sync_polys_from_masks()
            self._draw_main()
            self._update_metrics()

    def open_threshold_tuner(self, event=None):
        if self._n_mask is None or self._c_mask is None or not np.any(self._n_mask) or not np.any(self._c_mask):
            self._set_status("TUNER açılamadı: önce nucleus ve cytoplasm ROI olmalı.")
            return
        if getattr(Config, "CLEAN_MANUAL_ROI_BEFORE_TUNER", True):
            self._n_mask, self._c_mask = clean_manual_roi_masks(
                self._n_mask, self._c_mask, self.pixel_size)
            self._sync_polys_from_masks()

        self.brush_mode = None
        self.brush_dragging = False
        self.roi_lasso_mode = None
        self.mode = "TUNING"
        self._set_status("Threshold penceresi açılıyor…")
        self._draw_main()
        plt.pause(0.1)
        ThresholdTuner(
            self.ch_rna, self.ch_mbnl,
            self._n_mask, self._c_mask,
            self.pixel_size, self._on_tuner_result,
            None if Config.USE_GLOBAL_AUTO_THRESHOLDS else (
                self.locked_threshold_factors if Config.LOCK_THRESHOLD_FACTOR_AFTER_FIRST_APPROVAL else None),
            self.auto_abs_thresholds if Config.USE_GLOBAL_AUTO_THRESHOLDS else None)

    def enable_click_nucleus_mode(self, event=None):
        """
        Expert-assisted automatic ROI:
        user clicks inside the desired nucleus; the tool finds that nucleus from Hoechst
        and estimates the cytoplasm/cell boundary from EGFP.
        """
        self.click_nucleus_mode = True
        self.mode = "CLICK_NUCLEUS"
        self._set_status("İstediğiniz hücrenin NÜKLEUSUNA tek tıklayın. Tool nucleus + cytoplasm ROI önerecek.")
        self._update_metrics()

    def on_canvas_click(self, event):
        if event.inaxes != self.ax_main:
            return
        if plt.get_current_fig_manager().toolbar.mode != "":
            return
        if event.xdata is None or event.ydata is None:
            return

        # Brush correction has priority over nucleus-click mode.
        if self.brush_mode is not None:
            self.undo_stack.append(self._snapshot_roi_for_undo())
            self.brush_dragging = True
            if self._paint_roi_at_display_xy(event.xdata, event.ydata):
                self._draw_main()
                self._update_metrics()
            return

        if not getattr(self, "click_nucleus_mode", False):
            return

        scale = max(getattr(self, "display_scale", 1), 1)
        row = float(event.ydata) * scale
        col = float(event.xdata) * scale
        self.click_nucleus_mode = False
        self.auto_roi_from_click(row, col)

    def auto_roi_from_click(self, row, col):
        n_mask, c_mask, meta = auto_segment_cell(
            self.ch_hoechst, self.ch_egfp, self.ch_rna, self.ch_mbnl,
            self.pixel_size, seed_rc=(row, col))
        self.auto_roi_meta = meta or {}

        if n_mask is None or c_mask is None:
            self.mode = "NUCLEUS"
            self._set_status(
                f"Tıklanan bölgede uygun nucleus bulunamadı: "
                f"{self.auto_roi_meta.get('AutoROI_Reason', 'unknown')}. "
                "NUC TIKLA ile tekrar deneyin veya manuel çizin."
            )
            self._update_metrics()
            return

        self.undo_stack.append(("NUCLEUS", self.nuc_poly, self.cyto_poly, self._n_mask, self._c_mask))
        self._n_mask = n_mask
        self._c_mask = c_mask
        self.nuc_poly = mask_to_poly(n_mask)
        self.cyto_poly = mask_to_poly(n_mask | c_mask)
        self.mode = "ROI_EDIT"
        self._draw_main()

        review, reasons, qc = compute_review_flags(
            self.ch_hoechst, self.ch_egfp, self.ch_rna, self.ch_mbnl, self._n_mask, self._c_mask,
            raw_channels=self._raw_channel_dict())
        msg = "Tıklanan nucleus üzerinden AUTO ROI önerildi"
        if review:
            msg += f" | REVIEW: {reasons}"
        if Config.AUTO_OPEN_TUNER_AFTER_ROI:
            msg += " | Threshold tuner açılıyor."
        else:
            msg += " | Gerekirse NUC+/NUC-/CYTO+/CYTO- fırçasıyla düzeltin, sonra TUNER AÇ."
        self._set_status(msg)
        self._update_metrics()
        plt.pause(0.1)

        if Config.AUTO_OPEN_TUNER_AFTER_ROI:
            self.open_threshold_tuner()


    def auto_roi(self, event=None):
        """
        Semi-automatic cell proposal.
        It does not silently save anything: it proposes ROI, opens threshold tuner,
        and marks suspicious images for review in Excel.
        """
        n_mask, c_mask, meta = auto_segment_cell(
            self.ch_hoechst, self.ch_egfp, self.ch_rna, self.ch_mbnl, self.pixel_size)
        self.auto_roi_meta = meta or {}

        if n_mask is None or c_mask is None:
            self._set_status(f"AUTO ROI başarısız: {self.auto_roi_meta.get('AutoROI_Reason', 'unknown')}. Manuel çizin.")
            self._update_metrics()
            return

        self.undo_stack.append(("NUCLEUS", self.nuc_poly, self.cyto_poly, self._n_mask, self._c_mask))
        self._n_mask = n_mask
        self._c_mask = c_mask
        self.nuc_poly = mask_to_poly(n_mask)
        self.cyto_poly = mask_to_poly(n_mask | c_mask)
        self.mode = "ROI_EDIT"
        self._draw_main()

        review, reasons, qc = compute_review_flags(
            self.ch_hoechst, self.ch_egfp, self.ch_rna, self.ch_mbnl, self._n_mask, self._c_mask,
            raw_channels=self._raw_channel_dict())
        msg = "AUTO ROI önerildi"
        if review:
            msg += f" | REVIEW: {reasons}"
        if Config.AUTO_OPEN_TUNER_AFTER_ROI:
            msg += " | Threshold tuner açılıyor."
        else:
            msg += " | Gerekirse NUC+/NUC-/CYTO+/CYTO- fırçasıyla düzeltin, sonra TUNER AÇ."
        self._set_status(msg)
        self._update_metrics()
        plt.pause(0.1)

        if Config.AUTO_OPEN_TUNER_AFTER_ROI:
            self.open_threshold_tuner()

    def on_lasso_select(self, verts):
        if self.brush_mode is not None:
            return
        if plt.get_current_fig_manager().toolbar.mode != "":
            return
        if len(verts) < 3:
            return

        poly = np.array(verts, dtype=float) * max(getattr(self, "display_scale", 1), 1)

        # v30: lasso-based ROI correction. This is for large edits where brush
        # correction is too slow: remove a wrong cytoplasm chunk or add missing neurites.
        if getattr(self, "roi_lasso_mode", None) is not None:
            self._apply_roi_lasso_edit(poly)
            return

        if self.mode == "NUCLEUS":
            self.undo_stack.append(("NUCLEUS", self.nuc_poly, self.cyto_poly,
                                    self._n_mask, self._c_mask))
            self.nuc_poly = poly
            self._n_mask = refine_nucleus_mask(poly_to_mask(poly, self.ch_hoechst.shape))
            self._c_mask = None
            self.mode = "CYTOPLASM"
            self._set_status("NÜKLEUS ✓ | SİTOPLAZMAYI / HÜCRE SINIRINI ÇİZİN")
            self._draw_main()
            self._update_metrics()

        elif self.mode == "CYTOPLASM":
            self.cyto_poly = poly
            c_full = poly_to_mask(poly, self.ch_hoechst.shape)
            self._c_mask = c_full & ~(self._n_mask if self._n_mask is not None
                                      else np.zeros(c_full.shape, bool))
            self.mode = "TUNING"
            self._set_status("Threshold penceresi açılıyor…")
            self._draw_main()
            plt.pause(0.1)

            ThresholdTuner(
                self.ch_rna, self.ch_mbnl,
                self._n_mask, self._c_mask,
                self.pixel_size, self._on_tuner_result,
                None if Config.USE_GLOBAL_AUTO_THRESHOLDS else (self.locked_threshold_factors if Config.LOCK_THRESHOLD_FACTOR_AFTER_FIRST_APPROVAL else None),
            self.auto_abs_thresholds if Config.USE_GLOBAL_AUTO_THRESHOLDS else None)

    def _on_tuner_result(self, result):
        if result is None:
            self.mode = "CYTOPLASM"
            self._set_status("İptal — sitoplazmayı tekrar çizin")
            return

        if ((not Config.USE_GLOBAL_AUTO_THRESHOLDS) and
                Config.LOCK_THRESHOLD_FACTOR_AFTER_FIRST_APPROVAL and
                self.locked_threshold_factors is None):
            self.locked_threshold_factors = (float(result["factor_rna"]), float(result["factor_mbnl"]))
            print(
                f"🔒 Threshold factorleri kilitlendi: "
                f"RNA={self.locked_threshold_factors[0]:.3f}x, "
                f"MBNL1={self.locked_threshold_factors[1]:.3f}x"
            )

        print("⏳ ONAYLA sonrası: coloc metrics hesaplanıyor...", flush=True)
        nuc_c = coloc_metrics(
            self.ch_rna, self.ch_mbnl, self._n_mask,
            result["abs_thr_rna"], result["abs_thr_mbnl"])
        cyto_c = coloc_metrics(
            self.ch_rna, self.ch_mbnl, self._c_mask,
            result["abs_thr_rna"], result["abs_thr_mbnl"])

        nuc_cluster_c = cluster_coloc_summary(
            result["rna_nuc"], result["mbnl_nuc"], self.pixel_size)
        cyto_cluster_c = cluster_coloc_summary(
            result["rna_cyto"], result["mbnl_cyto"], self.pixel_size)

        nR = _blob_count(result["rna_nuc"])
        nM = _blob_count(result["mbnl_nuc"])
        cR = _blob_count(result["rna_cyto"])
        cM = _blob_count(result["mbnl_cyto"])

        print("⏳ ONAYLA sonrası: cluster-level tablo hazırlanıyor...", flush=True)
        self.last_foci_rows = []
        self.last_foci_rows += quantify_foci_fast(
            self.ch_rna, result["rna_nuc"], self._n_mask, self.pixel_size,
            self.img_name, "RNA", "Nucleus", result["mbnl_nuc"])
        self.last_foci_rows += quantify_foci_fast(
            self.ch_rna, result["rna_cyto"], self._c_mask, self.pixel_size,
            self.img_name, "RNA", "Cytoplasm", result["mbnl_cyto"])
        self.last_foci_rows += quantify_foci_fast(
            self.ch_mbnl, result["mbnl_nuc"], self._n_mask, self.pixel_size,
            self.img_name, "MBNL1", "Nucleus", result["rna_nuc"])
        self.last_foci_rows += quantify_foci_fast(
            self.ch_mbnl, result["mbnl_cyto"], self._c_mask, self.pixel_size,
            self.img_name, "MBNL1", "Cytoplasm", result["rna_cyto"])

        overlay_file = os.path.join(Config.OVERLAY_DIR, safe_name(self.img_name) + "_overlay.png")
        print("⏳ ONAYLA sonrası: overlay PNG kaydediliyor...", flush=True)
        try:
            save_cluster_overlay(
                overlay_file,
                self.ch_hoechst, self.ch_egfp, self.ch_rna, self.ch_mbnl,
                self._n_mask, self._c_mask, result)
        except Exception as exc:
            print(f"⚠ Overlay kaydedilemedi: {exc}")
            overlay_file = ""

        review_needed, review_reasons, qc_extra = compute_review_flags(
            self.ch_hoechst, self.ch_egfp, self.ch_rna, self.ch_mbnl,
            self._n_mask, self._c_mask, result, raw_channels=self._raw_channel_dict())

        if not bool(result.get("exact_repeat_match", True)):
            review_needed = True
            extra_reason = "exact detection repeat mismatch"
            review_reasons = (review_reasons + "; " + extra_reason).strip("; ") if review_reasons else extra_reason

        self.last_results = {
            "LIF_File": self.lif_file,
            "Image_Index_In_LIF": self.image_id_in_lif,
            "Image": self.img_name,
            "Overlay_File": overlay_file,
            "Pixel_Size_um_per_px": float(self.pixel_size),
            "Channel_Map": "chn0=Hoechst; chn1=EGFP; chn2=RNA; chn3=MBNL1",
            "Normalization_Mode": Config.NORMALIZATION_MODE,
            "Background_Subtract": Config.BACKGROUND_SUBTRACT,
            "ROI_Mode": self.auto_roi_meta.get("AutoROI_Status", "manual") if self.auto_roi_meta else "manual",
            "Review_Needed": review_needed,
            "Review_Reasons": review_reasons,
            "Locked_Threshold_Factor_Mode": Config.LOCK_THRESHOLD_FACTOR_AFTER_FIRST_APPROVAL,
                "Use_Global_Auto_Thresholds": Config.USE_GLOBAL_AUTO_THRESHOLDS,
                "Auto_Threshold_Method": Config.AUTO_THRESHOLD_METHOD,

            "Otsu_RNA": round(result["otsu_rna"], 5),
            "Otsu_MBNL1": round(result["otsu_mbnl"], 5),
            "Threshold_Factor": round(result["factor"], 3),  # mean of RNA/MBNL1 factors; kept for old spreadsheets
            "Threshold_Factor_RNA": round(result["factor_rna"], 3),
            "Threshold_Factor_MBNL1": round(result["factor_mbnl"], 3),
            "Threshold_Source": result.get("threshold_source", "unknown"),
            "Analysis_Version": "v45",
            "Safe_Mode_v34": bool(result.get("safe_mode_v34", False)),
            "Tuner_Preview_Mode": result.get("tuner_preview_mode", "unknown"),
            "Final_Detection_Mode": result.get("final_detection_mode", "unknown"),
            "Exact_Repeat_Check_Enabled": bool(result.get("exact_repeat_check_enabled", False)),
            "Exact_Repeat_Match": bool(result.get("exact_repeat_match", True)),
            "Exact_Counts_JSON": result.get("exact_counts_json", ""),
            "Exact_Repeat_Counts_JSON": result.get("exact_repeat_counts_json", ""),
            "GlobalAutoAbsThreshold_RNA": result.get("global_auto_abs_thr_rna", np.nan),
            "GlobalAutoAbsThreshold_MBNL1": result.get("global_auto_abs_thr_mbnl", np.nan),
            "AbsThreshold_RNA": round(result["abs_thr_rna"], 5),
            "AbsThreshold_MBNL1": round(result["abs_thr_mbnl"], 5),
            "Cluster_Coloc_Distance_um": Config.COLOC_DISTANCE_UM,

            "Nucleus_px": int(np.sum(self._n_mask)),
            "Nucleus_um2": float(np.sum(self._n_mask) * self.pixel_size ** 2),
            "Nucleus_Hoechst_mean": float(np.mean(self.ch_hoechst[self._n_mask])),
            "Nucleus_EGFP_mean": float(np.mean(self.ch_egfp[self._n_mask])),
            "Nucleus_RNA_mean": nuc_c["RNA_mean"],
            "Nucleus_MBNL1_mean": nuc_c["MBNL1_mean"],
            "Nucleus_Pearson": nuc_c["Pearson"],
            "Nucleus_Manders_RNA_in_MBNL1_M1": nuc_c["M1"],
            "Nucleus_Manders_MBNL1_in_RNA_M2": nuc_c["M2"],
            "Nucleus_RNA_positive_px": nuc_c["RNA_positive_px"],
            "Nucleus_MBNL1_positive_px": nuc_c["MBNL1_positive_px"],
            "Nucleus_Coloc_positive_px": nuc_c["Coloc_positive_px"],
            "Nucleus_Coloc_fraction_of_ROI_px": nuc_c["Coloc_fraction_of_ROI_px"],
            "Nucleus_Coloc_fraction_of_RNA_positive_px": nuc_c["Coloc_fraction_of_RNA_positive_px"],
            "Nucleus_Coloc_fraction_of_MBNL1_positive_px": nuc_c["Coloc_fraction_of_MBNL1_positive_px"],
            "Nucleus_RNA_Foci": nR,
            "Nucleus_MBNL1_Foci": nM,
            "Nucleus_RNA_coloc_cluster_count": nuc_cluster_c["RNA_coloc_count"],
            "Nucleus_MBNL1_coloc_cluster_count": nuc_cluster_c["MBNL1_coloc_count"],
            "Nucleus_RNA_coloc_cluster_fraction": nuc_cluster_c["RNA_coloc_fraction"],
            "Nucleus_MBNL1_coloc_cluster_fraction": nuc_cluster_c["MBNL1_coloc_fraction"],
            "Nucleus_RNA_to_MBNL1_mean_NN_um": nuc_cluster_c["RNA_to_MBNL1_mean_NN_um"],
            "Nucleus_MBNL1_to_RNA_mean_NN_um": nuc_cluster_c["MBNL1_to_RNA_mean_NN_um"],

            "Cytoplasm_px": int(np.sum(self._c_mask)),
            "Cytoplasm_um2": float(np.sum(self._c_mask) * self.pixel_size ** 2),
            "Cytoplasm_EGFP_mean": float(np.mean(self.ch_egfp[self._c_mask])),
            "Cytoplasm_RNA_mean": cyto_c["RNA_mean"],
            "Cytoplasm_MBNL1_mean": cyto_c["MBNL1_mean"],
            "Cytoplasm_Pearson": cyto_c["Pearson"],
            "Cytoplasm_Manders_RNA_in_MBNL1_M1": cyto_c["M1"],
            "Cytoplasm_Manders_MBNL1_in_RNA_M2": cyto_c["M2"],
            "Cytoplasm_RNA_positive_px": cyto_c["RNA_positive_px"],
            "Cytoplasm_MBNL1_positive_px": cyto_c["MBNL1_positive_px"],
            "Cytoplasm_Coloc_positive_px": cyto_c["Coloc_positive_px"],
            "Cytoplasm_Coloc_fraction_of_ROI_px": cyto_c["Coloc_fraction_of_ROI_px"],
            "Cytoplasm_Coloc_fraction_of_RNA_positive_px": cyto_c["Coloc_fraction_of_RNA_positive_px"],
            "Cytoplasm_Coloc_fraction_of_MBNL1_positive_px": cyto_c["Coloc_fraction_of_MBNL1_positive_px"],
            "Cytoplasm_RNA_Foci": cR,
            "Cytoplasm_MBNL1_Foci": cM,
            "Cytoplasm_RNA_coloc_cluster_count": cyto_cluster_c["RNA_coloc_count"],
            "Cytoplasm_MBNL1_coloc_cluster_count": cyto_cluster_c["MBNL1_coloc_count"],
            "Cytoplasm_RNA_coloc_cluster_fraction": cyto_cluster_c["RNA_coloc_fraction"],
            "Cytoplasm_MBNL1_coloc_cluster_fraction": cyto_cluster_c["MBNL1_coloc_fraction"],
            "Cytoplasm_RNA_to_MBNL1_mean_NN_um": cyto_cluster_c["RNA_to_MBNL1_mean_NN_um"],
            "Cytoplasm_MBNL1_to_RNA_mean_NN_um": cyto_cluster_c["MBNL1_to_RNA_mean_NN_um"],
        }
        self.last_results.update(self.auto_roi_meta)
        self.last_results.update(qc_extra)

        if review_needed:
            self.review_rows.append({
                "LIF_File": self.lif_file,
                "Image": self.img_name,
                "Image_Index_In_LIF": self.image_id_in_lif,
                "Overlay_File": overlay_file,
                "Review_Reasons": review_reasons,
            })

        print("✓ ONAYLA tamamlandı. Ana pencerede KAYDET VE GEÇ'e basabilirsiniz.", flush=True)
        self.mode = "DONE"
        self._set_status(
            f"✓ Nuc RNA:{nR} MBNL1:{nM} | Cyto RNA:{cR} MBNL1:{cM} | "
            f"Cluster rows:{len(self.last_foci_rows)} | "
            f"{'REVIEW: '+review_reasons if review_needed else 'QC OK'} | KAYDET VE GEÇ"
        )
        self._update_metrics()

    def on_undo(self, event):
        if not self.undo_stack:
            return
        tag, np_, cp_, nm_, cm_ = self.undo_stack.pop()
        self.nuc_poly = np_
        self.cyto_poly = cp_
        self._n_mask = nm_
        self._c_mask = cm_
        self.mode = tag
        self.last_results = None
        self.last_foci_rows = []
        self._set_status(f"↶ Geri — {tag}")
        self._draw_main()
        self._update_metrics()

    def reset_ui(self, event):
        self.nuc_poly = None
        self.cyto_poly = None
        self._n_mask = None
        self._c_mask = None
        self.mode = "NUCLEUS"
        self.last_results = None
        self.last_foci_rows = []
        self.auto_roi_meta = {}
        self.click_nucleus_mode = False
        self.brush_mode = None
        self.brush_dragging = False
        self.roi_lasso_mode = None
        self.undo_stack = []
        self._set_status("SIFIRLANDI")
        self._draw_main()
        self._update_metrics()

    def _draw_main(self):
        # UI-only RGB preview: RNA red, MBNL1 green, Hoechst blue.
        # Quantification remains full-resolution; this display is downsampled for speed.
        rgb = np.stack([self.disp_rna, self.disp_mbnl, self.disp_hoechst], axis=-1)

        self.ax_main.clear()
        self.ax_main.imshow(rgb, aspect="equal", interpolation="nearest")
        # Prefer current masks for display, so brush edits are visible immediately.
        scale = getattr(self, "display_scale", 1)
        shown_any = False
        dn = downsample_mask_for_display(self._n_mask, scale)
        dc = downsample_mask_for_display((self._n_mask | self._c_mask) if self._c_mask is not None else None, scale)
        try:
            # Faint ROI fill shows manual brush additions/deletions; quantification still uses full-res masks.
            if dc is not None and np.any(dc):
                fill = np.zeros((*rgb.shape[:2], 4), dtype=float)
                fill[dc, :] = [1.0, 0.0, 1.0, 0.18]
                if dn is not None and np.any(dn):
                    fill[dn, :] = [0.0, 1.0, 1.0, 0.22]
                self.ax_main.imshow(fill, interpolation="nearest")
            if dn is not None and np.any(dn):
                self.ax_main.contour(dn.astype(float), levels=[0.5], colors=["cyan"], linewidths=2.5)
                shown_any = True
            if dc is not None and np.any(dc):
                self.ax_main.contour(dc.astype(float), levels=[0.5], colors=["magenta"], linewidths=2.5)
                shown_any = True
        except Exception:
            for poly, color, lbl in [(self.nuc_poly, "cyan", "Nucleus"),
                                      (self.cyto_poly, "magenta", "Cell/Cytoplasm outline")]:
                dpoly = poly_full_to_display(poly, scale)
                if dpoly is not None:
                    self.ax_main.add_patch(plt.Polygon(
                        dpoly, fill=False, edgecolor=color, lw=2.5, label=lbl))
                    shown_any = True
        if shown_any:
            self.ax_main.plot([], [], color="cyan", lw=2.5, label="Nucleus")
            self.ax_main.plot([], [], color="magenta", lw=2.5, label="Cell/Cytoplasm outline")
            self.ax_main.legend(loc="upper right", fontsize=8, framealpha=0.7)
        self.ax_main.set_title(
            f"Composite preview: RNA=red, MBNL1=green, Hoechst=blue | display 1/{getattr(self, 'display_scale', 1)}",
            fontsize=10)
        self.ax_main.axis("off")

        self.ax_hoechst.clear()
        self.ax_hoechst.imshow(self.disp_hoechst, cmap="gray", aspect="equal", interpolation="nearest")
        scale = getattr(self, "display_scale", 1)
        dn = downsample_mask_for_display(self._n_mask, scale)
        dc = downsample_mask_for_display((self._n_mask | self._c_mask) if self._c_mask is not None else None, scale)
        try:
            if dn is not None and np.any(dn):
                self.ax_hoechst.contour(dn.astype(float), levels=[0.5], colors=["c"], linewidths=1.5)
            if dc is not None and np.any(dc):
                self.ax_hoechst.contour(dc.astype(float), levels=[0.5], colors=["m"], linewidths=1.5)
        except Exception:
            for poly, c in [(self.nuc_poly, "c"), (self.cyto_poly, "m")]:
                dpoly = poly_full_to_display(poly, scale)
                if dpoly is not None:
                    self.ax_hoechst.plot(dpoly[:, 0], dpoly[:, 1], c + "-", lw=1.5)
        self.ax_hoechst.set_title("Hoechst chn0 preview", fontsize=9)
        self.ax_hoechst.axis("off")

        self.fig.canvas.draw_idle()

    def _set_status(self, msg):
        self.status_bar.set_text(msg)
        self.fig.canvas.draw_idle()

    def _update_metrics(self):
        lines = ["═" * 42, "  REAL-TIME METRICS", "═" * 42,
                 "  chn0 Hoechst | chn1 EGFP | chn2 RNA | chn3 MBNL1",
                 "  NUC TIKLA = seçili hücre; AUTO ROI = merkezdeki hücre; SIFIRLA = manuel"]
        if self._n_mask is not None:
            px = int(np.sum(self._n_mask))
            lines += [
                "", "── NUCLEUS ───────────────────────────",
                f"  Pixels       : {px:>12,}",
                f"  Area (µm²)   : {px * self.pixel_size ** 2:>12.2f}",
                f"  Mean Hoechst : {np.mean(self.ch_hoechst[self._n_mask]):>12.4f}",
                f"  Mean EGFP    : {np.mean(self.ch_egfp[self._n_mask]):>12.4f}",
                f"  Mean RNA     : {np.mean(self.ch_rna[self._n_mask]):>12.4f}",
                f"  Mean MBNL1   : {np.mean(self.ch_mbnl[self._n_mask]):>12.4f}",
            ]
        if self._c_mask is not None:
            px = int(np.sum(self._c_mask))
            lines += [
                "", "── CYTOPLASM ─────────────────────────",
                f"  Pixels       : {px:>12,}",
                f"  Area (µm²)   : {px * self.pixel_size ** 2:>12.2f}",
                f"  Mean EGFP    : {np.mean(self.ch_egfp[self._c_mask]):>12.4f}",
                f"  Mean RNA     : {np.mean(self.ch_rna[self._c_mask]):>12.4f}",
                f"  Mean MBNL1   : {np.mean(self.ch_mbnl[self._c_mask]):>12.4f}",
            ]
        if self.last_results is not None:
            r = self.last_results
            lines += [
                "", "── RESULTS ───────────────────────────",
                f"  Otsu factor  : {r.get('Threshold_Factor', 1):>8.2f}x",
                f"  Cluster rows : {len(self.last_foci_rows):>8}",
                f"  Review needed: {str(r.get('Review_Needed', False)):>8}",
                f"  ROI mode     : {str(r.get('ROI_Mode', 'manual')):>8}",
                "", "  [ NUCLEUS ]",
                f"    Pearson    : {r.get('Nucleus_Pearson', 0):>8.4f}",
                f"    M1 / M2    : {r.get('Nucleus_Manders_RNA_in_MBNL1_M1', 0):>6.3f} / "
                f"{r.get('Nucleus_Manders_MBNL1_in_RNA_M2', 0):>6.3f}",
                f"    RNA foci   : {r.get('Nucleus_RNA_Foci', 0):>8}",
                f"    MBNL1 foci : {r.get('Nucleus_MBNL1_Foci', 0):>8}",
                f"    RNA coloc% : {100*r.get('Nucleus_RNA_coloc_cluster_fraction', 0):>7.2f}",
                "", "  [ CYTOPLASM ]",
                f"    Pearson    : {r.get('Cytoplasm_Pearson', 0):>8.4f}",
                f"    M1 / M2    : {r.get('Cytoplasm_Manders_RNA_in_MBNL1_M1', 0):>6.3f} / "
                f"{r.get('Cytoplasm_Manders_MBNL1_in_RNA_M2', 0):>6.3f}",
                f"    RNA foci   : {r.get('Cytoplasm_RNA_Foci', 0):>8}",
                f"    MBNL1 foci : {r.get('Cytoplasm_MBNL1_Foci', 0):>8}",
                f"    RNA coloc% : {100*r.get('Cytoplasm_RNA_coloc_cluster_fraction', 0):>7.2f}",
            ]
        lines += ["", "─" * 42, f"  Kaydedilen image : {len(self.all_data):>6}",
                  f"  Kaydedilen foci  : {len(self.all_foci_data):>6}"]
        self.metrics_txt.set_text("\n".join(lines))
        self.ax_metrics.axis("off")
        self.fig.canvas.draw_idle()

    def _record_signature(self, rec):
        """
        Stable duplicate check for rows that may come from an older workbook
        without Analysis_Row_ID. This prevents the same row from being written
        twice when we merge in-memory rows with rows already present in Excel.
        """
        clean = {}
        for k, v in dict(rec).items():
            if pd.isna(v) if not isinstance(v, (list, dict, tuple)) else False:
                clean[k] = None
            else:
                clean[k] = v
        try:
            return json.dumps(clean, sort_keys=True, default=str, ensure_ascii=False)
        except Exception:
            return str(sorted(clean.items()))

    def _merge_records(self, existing_records, new_records, id_col="Analysis_Row_ID"):
        """
        Append-safe merge.

        Priority:
        1. If Analysis_Row_ID exists, use it as the unique key.
        2. For older rows without IDs, use a full-row signature to avoid exact duplicates.
        """
        merged = []
        seen_ids = set()
        seen_signatures = set()

        for rec in list(existing_records or []) + list(new_records or []):
            if rec is None:
                continue
            rec = dict(rec)
            rid = rec.get(id_col, None)
            if rid is not None and str(rid).strip() and str(rid).lower() != "nan":
                rid = str(rid)
                if rid in seen_ids:
                    continue
                seen_ids.add(rid)
                merged.append(rec)
                continue

            sig = self._record_signature(rec)
            if sig in seen_signatures:
                continue
            seen_signatures.add(sig)
            merged.append(rec)

        return merged

    def _load_existing_excel_for_append(self):
        """
        Read the current output workbook right before writing, then merge with
        in-memory data. This guarantees append behavior even if the program was
        restarted or self.all_data contains only the current row.
        """
        existing = {"Image_Summary": [], "Cluster_Level": [], "Batch_QC": []}
        path = get_output_path()
        if not os.path.exists(path):
            return existing

        try:
            sheets = pd.read_excel(path, sheet_name=None, engine="openpyxl")
            for sheet in existing:
                if sheet in sheets:
                    existing[sheet] = sheets[sheet].replace({np.nan: None}).to_dict("records")
        except PermissionError:
            raise
        except Exception as exc:
            print(f"⚠ Var olan Excel append için okunamadı, sadece bellekteki veriler yazılacak: {exc}")

        return existing


    def _journal_paths(self):
        """Fast append-only CSV paths next to the selected Excel file."""
        base = os.path.splitext(get_output_path())[0]
        return base + "_Image_Summary_live.csv", base + "_Cluster_Level_live.csv"

    def _append_csv_journal(self, image_rows=None, foci_rows=None):
        """
        v31 fast save path. CSV append is much faster than rewriting a multi-sheet
        Excel workbook and prevents the GUI from freezing after every cell.
        """
        if not getattr(Config, "CSV_JOURNAL_EVERY_SAVE", True):
            return
        img_csv, foc_csv = self._journal_paths()
        image_rows = image_rows or []
        foci_rows = foci_rows or []

        if image_rows:
            df = pd.DataFrame(image_rows)
            df.to_csv(img_csv, mode="a", header=not os.path.exists(img_csv), index=False, encoding="utf-8-sig")
        if foci_rows:
            df = pd.DataFrame(foci_rows)
            df.to_csv(foc_csv, mode="a", header=not os.path.exists(foc_csv), index=False, encoding="utf-8-sig")

    def _write_excel(self):
        """
        Incremental append-safe Excel writer.

        The workbook is still rewritten after each save, but before writing it
        first reads existing rows from disk and merges them with the current
        in-memory rows. This prevents the common 'Excel stays at one row' issue.
        """
        if not self.all_data:
            return False

        existing = self._load_existing_excel_for_append()

        image_rows = self._merge_records(existing.get("Image_Summary", []), self.all_data, "Analysis_Row_ID")
        foci_rows = self._merge_records(existing.get("Cluster_Level", []), self.all_foci_data, "Cluster_Row_ID")
        qc_rows = self._merge_records(existing.get("Batch_QC", []), self.batch_qc_rows, "QC_Row_ID")

        # Keep merged rows in memory so the live counter and later saves are consistent.
        self.all_data = image_rows
        self.all_foci_data = foci_rows
        self.batch_qc_rows = qc_rows

        with pd.ExcelWriter(get_output_path(), engine="openpyxl") as writer:
            pd.DataFrame(image_rows).to_excel(writer, sheet_name="Image_Summary", index=False)

            if foci_rows:
                pd.DataFrame(foci_rows).to_excel(writer, sheet_name="Cluster_Level", index=False)

            if qc_rows:
                pd.DataFrame(qc_rows).to_excel(writer, sheet_name="Batch_QC", index=False)

            review_df = pd.DataFrame([r for r in image_rows if bool(r.get("Review_Needed", False))])
            if not review_df.empty:
                review_cols = [c for c in ["Analysis_Row_ID", "LIF_File", "Image_Index_In_LIF", "Image", "Overlay_File",
                                           "Review_Reasons", "ROI_Mode", "AutoROI_Method",
                                           "QC_Cyto_to_Nuc_area_ratio", "QC_RNA_p99", "QC_MBNL1_p99",
                                           "QC_Total_Foci"] if c in review_df.columns]
                review_df[review_cols].to_excel(writer, sheet_name="Review_Queue", index=False)

            df_sum = pd.DataFrame(image_rows)
            agg_cols = {
                "Image": "count",
                "Nucleus_RNA_Foci": "mean",
                "Nucleus_MBNL1_Foci": "mean",
                "Cytoplasm_RNA_Foci": "mean",
                "Cytoplasm_MBNL1_Foci": "mean",
                "Nucleus_Pearson": "mean",
                "Cytoplasm_Pearson": "mean",
                "Threshold_Factor_RNA": "mean",
                "Threshold_Factor_MBNL1": "mean",
                "AbsThreshold_RNA": "mean",
                "AbsThreshold_MBNL1": "mean",
            }
            agg_cols = {k: v for k, v in agg_cols.items() if k in df_sum.columns}
            if "LIF_File" in df_sum.columns and agg_cols:
                lif_summary = df_sum.groupby("LIF_File", dropna=False).agg(agg_cols).reset_index()
                if "Image" in lif_summary.columns:
                    lif_summary = lif_summary.rename(columns={"Image": "N_images"})
                lif_summary.to_excel(writer, sheet_name="LIF_Summary", index=False)

            if self.normalizer is not None and getattr(self.normalizer, "qc_rows", None):
                pd.DataFrame(self.normalizer.qc_rows).to_excel(writer, sheet_name="Global_Norm_Refs", index=False)

            if self.normalizer is not None and getattr(self.normalizer, "auto_threshold_rows", None):
                pd.DataFrame(self.normalizer.auto_threshold_rows).to_excel(writer, sheet_name="Global_Auto_Thresholds", index=False)

            method = pd.DataFrame([{
                "Version": "v40.0 FASTCONFIRM",
                "Channel_Map": "chn0=Hoechst; chn1=EGFP; chn2=RNA; chn3=MBNL1",
                "Normalization_Mode": Config.NORMALIZATION_MODE,
                "Background_Subtract": Config.BACKGROUND_SUBTRACT,
                "Locked_Threshold_Factor_Mode": Config.LOCK_THRESHOLD_FACTOR_AFTER_FIRST_APPROVAL,
                "Use_Global_Auto_Thresholds": Config.USE_GLOBAL_AUTO_THRESHOLDS,
                "Auto_Threshold_Method": Config.AUTO_THRESHOLD_METHOD,
                "Threshold_RNA": "v40 FASTCONFIRM: ROI-local Otsu x approved RNA factor; global auto thresholds disabled by default",
                "Threshold_MBNL1": "v40 FASTCONFIRM: ROI-local Otsu x approved MBNL1 factor; global auto thresholds disabled by default",
                "Threshold_Factor_note": "Use Threshold_Factor_RNA and Threshold_Factor_MBNL1 for analysis; Threshold_Factor is legacy average only.",
                "Pixel_coloc": "Nucleus and cytoplasm separately; Pearson and Manders using approved RNA/MBNL1 thresholds",
                "Cluster_coloc": f"Nucleus and cytoplasm separately; nearest-neighbor distance <= {Config.COLOC_DISTANCE_UM} µm",
                "Overlay_folder": Config.OVERLAY_DIR,
                "Cross_LIF_outputs": "LIF_File columns, Batch_QC, LIF_Summary, Global_Norm_Refs",
                "Auto_ROI": "Click selected nucleus; Hoechst nucleus + EGFP/cell boundary proposal; user can edit masks before saving",
                "Image_Filter": getattr(Config, "IMAGE_NAME_REQUIRED_SUBSTRING", ""),
                "Excel_Save_Mode": "v40 fast-confirm mode: CSV journal every save; Excel workbook rebuilt every EXCEL_WRITE_EVERY_N saves or on EXCEL AÇ/final save",
                "Tuner_Mode": "Exact preview equals final detect_foci; quick/fast preview disabled",
                "Debug_Repeat_Check": "Exact foci detection is re-run on ONAYLA; mismatch is flagged in Review_Reasons and Exact_Repeat_Match",
            }])
            coloc_defs = pd.DataFrame([
                {"Metric": "Pearson", "Meaning": "Linear correlation between RNA and MBNL1 intensities using all pixels inside the selected compartment mask; not thresholded.", "Compartment": "Computed separately for nucleus and cytoplasm"},
                {"Metric": "Manders M1", "Meaning": "Fraction of RNA-positive RNA intensity that lies in pixels also positive for MBNL1: sum(RNA where RNA>thr and MBNL1>thr) / sum(RNA where RNA>thr).", "Compartment": "Computed separately for nucleus and cytoplasm"},
                {"Metric": "Manders M2", "Meaning": "Fraction of MBNL1-positive MBNL1 intensity that lies in pixels also positive for RNA: sum(MBNL1 where RNA>thr and MBNL1>thr) / sum(MBNL1 where MBNL1>thr).", "Compartment": "Computed separately for nucleus and cytoplasm"},
                {"Metric": "M1_M2", "Meaning": "Ratio M1/M2; useful as a directional balance index but not a primary coloc coefficient.", "Compartment": "Computed separately for nucleus and cytoplasm"},
                {"Metric": "Coloc_fraction_of_ROI_px", "Meaning": "Fraction of all pixels in the compartment that are positive for both RNA and MBNL1.", "Compartment": "Computed separately for nucleus and cytoplasm"},
                {"Metric": "Coloc_fraction_of_RNA_positive_px", "Meaning": "Fraction of RNA-positive pixels that are also MBNL1-positive.", "Compartment": "Computed separately for nucleus and cytoplasm"},
                {"Metric": "Coloc_fraction_of_MBNL1_positive_px", "Meaning": "Fraction of MBNL1-positive pixels that are also RNA-positive.", "Compartment": "Computed separately for nucleus and cytoplasm"},
                {"Metric": "Cluster-level coloc", "Meaning": "Object-based nearest-neighbor colocalization; a cluster is coloc if the nearest opposite-channel cluster is within COLOC_DISTANCE_UM.", "Compartment": "Computed separately for nucleus and cytoplasm"},
            ])
            coloc_defs.to_excel(writer, sheet_name="Coloc_Definitions", index=False)

            method.to_excel(writer, sheet_name="Method", index=False)

        print(f"✓ Excel güncellendi: {get_output_path()} | Image rows={len(image_rows)} | Cluster rows={len(foci_rows)}")
        return True

    def open_excel(self, event=None):
        """
        Open the current Excel workbook from the GUI.
        The workbook is written next to this .py file so it is easy to find.
        """
        try:
            # Force a full workbook rebuild before opening, so deferred fast-save
            # rows are visible in Excel.
            self._write_excel()
            if not os.path.exists(get_output_path()):
                print("⚠ Excel henüz yok; önce en az bir hücre kaydedin.")
                return

            ok, msg = open_file_cross_platform(get_output_path())
            if ok:
                print(f"✓ Excel açılıyor: {msg}")
            else:
                print(f"⚠ Excel açılamadı: {msg}")
                print(f"Excel dosya yolu: {get_output_path()}")
        except Exception as exc:
            print(f"⚠ Excel açılamadı: {exc}")
            print(f"Excel dosya yolu: {get_output_path()}")

    def _free_current_image_memory(self):
        """v44: free large per-image arrays before loading the next image. Does not change results."""
        for name in [
            "raw_hoechst", "raw_egfp", "raw_rna", "raw_mbnl",
            "ch_hoechst", "ch_egfp", "ch_rna", "ch_mbnl",
            "disp_hoechst", "disp_egfp", "disp_rna", "disp_mbnl",
            "_n_mask", "_c_mask", "last_results", "last_foci_rows"
        ]:
            if hasattr(self, name):
                try:
                    setattr(self, name, None)
                except Exception:
                    pass
        gc.collect()

    # v45: EXCEL_WRITE_EVERY_N_SAVES controls how often full Excel is rewritten.
    # CSV journal is written every save; data is never lost.
    _EXCEL_EVERY_N = 10  # Change to 1 to restore old behavior

    def save_and_next(self, event):
        if self.last_results is not None:
            # Every saved cell gets a permanent unique ID. This makes Excel append
            # robust even after restarting the program.
            analysis_id = self.last_results.get("Analysis_Row_ID")
            if not analysis_id:
                safe_img = str(self.last_results.get("Image", "image")).replace("/", "_").replace("\\", "_")
                analysis_id = f"{int(time.time_ns())}_{safe_img}"
                self.last_results["Analysis_Row_ID"] = analysis_id

            self.all_data.append(dict(self.last_results))

            for i, row in enumerate(self.last_foci_rows):
                row["LIF_File"] = self.lif_file
                row["Image_Index_In_LIF"] = self.image_id_in_lif
                row["Analysis_Row_ID"] = analysis_id
                row.setdefault("Cluster_Row_ID", f"{analysis_id}_cluster_{i+1:05d}")

            self.all_foci_data.extend([dict(r) for r in self.last_foci_rows])
            print(f"✓ Kaydedildi: image={len(self.all_data)}, cluster_rows={len(self.all_foci_data)}")

            try:
                # v31 fast save: Excel rewriting is slow and makes matplotlib look
                # "Not Responding". Journal to CSV immediately, but rebuild Excel
                # only every N saved cells. EXCEL AÇ and final save still force a
                # complete Excel write.
                self._append_csv_journal([self.last_results], self.last_foci_rows)
                n = max(1, int(getattr(Config, "EXCEL_WRITE_EVERY_N", 5)))
                if (len(self.all_data) % n == 0):
                    before = len(self.all_data)
                    self._write_excel()
                    if before == 1:
                        self.open_excel()
                else:
                    print(f"⏩ Hızlı kayıt: Excel yazımı ertelendi ({len(self.all_data)}/{n} aralığı). EXCEL AÇ veya çıkışta tam yazılır.")
            except PermissionError:
                print("⚠ Excel açık olduğu için dosya yazılamadı. Excel'i kapatıp EXCEL AÇ veya çıkışta tekrar deneyin.")
            except Exception as exc:
                print(f"⚠ Hızlı kayıt/Excel yazma hatası: {exc}")
        else:
            print("⚠ Sonuç yok; image atlandı.")

        self._free_current_image_memory()
        self.current_img_idx += 1
        self._save_progress()
        self.load_current()

    def final_save(self):
        if self.all_data:
            try:
                self._write_excel()
                print(f"\n✓ Final Excel: {Config.OUTPUT_FILE}")
                print(f"✓ Overlay klasörü: {Config.OVERLAY_DIR}")
            except Exception as exc:
                print(f"⚠ Final Excel yazılamadı: {exc}")
        plt.close("all")

# ============================================================================
# STARTUP PATH SELECTION
# ============================================================================
def _choose_lif_folder_dialog():
    """Open a small folder picker. Returns "" when the user cancels."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
        except Exception:
            pass
        root.update()
        print("📂 LIF klasörü seçme penceresi açılıyor... Pencere arkada kaldıysa Alt+Tab ile kontrol et.", flush=True)
        folder = filedialog.askdirectory(title="LIF dosyalarının olduğu klasörü seç")
        root.destroy()
        return folder or ""
    except Exception as exc:
        print(f"⚠ Klasör seçme penceresi açılamadı: {exc}")
        return ""


def _choose_output_file_dialog(default_dir=None):
    """Open a save-file picker for the Excel output. Returns "" when cancelled."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
        except Exception:
            pass
        root.update()
        print("💾 Excel kaydetme penceresi açılıyor... Pencere arkada kaldıysa Alt+Tab ile kontrol et.", flush=True)
        initialdir = str(default_dir) if default_dir else os.getcwd()
        file_path = filedialog.asksaveasfilename(
            title="Excel sonucunu kaydet",
            initialdir=initialdir,
            initialfile=Config.OUTPUT_FILE,
            defaultextension=".xlsx",
            filetypes=[("Excel files", "*.xlsx"), ("All files", "*.*")]
        )
        root.destroy()
        return file_path or ""
    except Exception as exc:
        print(f"⚠ Excel kaydetme penceresi açılamadı: {exc}")
        return ""


def configure_startup_paths():
    """
    Configure LIF input folder and output paths without editing the code.

    Examples:
      python interactive_cell_selector_v26.py
      python interactive_cell_selector_v26.py --lif-folder "F:\\data"
      python interactive_cell_selector_v26.py --lif-folder "F:\\data" --output-file "F:\\results\\analysis.xlsx"
      python interactive_cell_selector_v26.py --no-dialog --lif-folder "F:\\data"
    """
    parser = argparse.ArgumentParser(description="RNA/MBNL1 LIF analyzer")
    parser.add_argument("--lif-folder", default=None, help="Folder containing .lif files")
    parser.add_argument("--output-file", default=None, help="Excel output file path")
    parser.add_argument("--no-dialog", action="store_true", help="Do not open folder/file picker dialogs")
    parser.add_argument("--text-setup", action="store_true", help="Ask for paths in the terminal instead of opening dialogs")
    parser.add_argument("--start-lif-index", type=int, default=None, help="Start at this filtered LIF index")
    parser.add_argument("--start-image-index", type=int, default=None, help="Start at this filtered image index inside the selected LIF")
    parser.add_argument("--end-image-index", type=int, default=None, help="Stop after this filtered image index inside the selected LIF")
    parser.add_argument("--start-image-name", default=None, help="Jump to first filtered image whose name contains this text")
    parser.add_argument("--progress-file", default=None, help="Progress JSON to resume from; defaults to existing v40 progress if present")
    parser.add_argument("--recompute-global", action="store_true", help="Ignore cached global normalization and recompute")
    parser.add_argument("--ask-resume", action="store_true", help="Ask before resuming progress instead of auto-resume")
    args = parser.parse_args()

    lif_folder = args.lif_folder or Config.LIF_FOLDER
    if not lif_folder and args.text_setup:
        lif_folder = input("LIF klasörü path'i: ").strip().strip('"')
    if not lif_folder and not args.no_dialog and not args.text_setup:
        lif_folder = _choose_lif_folder_dialog()

    if not lif_folder:
        raise SystemExit("❌ LIF klasörü seçilmedi. Çıkılıyor.")

    lif_folder = os.path.abspath(os.path.expanduser(lif_folder))
    if not os.path.isdir(lif_folder):
        raise SystemExit(f"❌ LIF klasörü bulunamadı: {lif_folder}")

    output_file = args.output_file
    if not output_file and args.text_setup:
        output_file = input("Excel output path'i (boş bırakılırsa LIF klasörüne kaydeder): ").strip().strip('"')
    if not output_file and not args.no_dialog and not args.text_setup:
        output_file = _choose_output_file_dialog(default_dir=lif_folder)

    if not output_file:
        output_file = os.path.join(lif_folder, Config.OUTPUT_FILE)

    output_file = os.path.abspath(os.path.expanduser(output_file))
    output_dir = os.path.dirname(output_file) or os.getcwd()
    os.makedirs(output_dir, exist_ok=True)

    Config.LIF_FOLDER = lif_folder
    Config.OUTPUT_FILE = output_file
    old_v40_progress = os.path.join(output_dir, "progress_v40_fastconfirm.json")
    Config.PROGRESS_FILE = args.progress_file or (old_v40_progress if os.path.exists(old_v40_progress) else os.path.join(output_dir, "progress_v45.json"))
    Config.OVERLAY_DIR = os.path.join(output_dir, "cluster_overlays_v47_FASTTUNER_EXACTFINAL")
    Config.GLOBAL_NORM_CACHE_FILE = os.path.join(output_dir, "global_norm_cache_v47.json")
    Config.START_LIF_INDEX = args.start_lif_index
    Config.START_IMAGE_INDEX = args.start_image_index
    Config.END_IMAGE_INDEX = args.end_image_index
    Config.START_IMAGE_NAME = args.start_image_name
    Config.RECOMPUTE_GLOBAL_NORM_CACHE = bool(args.recompute_global)
    Config.AUTO_RESUME_PROGRESS = not bool(args.ask_resume)

    print(f"📂 LIF klasörü: {Config.LIF_FOLDER}", flush=True)
    print(f"💾 Excel output: {Config.OUTPUT_FILE}", flush=True)
    print(f"🖼 Overlay klasörü: {Config.OVERLAY_DIR}", flush=True)
    print(f"🧭 Progress file: {Config.PROGRESS_FILE}", flush=True)
print(f"🧪 Global norm cache: {Config.GLOBAL_NORM_CACHE_FILE}", flush=True)


# ============================================================================
# v44 GLOBAL NORMALIZATION CACHE
# ============================================================================
def _lif_signature_for_cache(files):
    sig = []
    for p in files:
        try:
            st = os.stat(p)
            sig.append({"path": os.path.abspath(p), "size": int(st.st_size), "mtime": float(st.st_mtime)})
        except Exception:
            sig.append({"path": os.path.abspath(p), "size": None, "mtime": None})
    return sig


def _try_load_global_norm_cache(files):
    cache_path = getattr(Config, "GLOBAL_NORM_CACHE_FILE", "")
    if not cache_path or bool(getattr(Config, "RECOMPUTE_GLOBAL_NORM_CACHE", False)):
        return None
    if not os.path.exists(cache_path):
        return None
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if payload.get("lif_signature") != _lif_signature_for_cache(files):
            print("ℹ Global norm cache bulundu ama LIF değişmiş; yeniden hesaplanacak.")
            return None
        normalizer = GlobalNormalizer(files)
        normalizer.refs = {k: tuple(v) for k, v in payload.get("refs", {}).items()}
        normalizer.qc_rows = payload.get("qc_rows", [])
        normalizer.auto_abs_thresholds = payload.get("auto_abs_thresholds", {})
        normalizer.auto_threshold_rows = payload.get("auto_threshold_rows", [])
        print(f"✓ Global normalization cache kullanılıyor: {cache_path}")
        for ch, ref in normalizer.refs.items():
            try:
                print(f"  {ch:7s}: low={float(ref[0]):.3f}, high={float(ref[1]):.3f} (cache)")
            except Exception:
                pass
        return normalizer
    except Exception as exc:
        print(f"⚠ Global norm cache okunamadı, yeniden hesaplanacak: {exc}")
        return None


def _save_global_norm_cache(normalizer, files):
    cache_path = getattr(Config, "GLOBAL_NORM_CACHE_FILE", "")
    if not cache_path:
        return
    try:
        payload = {
            "version": "v47_FASTTUNER_EXACTFINAL",
            "created_ts": time.time(),
            "lif_signature": _lif_signature_for_cache(files),
            "normalization_mode": Config.NORMALIZATION_MODE,
            "background_subtract": Config.BACKGROUND_SUBTRACT,
            "percentile_low": Config.PERCENTILE_LOW,
            "percentile_high": Config.PERCENTILE_HIGH,
            "refs": {k: list(v) for k, v in getattr(normalizer, "refs", {}).items()},
            "qc_rows": getattr(normalizer, "qc_rows", []),
            "auto_abs_thresholds": getattr(normalizer, "auto_abs_thresholds", {}),
            "auto_threshold_rows": getattr(normalizer, "auto_threshold_rows", []),
        }
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f"✓ Global normalization cache kaydedildi: {cache_path}")
    except Exception as exc:
        print(f"⚠ Global norm cache kaydedilemedi: {exc}")


if __name__ == "__main__":
    configure_startup_paths()

    files = sorted(glob.glob(os.path.join(Config.LIF_FOLDER, "*.lif")))
    if not files:
        print(f"❌ LIF bulunamadı: {Config.LIF_FOLDER}")
    else:
        print(f"✓ {len(files)} LIF dosyası")
        print("Kanal mapping: chn0=Hoechst, chn1=EGFP, chn2=RNA, chn3=MBNL1")
        normalizer = _try_load_global_norm_cache(files)
        if normalizer is None:
            normalizer = GlobalNormalizer(files)
            normalizer.estimate()
            _save_global_norm_cache(normalizer, files)
        app = HybridAnalyzer(files, normalizer=normalizer)
        plt.show()
