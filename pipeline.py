"""
pipeline.py
============================================================
Trailer Graphics Detection & Measurement Pipeline.

This module contains the full image-processing pipeline as a sequence
of pure functions. Each function corresponds verbatim to one cell of
the original notebook (Trailer_Graphics_Detection___Measurement_
Final_Version.ipynb). The algorithm logic is identical to the notebook;
only the I/O layer (file upload, plt.show, files.download) has been
replaced with returns and Matplotlib Figure objects so the Streamlit
front-end can render them.

Public entry-point: run_full_pipeline(image_path) -> dict
"""

import io
import json
from datetime import datetime

import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.cluster import KMeans

# rembg is heavy and downloads a model the first time. We import it
# lazily so users who skip background removal do not pay the cost.


# ============================================================
# CELL 2.5 — Background removal (rembg) — verbatim algorithm
# ============================================================
def remove_background(img_rgb):
    """Replace background with black using rembg."""
    from rembg import remove  # lazy import

    pil_image = Image.fromarray(img_rgb)
    output_rgba = remove(pil_image)
    output_np = np.array(output_rgba)

    alpha = output_np[:, :, 3]
    foreground_rgb = output_np[:, :, :3]

    black_bg = np.zeros_like(img_rgb)
    alpha_3ch = np.stack([alpha, alpha, alpha], axis=2) / 255.0
    img_on_black = (foreground_rgb * alpha_3ch + black_bg * (1 - alpha_3ch)).astype(np.uint8)
    return img_on_black


# ============================================================
# CELL 3 — Detect red/white tape candidates — verbatim
# ============================================================
def detect_tape_candidates(img_rgb):
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)

    lower_red1 = np.array([0, 100, 70])
    upper_red1 = np.array([10, 255, 255])
    mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)

    lower_red2 = np.array([170, 100, 70])
    upper_red2 = np.array([180, 255, 255])
    mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)

    red_mask = cv2.bitwise_or(mask_red1, mask_red2)

    kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    red_mask_clean = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel_small)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        red_mask_clean, connectivity=8)

    dash_candidates = []
    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]
        if area < 20 or area > 5000:
            continue
        aspect_ratio = max(w, h) / max(min(w, h), 1)
        extent = area / (w * h)
        dash_candidates.append({
            'id': i, 'x': x, 'y': y, 'w': w, 'h': h, 'area': area,
            'aspect_ratio': aspect_ratio, 'extent': extent,
            'cx': centroids[i][0], 'cy': centroids[i][1]
        })
    return dash_candidates


# ============================================================
# CELL 4 — Calibration (pixels per inch) — verbatim
# ============================================================
def calibrate_from_dashes(dash_candidates):
    if not dash_candidates:
        raise ValueError("No red dash candidates found. Cannot calibrate.")

    y_coords = np.array([d['cy'] for d in dash_candidates])
    x_coords = np.array([d['cx'] for d in dash_candidates])

    def count_neighbors(target, all_vals, tol=10):
        return np.sum(np.abs(all_vals - target) <= tol)

    y_scores = [count_neighbors(d['cy'], y_coords) for d in dash_candidates]
    x_scores = [count_neighbors(d['cx'], x_coords) for d in dash_candidates]

    if max(y_scores) >= max(x_scores):
        orientation = 'horizontal'
        best_idx = int(np.argmax(y_scores))
        dominant_line = dash_candidates[best_idx]['cy']
        on_line = [d for d in dash_candidates if abs(d['cy'] - dominant_line) <= 15]
    else:
        orientation = 'vertical'
        best_idx = int(np.argmax(x_scores))
        dominant_line = dash_candidates[best_idx]['cx']
        on_line = [d for d in dash_candidates if abs(d['cx'] - dominant_line) <= 15]

    if orientation == 'horizontal':
        widths = np.array([d['w'] for d in on_line])
        heights = np.array([d['h'] for d in on_line])
        median_w = np.median(widths)
        median_h = np.median(heights)
        true_dashes = [d for d in on_line
                       if d['w'] >= 8
                       and 0.3 * median_w <= d['w'] <= 3.0 * median_w
                       and d['h'] >= 3
                       and 0.3 * median_h <= d['h'] <= 3.0 * median_h
                       and d['aspect_ratio'] >= 2.0]
        true_dashes = sorted(true_dashes, key=lambda d: d['cx'])
    else:
        widths = np.array([d['w'] for d in on_line])
        heights = np.array([d['h'] for d in on_line])
        median_w = np.median(widths)
        median_h = np.median(heights)
        true_dashes = [d for d in on_line
                       if d['h'] >= 8
                       and 0.3 * median_h <= d['h'] <= 3.0 * median_h
                       and d['w'] >= 3
                       and 0.3 * median_w <= d['w'] <= 3.0 * median_w
                       and d['aspect_ratio'] >= 2.0]
        true_dashes = sorted(true_dashes, key=lambda d: d['cy'])

    if not true_dashes:
        true_dashes = sorted(
            on_line,
            key=lambda d: d['cx'] if orientation == 'horizontal' else d['cy'])

    avg_dash_width_px = (np.mean([d['w'] for d in true_dashes])
                        if orientation == 'horizontal'
                        else np.mean([d['h'] for d in true_dashes]))
    px_per_inch_method1 = avg_dash_width_px / 6.0

    if orientation == 'horizontal':
        centers = sorted([d['cx'] for d in true_dashes])
    else:
        centers = sorted([d['cy'] for d in true_dashes])

    spacings = np.diff(centers)
    median_spacing = np.median(spacings) if len(spacings) > 0 else 1
    consistent = spacings[(spacings >= 0.5 * median_spacing) & (spacings <= 2.0 * median_spacing)]
    avg_spacing_px = np.mean(consistent) if len(consistent) > 0 else median_spacing
    px_per_inch_method2 = avg_spacing_px / 12.0

    px_per_inch = (px_per_inch_method1 + px_per_inch_method2) / 2.0

    return {
        'true_dashes': true_dashes,
        'orientation': orientation,
        'dominant_line': dominant_line,
        'pixels_per_inch': float(px_per_inch),
    }


# ============================================================
# CELL 5 — Detect printable canvas — verbatim
# ============================================================
def detect_printable_canvas(img_rgb, true_dashes, orientation):
    H, W = img_rgb.shape[:2]

    if orientation == 'horizontal':
        tape_x_left = min(d['x'] for d in true_dashes)
        tape_x_right = max(d['x'] + d['w'] for d in true_dashes)
        tape_y_top = min(d['y'] for d in true_dashes)
        tape_y_bottom = max(d['y'] + d['h'] for d in true_dashes)
        tape_span_px = tape_x_right - tape_x_left
    else:
        # Side-tape orientation — kept for completeness but our test set is
        # all back/side views with horizontal tape. Mirror logic:
        tape_x_left = min(d['x'] for d in true_dashes)
        tape_x_right = max(d['x'] + d['w'] for d in true_dashes)
        tape_y_top = min(d['y'] for d in true_dashes)
        tape_y_bottom = max(d['y'] + d['h'] for d in true_dashes)
        tape_span_px = tape_x_right - tape_x_left

    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    # Vertical edges (left/right walls)
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 30))
    vertical_edges = cv2.morphologyEx(edges, cv2.MORPH_OPEN, vertical_kernel)
    col_edge_strength = np.sum(vertical_edges, axis=0)

    left_search_margin = int(tape_span_px * 0.15)
    right_search_margin = int(tape_span_px * 0.15)
    left_search_start = max(0, tape_x_left - left_search_margin)
    left_search_end = tape_x_left
    right_search_start = tape_x_right
    right_search_end = min(W, tape_x_right + right_search_margin)

    edge_thresh_vert = max(col_edge_strength.max() * 0.2, 1)

    left_zone = col_edge_strength[left_search_start:left_search_end]
    if len(left_zone) > 0:
        strong_left = np.where(left_zone > edge_thresh_vert)[0]
        trailer_left = (left_search_start + int(strong_left[-1])
                       if len(strong_left) > 0 else tape_x_left)
    else:
        trailer_left = tape_x_left

    right_zone = col_edge_strength[right_search_start:right_search_end]
    if len(right_zone) > 0:
        strong_right = np.where(right_zone > edge_thresh_vert)[0]
        trailer_right = (right_search_start + int(strong_right[0])
                        if len(strong_right) > 0 else tape_x_right)
    else:
        trailer_right = tape_x_right

    # Horizontal edges (top boundary)
    trailer_width_px = trailer_right - trailer_left
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (30, 1))
    horizontal_edges = cv2.morphologyEx(edges, cv2.MORPH_OPEN, horizontal_kernel)

    trailer_slice = horizontal_edges[:, trailer_left:trailer_right]
    row_edge_strength = np.sum(trailer_slice, axis=1)

    top_zone = row_edge_strength[:tape_y_top]
    abs_threshold = trailer_width_px * 0.20 * 255
    strong_above = np.where(top_zone > abs_threshold)[0]
    if len(strong_above) > 0:
        trailer_top = int(strong_above[0])
    else:
        rel_threshold = top_zone.max() * 0.3 if top_zone.max() > 0 else 1
        fallback = np.where(top_zone > rel_threshold)[0]
        trailer_top = int(fallback[0]) if len(fallback) > 0 else 0

    trailer_bottom = min(H, tape_y_bottom)

    # Inward allowance to exclude metal frame
    FRAME_X_PCT = 0.01
    FRAME_Y_PCT = 0.04
    frame_x = int((trailer_right - trailer_left) * FRAME_X_PCT)
    frame_y = int((trailer_bottom - trailer_top) * FRAME_Y_PCT)
    trailer_left += frame_x
    trailer_right -= frame_x
    trailer_top += frame_y

    trailer_bbox = {
        'x': trailer_left,
        'y': trailer_top,
        'w': trailer_right - trailer_left,
        'h': trailer_bottom - trailer_top,
    }
    return trailer_bbox, edges


# ============================================================
# CELL 6 — Real-world canvas dimensions — verbatim
# ============================================================
def compute_canvas_dimensions(trailer_bbox, pixels_per_inch):
    w_in = trailer_bbox['w'] / pixels_per_inch
    h_in = trailer_bbox['h'] / pixels_per_inch
    return {
        'width_px': trailer_bbox['w'],
        'height_px': trailer_bbox['h'],
        'width_in': w_in,
        'height_in': h_in,
        'width_ft': w_in / 12.0,
        'height_ft': h_in / 12.0,
        'area_sq_in': w_in * h_in,
        'area_sq_ft': (w_in * h_in) / 144.0,
    }


# ============================================================
# CELL 7 — Detect logo components inside the canvas — verbatim
# ============================================================
def detect_logo_components(img_rgb, trailer_bbox):
    cx, cy = trailer_bbox['x'], trailer_bbox['y']
    cw, ch = trailer_bbox['w'], trailer_bbox['h']

    canvas_crop = img_rgb[cy:cy + ch, cx:cx + cw].copy()

    pixels = canvas_crop.reshape(-1, 3).astype(np.float32)
    kmeans = KMeans(n_clusters=3, n_init=5, random_state=42)
    labels = kmeans.fit_predict(pixels)
    cluster_centers = kmeans.cluster_centers_.astype(int)
    cluster_sizes = np.bincount(labels)
    dominant_idx = int(np.argmax(cluster_sizes))
    background_color = cluster_centers[dominant_idx]

    canvas_lab = cv2.cvtColor(canvas_crop, cv2.COLOR_RGB2LAB)
    background_rgb_img = np.full_like(canvas_crop, background_color, dtype=np.uint8)
    background_lab = cv2.cvtColor(background_rgb_img, cv2.COLOR_RGB2LAB)
    color_diff = np.linalg.norm(
        canvas_lab.astype(float) - background_lab.astype(float), axis=2)

    threshold = np.percentile(color_diff, 75)
    logo_mask_raw = (color_diff > threshold).astype(np.uint8) * 255

    kernel_size = max(3, int(cw * 0.01))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    logo_mask_closed = cv2.morphologyEx(logo_mask_raw, cv2.MORPH_CLOSE, kernel)
    logo_mask_clean = cv2.morphologyEx(logo_mask_closed, cv2.MORPH_OPEN, kernel)

    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(
        logo_mask_clean, connectivity=8)

    min_area = (cw * ch) * 0.002
    logo_components = []
    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]
        if area >= min_area:
            logo_components.append({
                'id': i, 'x': int(x), 'y': int(y),
                'w': int(w), 'h': int(h), 'area': int(area),
                'cx': float(centroids[i][0]), 'cy': float(centroids[i][1])
            })

    return {
        'canvas_crop': canvas_crop,
        'logo_mask_clean': logo_mask_clean,
        'logo_components': logo_components,
        'background_color': background_color,
        'color_diff': color_diff,
        'min_area': min_area,
        'kernel': kernel,
        'cw': cw, 'ch': ch, 'cx': cx, 'cy': cy,
    }


# ============================================================
# CELL 8 — Group components into items + edge filters — verbatim
# ============================================================
def group_into_items(detection, trailer_bbox, img_rgb):
    color_diff = detection['color_diff']
    min_area = detection['min_area']
    kernel = detection['kernel']
    cw, ch = detection['cw'], detection['ch']
    cx, cy = detection['cx'], detection['cy']
    logo_components = detection['logo_components']

    # Lenient pass
    lenient_threshold = np.percentile(color_diff, 60)
    raw = (color_diff > lenient_threshold).astype(np.uint8) * 255
    closed = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, kernel)
    lenient = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel)
    num_labels_l, _, stats_l, centroids_l = cv2.connectedComponentsWithStats(lenient, connectivity=8)

    all_components = []
    for i in range(1, num_labels_l):
        x, y, w, h, area = stats_l[i]
        if area >= min_area:
            all_components.append({
                'id': f'L{i}', 'x': int(x), 'y': int(y),
                'w': int(w), 'h': int(h), 'area': int(area),
                'cx': float(centroids_l[i][0]), 'cy': float(centroids_l[i][1])
            })

    # Filter edge artifacts and tape region
    filtered = []
    for c in all_components:
        spans_canvas = (c['w'] > cw * 0.9 and c['h'] > ch * 0.9)
        if not spans_canvas:
            filtered.append(c)
    tape_y_start = int(ch * 0.90)
    filtered = [c for c in filtered if c['cy'] < tape_y_start or c['h'] < 20]

    if not filtered:
        return {'group_boxes_full': [], 'overall': None,
                'group_boxes': [], 'classification_inputs': None}

    # Row-based grouping
    aligned_sorted = sorted(filtered, key=lambda c: c['cy'])
    groups = []
    used = [False] * len(aligned_sorted)
    for i, c in enumerate(aligned_sorted):
        if used[i]:
            continue
        current = [c]
        used[i] = True
        c_top = c['y']
        c_bot = c['y'] + c['h']
        c_h = c['h']
        for j, other in enumerate(aligned_sorted):
            if used[j]:
                continue
            o_top = other['y']
            o_bot = other['y'] + other['h']
            y_overlap = max(0, min(c_bot, o_bot) - max(c_top, o_top))
            min_h = min(c_h, other['h'])
            if y_overlap > 0.3 * min_h:
                current.append(other)
                used[j] = True
                c_top = min(c_top, o_top)
                c_bot = max(c_bot, o_bot)
        groups.append(current)

    # Gap-splitting
    refined = []
    for grp in groups:
        sg = sorted(grp, key=lambda c: c['cx'])
        if len(sg) == 1:
            refined.append(sg)
            continue
        max_h = max(c['h'] for c in sg)
        avg_w = float(np.mean([c['w'] for c in sg]))
        gap_thresh = max(avg_w * 1.5, max_h * 2.0)
        sub = [sg[0]]
        for k in range(1, len(sg)):
            prev = sg[k - 1]
            curr = sg[k]
            gap = curr['x'] - (prev['x'] + prev['w'])
            if gap > gap_thresh:
                refined.append(sub)
                sub = [curr]
            else:
                sub.append(curr)
        refined.append(sub)
    groups = refined

    # Smart noise filter
    def grp_area(g):
        return sum(c['area'] for c in g)

    def grp_dims(g):
        xs = min(c['x'] for c in g)
        ys = min(c['y'] for c in g)
        xe = max(c['x'] + c['w'] for c in g)
        ye = max(c['y'] + c['h'] for c in g)
        return xe - xs, ye - ys

    main_group = max(groups, key=grp_area)
    main_group_area = grp_area(main_group)
    main_y_top = min(c['y'] for c in main_group)
    main_y_bot = max(c['y'] + c['h'] for c in main_group)
    main_height = main_y_bot - main_y_top
    graphic_zone_y_bottom = main_y_bot + 1.5 * main_height

    kept = []
    for grp in groups:
        ga = grp_area(grp)
        gw, gh = grp_dims(grp)
        gy = min(c['y'] for c in grp)
        is_main = (grp == main_group)
        in_zone = (gy <= graphic_zone_y_bottom)
        multi = (len(grp) >= 2)
        substantial = (ga >= main_group_area * 0.03)
        text_like = (gh >= ch * 0.04)
        if is_main:
            kept.append(grp)
        elif in_zone:
            if multi:
                kept.append(grp)
            elif substantial and text_like:
                kept.append(grp)
        else:
            if multi and substantial:
                kept.append(grp)
    groups = kept

    # Bounding boxes per group
    group_boxes = []
    for idx, grp in enumerate(sorted(groups, key=lambda g: min(c['y'] for c in g))):
        xs = [c['x'] for c in grp]
        ys = [c['y'] for c in grp]
        xe = [c['x'] + c['w'] for c in grp]
        ye = [c['y'] + c['h'] for c in grp]
        group_boxes.append({
            'group_id': idx + 1,
            'x': min(xs), 'y': min(ys),
            'w': max(xe) - min(xs), 'h': max(ye) - min(ys),
            'components': len(grp),
        })

    # Translate to full-image coords
    group_boxes_full = [{
        'group_id': b['group_id'], 'x': b['x'] + cx, 'y': b['y'] + cy,
        'w': b['w'], 'h': b['h'], 'components': b['components']
    } for b in group_boxes]

    overall = None
    if group_boxes_full:
        overall = {
            'x': min(b['x'] for b in group_boxes_full),
            'y': min(b['y'] for b in group_boxes_full),
            'w': max(b['x'] + b['w'] for b in group_boxes_full)
                 - min(b['x'] for b in group_boxes_full),
            'h': max(b['y'] + b['h'] for b in group_boxes_full)
                 - min(b['y'] for b in group_boxes_full),
        }

    return {
        'group_boxes_full': group_boxes_full,
        'overall': overall,
        'group_boxes': group_boxes,
    }


# ============================================================
# CELL 9 — Real-world measurements — verbatim
# ============================================================
def compute_logo_measurements(grouped, canvas_dims, pixels_per_inch):
    items = []
    total_in = 0.0
    total_ft = 0.0
    for b in grouped['group_boxes_full']:
        w_in = b['w'] / pixels_per_inch
        h_in = b['h'] / pixels_per_inch
        a_in = w_in * h_in
        a_ft = a_in / 144.0
        items.append({
            'id': b['group_id'],
            'w_px': b['w'], 'h_px': b['h'],
            'w_in': w_in, 'h_in': h_in,
            'area_sq_in': a_in, 'area_sq_ft': a_ft,
            'components': b['components'],
        })
        total_in += a_in
        total_ft += a_ft

    overall = grouped['overall']
    if overall is None:
        return None

    ow_in = overall['w'] / pixels_per_inch
    oh_in = overall['h'] / pixels_per_inch
    oa_in = ow_in * oh_in
    oa_ft = oa_in / 144.0

    canvas_in = canvas_dims['area_sq_in']

    return {
        'num_items': len(items),
        'items_detail': items,
        'total_item_area_sq_in': total_in,
        'total_item_area_sq_ft': total_ft,
        'overall_area_sq_in': oa_in,
        'overall_area_sq_ft': oa_ft,
        'overall_w_in': ow_in,
        'overall_h_in': oh_in,
        'items_to_canvas_pct': (total_in / canvas_in) * 100.0,
        'overall_to_canvas_pct': (oa_in / canvas_in) * 100.0,
        'items_to_overall_pct': (total_in / oa_in) * 100.0 if oa_in > 0 else 0.0,
    }


# ============================================================
# CELL 10 — Classify Single Item vs Set of Items — verbatim
# ============================================================
CLASSIFICATION_THRESHOLD_PCT = 70.0


def classify(logo_measurements, canvas_dims):
    items_to_canvas_pct = logo_measurements['items_to_canvas_pct']
    if items_to_canvas_pct >= CLASSIFICATION_THRESHOLD_PCT:
        classification = "SINGLE_ITEM"
        final_num_items = 1
        final_graphic_area_sq_ft = canvas_dims['area_sq_ft']
        reasoning = (
            f"Items cover {items_to_canvas_pct:.1f}% of the canvas — meets the "
            f"{CLASSIFICATION_THRESHOLD_PCT:.0f}% threshold. This is a large, "
            f"canvas-dominant design (single artistic decal or full wrap)."
        )
        recommendation = (
            "Produce as ONE continuous vinyl decal covering the entire canvas. "
            f"Material required: {canvas_dims['area_sq_ft']:.2f} sq ft of printed vinyl."
        )
    else:
        classification = "SET_OF_ITEMS"
        final_num_items = logo_measurements['num_items']
        final_graphic_area_sq_ft = logo_measurements['overall_area_sq_ft']
        reasoning = (
            f"Items cover only {items_to_canvas_pct:.1f}% of the canvas — below the "
            f"{CLASSIFICATION_THRESHOLD_PCT:.0f}% threshold. Multiple distinct "
            f"graphic elements separated by whitespace — typical of text-based layouts."
        )
        recommendation = (
            f"Produce as SET OF {final_num_items} INDIVIDUAL DECALS, "
            f"each manufactured separately and positioned per design. "
            f"Total vinyl: {logo_measurements['total_item_area_sq_ft']:.3f} sq ft."
        )

    return {
        'classification': classification,
        'final_num_items': final_num_items,
        'final_graphic_area_sq_ft': final_graphic_area_sq_ft,
        'reasoning': reasoning,
        'recommendation': recommendation,
        'threshold_pct': CLASSIFICATION_THRESHOLD_PCT,
    }


# ============================================================
# Visualization (final image with bounding boxes) — replicates Cell 10
# ============================================================
def make_final_visualization(img_rgb, trailer_bbox, classification_result,
                             grouped, logo_measurements, canvas_dims):
    vis = img_rgb.copy()

    # Canvas (green)
    cv2.rectangle(vis,
                  (trailer_bbox['x'], trailer_bbox['y']),
                  (trailer_bbox['x'] + trailer_bbox['w'],
                   trailer_bbox['y'] + trailer_bbox['h']),
                  (0, 255, 0), 4)
    cv2.putText(vis, f"CANVAS: {canvas_dims['area_sq_ft']:.2f} sq ft",
                (trailer_bbox['x'] + 5, max(trailer_bbox['y'] - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)

    item_colors = [(255, 100, 0), (0, 150, 255), (255, 0, 200),
                   (255, 255, 0), (150, 0, 255), (0, 200, 200)]
    classification = classification_result['classification']

    if classification == "SINGLE_ITEM":
        cv2.rectangle(vis,
                      (trailer_bbox['x'], trailer_bbox['y']),
                      (trailer_bbox['x'] + trailer_bbox['w'],
                       trailer_bbox['y'] + trailer_bbox['h']),
                      (180, 0, 255), 3)
        cv2.putText(vis, f"SINGLE DECAL: {canvas_dims['area_sq_ft']:.2f} sq ft",
                    (trailer_bbox['x'],
                     trailer_bbox['y'] + trailer_bbox['h'] + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 0, 255), 2)
    else:
        for idx, b in enumerate(grouped['group_boxes_full']):
            color = item_colors[idx % len(item_colors)]
            cv2.rectangle(vis, (b['x'], b['y']),
                          (b['x'] + b['w'], b['y'] + b['h']), color, 2)
            it = logo_measurements['items_detail'][idx]
            cv2.putText(vis,
                        f"Item {b['group_id']}: {it['area_sq_ft']:.2f} sq ft",
                        (b['x'], max(b['y'] - 5, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        if grouped['overall']:
            o = grouped['overall']
            cv2.rectangle(vis, (o['x'], o['y']),
                          (o['x'] + o['w'], o['y'] + o['h']),
                          (180, 0, 255), 3)
            cv2.putText(vis,
                        f"GRAPHIC: {logo_measurements['overall_area_sq_ft']:.2f} sq ft",
                        (o['x'], o['y'] + o['h'] + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 0, 255), 2)

    return vis


# ============================================================
# CELL 11 — Build the JSON payload — verbatim structure
# ============================================================
def build_json_payload(image_filename, img_shape, calibration, trailer_bbox,
                       canvas_dims, classification_result, logo_measurements,
                       grouped):
    H, W = img_shape[:2]
    classification = classification_result['classification']
    pix_per_in = calibration['pixels_per_inch']

    payload = {
        "metadata": {
            "filename": image_filename,
            "image_dimensions_px": {"width": int(W), "height": int(H)},
            "analysis_timestamp": datetime.now().isoformat(),
            "pipeline_version": "1.0",
        },
        "calibration": {
            "pixels_per_inch": round(float(pix_per_in), 4),
            "inches_per_pixel": round(1.0 / float(pix_per_in), 6),
            "tape_orientation": calibration['orientation'],
            "num_tape_dashes_detected": len(calibration['true_dashes']),
            "method": "DOT red/white conspicuity tape (6-inch dash, 12-inch pitch)",
        },
        "printable_canvas": {
            "bbox_px": {
                "x": int(trailer_bbox['x']), "y": int(trailer_bbox['y']),
                "width": int(trailer_bbox['w']), "height": int(trailer_bbox['h']),
            },
            "dimensions_inches": {
                "width": round(canvas_dims['width_in'], 2),
                "height": round(canvas_dims['height_in'], 2),
            },
            "dimensions_feet": {
                "width": round(canvas_dims['width_ft'], 2),
                "height": round(canvas_dims['height_ft'], 2),
            },
            "area_sq_inches": round(canvas_dims['area_sq_in'], 2),
            "area_sq_feet": round(canvas_dims['area_sq_ft'], 2),
        },
        "classification": {
            "result": classification,
            "items_to_canvas_coverage_pct":
                round(float(logo_measurements['items_to_canvas_pct']), 2),
            "overall_to_canvas_coverage_pct":
                round(float(logo_measurements['overall_to_canvas_pct']), 2),
            "threshold_pct": float(CLASSIFICATION_THRESHOLD_PCT),
            "reasoning": classification_result['reasoning'],
            "manufacturing_recommendation": classification_result['recommendation'],
        },
        "detected_items": [],
        "overall_graphic": {
            "bbox_px": {
                "x": int(grouped['overall']['x']),
                "y": int(grouped['overall']['y']),
                "width": int(grouped['overall']['w']),
                "height": int(grouped['overall']['h']),
            } if grouped['overall'] else None,
            "dimensions_inches": {
                "width": round(logo_measurements['overall_w_in'], 2),
                "height": round(logo_measurements['overall_h_in'], 2),
            },
            "area_sq_inches": round(logo_measurements['overall_area_sq_in'], 2),
            "area_sq_feet": round(logo_measurements['overall_area_sq_ft'], 3),
        },
        "manufacturing_summary": {
            "number_of_decals": classification_result['final_num_items'],
            "total_vinyl_required_sq_ft": round(
                canvas_dims['area_sq_ft'] if classification == "SINGLE_ITEM"
                else logo_measurements['total_item_area_sq_ft'], 3),
            "graphic_footprint_sq_ft": round(
                canvas_dims['area_sq_ft'] if classification == "SINGLE_ITEM"
                else logo_measurements['overall_area_sq_ft'], 3),
        },
    }

    if classification == "SINGLE_ITEM":
        payload["detected_items"].append({
            "item_id": 1,
            "type": "single_decal",
            "bbox_px": {
                "x": int(trailer_bbox['x']), "y": int(trailer_bbox['y']),
                "width": int(trailer_bbox['w']), "height": int(trailer_bbox['h']),
            },
            "dimensions_inches": {
                "width": round(canvas_dims['width_in'], 2),
                "height": round(canvas_dims['height_in'], 2),
            },
            "area_sq_inches": round(canvas_dims['area_sq_in'], 2),
            "area_sq_feet": round(canvas_dims['area_sq_ft'], 3),
        })
    else:
        for idx, item in enumerate(logo_measurements['items_detail']):
            bb = grouped['group_boxes_full'][idx]
            payload["detected_items"].append({
                "item_id": int(item['id']),
                "type": "individual_decal",
                "bbox_px": {
                    "x": int(bb['x']), "y": int(bb['y']),
                    "width": int(bb['w']), "height": int(bb['h']),
                },
                "dimensions_inches": {
                    "width": round(item['w_in'], 2),
                    "height": round(item['h_in'], 2),
                },
                "area_sq_inches": round(item['area_sq_in'], 2),
                "area_sq_feet": round(item['area_sq_ft'], 3),
                "num_components": int(item['components']),
            })

    return payload


# ============================================================
# Master orchestrator
# ============================================================
def run_full_pipeline(image_path, image_filename=None, do_bg_removal=True,
                     progress_callback=None):
    """
    Run the full pipeline on a single image.
    Returns a dict with all intermediate and final results.
    """
    def step(msg):
        if progress_callback:
            progress_callback(msg)

    step("Loading image …")
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise ValueError(f"Could not read image: {image_path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    H, W = img_rgb.shape[:2]

    if do_bg_removal:
        step("Removing background …")
        img_rgb = remove_background(img_rgb)

    step("Detecting reference tape …")
    dash_candidates = detect_tape_candidates(img_rgb)
    if not dash_candidates:
        raise ValueError("No red tape candidates detected. "
                         "Image must show DOT conspicuity tape clearly.")

    step("Calibrating pixels-per-inch …")
    calibration = calibrate_from_dashes(dash_candidates)

    step("Detecting printable canvas …")
    trailer_bbox, edges = detect_printable_canvas(
        img_rgb, calibration['true_dashes'], calibration['orientation'])

    step("Computing canvas dimensions …")
    canvas_dims = compute_canvas_dimensions(trailer_bbox,
                                            calibration['pixels_per_inch'])

    step("Detecting logo components …")
    detection = detect_logo_components(img_rgb, trailer_bbox)

    step("Grouping into items …")
    grouped = group_into_items(detection, trailer_bbox, img_rgb)
    if not grouped['group_boxes_full']:
        raise ValueError("No logo items could be grouped. "
                         "Try a different image or disable background removal.")

    step("Measuring real-world areas …")
    logo_measurements = compute_logo_measurements(
        grouped, canvas_dims, calibration['pixels_per_inch'])

    step("Classifying Single vs Set …")
    classification_result = classify(logo_measurements, canvas_dims)

    step("Rendering final visualization …")
    final_image = make_final_visualization(
        img_rgb, trailer_bbox, classification_result,
        grouped, logo_measurements, canvas_dims)

    step("Building JSON payload …")
    json_payload = build_json_payload(
        image_filename or "uploaded_image",
        img_rgb.shape, calibration, trailer_bbox,
        canvas_dims, classification_result, logo_measurements, grouped)

    return {
        'final_image_rgb': final_image,
        'classification_result': classification_result,
        'logo_measurements': logo_measurements,
        'canvas_dims': canvas_dims,
        'calibration': calibration,
        'trailer_bbox': trailer_bbox,
        'json_payload': json_payload,
    }
