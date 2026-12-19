"""NumPy re-implementation of the AP-10K evaluation path used by the project.

Mirrors xtcocotools COCOeval('keypoints', use_area=True) with AP-10K sigmas,
evaluated per category (COCOeval default useCats=1; AP/AR = unweighted mean
over categories that have ground truth, as in the official multi-species AP),
plus mmpose's rescoring (vis_thr) and OKS-NMS (oks_thr) from
AnimalAP10KDataset.evaluate. Per-image match results are cached so that AP can
be recomputed for any multiset of images (bootstrap, split-half selection).
"""
import json
import pickle
from pathlib import Path

import numpy as np

SIGMAS = np.array([0.025, 0.025, 0.026, 0.035, 0.035, 0.079, 0.072, 0.062, 0.079,
                   0.072, 0.062, 0.107, 0.087, 0.089, 0.107, 0.087, 0.089])
VARS = (SIGMAS * 2) ** 2
IOU_THRS = np.linspace(0.5, 0.95, 10)
REC_THRS = np.linspace(0.0, 1.0, 101)
MAX_DETS = 20
VIS_THR, OKS_THR = 0.2, 0.9


# ----------------------------------------------------------------- ground truth
class GroundTruth:
    def __init__(self, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.images = {im["id"]: im for im in data["images"]}
        self.cat_names = {c["id"]: c["name"] for c in data.get("categories", [])}
        self.name2id = {im["file_name"]: im["id"] for im in data["images"]}
        self.anns = {}
        for ann in data["annotations"]:
            self.anns.setdefault(ann["image_id"], []).append(ann)
        self.image_ids = sorted(self.images)
        # bbox_id -> annotation, replicating the dataset kernel's filtering/order
        self.crop_ann = {}
        for img_id in self.image_ids:
            im, local = self.images[img_id], []
            for ann in self.anns.get(img_id, []):
                if ann.get("iscrowd", 0):
                    continue
                x, y, w, h = ann["bbox"]
                x1, y1 = max(0, x), max(0, y)
                x2 = min(im["width"] - 1, x1 + max(0, w - 1))
                y2 = min(im["height"] - 1, y1 + max(0, h - 1))
                if not (ann.get("area", 1) > 0 and x2 > x1 and y2 > y1):
                    continue
                if max(ann["keypoints"]) == 0 or ann.get("num_keypoints", 1) == 0:
                    continue
                local.append(ann)
            self.crop_ann[img_id] = local


# ------------------------------------------------------------------ OKS / NMS
def oks_iou_nms(g, d, a_g, a_d):
    """mmpose.core.post_processing.oks_iou with vis_thr=None (as in oks_nms call)."""
    xg, yg = g[0::3], g[1::3]
    out = np.zeros(len(d))
    for n in range(len(d)):
        dx, dy = d[n, 0::3] - xg, d[n, 1::3] - yg
        e = (dx ** 2 + dy ** 2) / VARS / ((a_g + a_d[n]) / 2 + np.spacing(1)) / 2
        out[n] = np.exp(-e).mean()
    return out


def oks_nms(entries):
    if not entries:
        return []
    scores = np.array([e["score"] for e in entries])
    kpts = np.array([e["keypoints"].flatten() for e in entries])
    areas = np.array([e["area"] for e in entries])
    order, keep = scores.argsort()[::-1], []
    while len(order):
        i = order[0]
        keep.append(i)
        ovr = oks_iou_nms(kpts[i], kpts[order[1:]], areas[i], areas[order[1:]])
        order = order[np.where(ovr <= OKS_THR)[0] + 1]
    return keep


def detections_from_pkl(path, gt):
    """Rescore + OKS-NMS exactly as AnimalAP10KDataset.evaluate. Returns
    (kept detections, all pre-NMS entries with a 'kept' flag)."""
    with open(path, "rb") as f:
        results = pickle.load(f)
    per_img = {}
    for r in results:
        for i, img_path in enumerate(r["image_paths"]):
            name = img_path.replace("\\", "/").split("/data/ap-10k/data/")[-1]
            img_id = gt.name2id[name]
            per_img.setdefault(img_id, []).append({
                "keypoints": r["preds"][i], "area": float(r["boxes"][i][4]),
                "score": float(r["boxes"][i][5]), "bbox_id": int(r["bbox_ids"][i]),
                "image_id": img_id})
    for img_id, ents in per_img.items():
        for e in ents:
            e["category_id"] = gt.crop_ann[img_id][e["bbox_id"]].get("category_id")
    kept, everything = [], []
    for img_id, ents in per_img.items():
        ents = sorted(ents, key=lambda e: e["bbox_id"])
        for e in ents:
            s = e["keypoints"][:, 2]
            valid = s[s > VIS_THR]
            e["score"] = (valid.mean() if len(valid) else 0.0) * e["score"]
        keep = set(oks_nms(ents))
        for k, e in enumerate(ents):
            e["kept"] = k in keep
            everything.append(e)
            if e["kept"]:
                kept.append(e)
    return kept, everything


def detections_from_json(path):
    out = []
    for d in json.loads(Path(path).read_text()):
        out.append({"image_id": d["image_id"], "score": d["score"], "category_id": d.get("category_id"),
                    "keypoints": np.array(d["keypoints"]).reshape(-1, 3)})
    return out


# ------------------------------------------------------------ COCOeval (kpts)
def coco_oks(gt_ann, kpts):
    """xtcocotools computeOks for one gt and one detection (use_area=True)."""
    g = np.array(gt_ann["keypoints"], dtype=float)
    xg, yg, vg = g[0::3], g[1::3], g[2::3]
    k1 = np.count_nonzero(vg > 0)
    xd, yd = kpts[:, 0], kpts[:, 1]
    if k1 > 0:
        dx, dy = xd - xg, yd - yg
    else:
        bx, by, bw, bh = gt_ann["bbox"]
        x0, x1, y0, y1 = bx - bw, bx + bw * 2, by - bh, by + bh * 2
        z = np.zeros(len(xd))
        dx = np.maximum(z, x0 - xd) + np.maximum(z, xd - x1)
        dy = np.maximum(z, y0 - yd) + np.maximum(z, yd - y1)
    e = (dx ** 2 + dy ** 2) / VARS / (gt_ann["area"] + np.spacing(1)) / 2
    if k1 > 0:
        e = e[vg > 0]
    return float(np.exp(-e).sum() / e.shape[0])


def evaluate_image(gt_anns, dets):
    """Greedy COCO matching for one image, area range 'all'."""
    gts = [g for g in gt_anns if not g.get("iscrowd", 0)]
    gt_ig = np.array([int(g.get("num_keypoints", 1) == 0) for g in gts])
    gorder = np.argsort(gt_ig, kind="mergesort")
    gts, gt_ig = [gts[i] for i in gorder], gt_ig[gorder]
    dets = sorted(dets, key=lambda d: -d["score"])[:MAX_DETS]
    T, D, G = len(IOU_THRS), len(dets), len(gts)
    ious = np.array([[coco_oks(g, d["keypoints"]) for g in gts] for d in dets]).reshape(D, G)
    gtm, dtm, dt_ig = np.zeros((T, G)), np.zeros((T, D), bool), np.zeros((T, D), bool)
    for t, thr in enumerate(IOU_THRS):
        for di in range(D):
            best, m = min(thr, 1 - 1e-10), -1
            for gi in range(G):
                if gtm[t, gi] > 0:
                    continue
                if m > -1 and gt_ig[m] == 0 and gt_ig[gi] == 1:
                    break
                if ious[di, gi] < best:
                    continue
                best, m = ious[di, gi], gi
            if m == -1:
                continue
            dt_ig[t, di], dtm[t, di], gtm[t, m] = gt_ig[m], True, 1
    return {"scores": np.array([d["score"] for d in dets]), "tp": dtm, "ig": dt_ig,
            "npig": int((gt_ig == 0).sum()), "ious": ious}


def per_image(gt, dets, pooled=False):
    """Match results per image and category: {image_id: {category_id: result}}.

    pooled=True (or detections without category_id) evaluates all categories as
    one, which equals the official AP only for a single species."""
    pooled = pooled or any(d.get("category_id") is None for d in dets)
    by_img = {}
    for d in dets:
        by_img.setdefault(d["image_id"], []).append(d)
    out = {}
    for i in gt.image_ids:
        gts, ds = gt.anns.get(i, []), by_img.get(i, [])
        if pooled:
            out[i] = {None: evaluate_image(gts, ds)}
            continue
        cats = {g["category_id"] for g in gts} | {d["category_id"] for d in ds}
        out[i] = {c: evaluate_image([g for g in gts if g["category_id"] == c],
                                    [d for d in ds if d["category_id"] == c]) for c in cats}
    return out


def _ap_ar(entries):
    """COCO AP/AR of one category over a list of per-image match results."""
    npig = sum(e["npig"] for e in entries)
    if npig == 0:
        return None
    scores = np.concatenate([e["scores"] for e in entries])
    tp = np.concatenate([e["tp"] for e in entries], axis=1)
    ig = np.concatenate([e["ig"] for e in entries], axis=1)
    order = np.argsort(-scores, kind="mergesort")
    tp, ig = tp[:, order], ig[:, order]
    tps = np.cumsum(tp & ~ig, axis=1).astype(float)
    fps = np.cumsum(~tp & ~ig, axis=1).astype(float)
    aps, ars = [], []
    for t in range(len(IOU_THRS)):
        rc = tps[t] / npig
        pr = tps[t] / (fps[t] + tps[t] + np.spacing(1))
        ars.append(rc[-1] if len(rc) else 0.0)
        pr = pr.tolist()
        for k in range(len(pr) - 1, 0, -1):
            pr[k - 1] = max(pr[k - 1], pr[k])
        q = np.zeros(len(REC_THRS))
        inds = np.searchsorted(rc, REC_THRS, side="left")
        for ri, pi in enumerate(inds):
            if pi < len(pr):
                q[ri] = pr[pi]
        aps.append(q.mean())
    return float(np.mean(aps)), float(np.mean(ars))


def per_category(cache, image_list):
    """{category_id: (AP, AR)} over a multiset of images (categories with ground truth only)."""
    groups = {}
    for i in image_list:
        for c, e in cache[i].items():
            groups.setdefault(c, []).append(e)
    out = {}
    for c, entries in groups.items():
        r = _ap_ar(entries)
        if r is not None:
            out[c] = r
    return out


def accumulate(cache, image_list):
    """Official AP/AR: unweighted mean over categories (COCOeval useCats=1)."""
    cats = per_category(cache, image_list)
    if not cats:
        return np.nan, np.nan
    return (float(np.mean([v[0] for v in cats.values()])),
            float(np.mean([v[1] for v in cats.values()])))
