"""Dependency-light CenterPoint-style detection head (single task, no mm* deps).

Reimplements the CenterHead training/decoding semantics needed for the PCCR
detection task on top of a BEV feature map, in pure torch/numpy:
- gaussian heatmap targets (CornerNet radius),
- gaussian focal loss + masked L1 regression,
- decoding with local-max peak picking and per-class circle NMS.

This is a faithful port of mmdet3d's CenterHead semantics, not a reduced model; only the
compiled mmcv ops are avoided.

Grid convention (matches the tokenizer's BEV scatter): feature map (B, C, H, W)
where rows (dim -2) index x and cols (dim -1) index y, cell i covering
[fov_min + i * res, fov_min + (i + 1) * res). This is the layout the pretraining
loss supervises (bev index = x_bin * W + y_bin); do not transpose it.

Boxes are 7-dim [x, y, z_center, l, w, h, yaw] (dims (l, w, h) = (x, y, z)
extents at yaw=0, yaw about +z), the convention of the PCCR ann_infos.
"""

import numpy as np
import torch
import torch.nn as nn


def gaussian_radius(det_size, min_overlap=0.1):
    """CornerNet radius so that corners shifted by r still give IoU >= min_overlap."""
    height, width = det_size

    a1 = 1
    b1 = height + width
    c1 = width * height * (1 - min_overlap) / (1 + min_overlap)
    sq1 = np.sqrt(b1 ** 2 - 4 * a1 * c1)
    r1 = (b1 + sq1) / 2

    a2 = 4
    b2 = 2 * (height + width)
    c2 = (1 - min_overlap) * width * height
    sq2 = np.sqrt(b2 ** 2 - 4 * a2 * c2)
    r2 = (b2 + sq2) / 2

    a3 = 4 * min_overlap
    b3 = -2 * min_overlap * (height + width)
    c3 = (min_overlap - 1) * width * height
    sq3 = np.sqrt(b3 ** 2 - 4 * a3 * c3)
    r3 = (b3 + sq3) / 2
    return min(r1, r2, r3)


def draw_gaussian(heatmap, center, radius, k=1):
    """Draw a 2D gaussian peak on heatmap (H, W) at integer center (row, col)."""
    diameter = 2 * radius + 1
    sigma = diameter / 6
    m, n = radius, radius
    y, x = np.ogrid[-m:m + 1, -n:n + 1]
    gaussian = np.exp(-(x * x + y * y) / (2 * sigma * sigma))
    gaussian[gaussian < np.finfo(gaussian.dtype).eps * gaussian.max()] = 0
    gaussian = torch.from_numpy(gaussian).to(heatmap)

    row, col = int(center[0]), int(center[1])
    height, width = heatmap.shape

    top, bottom = min(row, radius), min(height - row, radius + 1)
    left, right = min(col, radius), min(width - col, radius + 1)

    masked_heatmap = heatmap[row - top:row + bottom, col - left:col + right]
    masked_gaussian = gaussian[radius - top:radius + bottom,
                               radius - left:radius + right]
    if min(masked_gaussian.shape) > 0 and min(masked_heatmap.shape) > 0:
        torch.max(masked_heatmap, masked_gaussian * k, out=masked_heatmap)
    return heatmap


def gaussian_focal_loss(pred, gaussian_target, alpha=2.0, gamma=4.0, eps=1e-12):
    """Per-element focal loss on a gaussian-smoothed target heatmap."""
    pos_weights = gaussian_target.eq(1)
    neg_weights = (1 - gaussian_target).pow(gamma)
    pos_loss = -(pred + eps).log() * (1 - pred).pow(alpha) * pos_weights
    neg_loss = -(1 - pred + eps).log() * pred.pow(alpha) * neg_weights
    return pos_loss + neg_loss


def circle_nms(centers, scores, radius):
    """Greedy distance-based suppression. centers (N, 2), scores (N,) numpy."""
    order = scores.argsort()[::-1]
    keep = []
    kept_centers = np.empty((0, 2), dtype=np.float64)
    r2 = radius * radius
    for i in order:
        c = centers[i]
        if len(kept_centers) > 0:
            d2 = ((kept_centers - c[None]) ** 2).sum(axis=1)
            if (d2 < r2).any():
                continue
        keep.append(i)
        kept_centers = np.vstack([kept_centers, c[None]])
    return np.array(keep, dtype=np.int64)


class ConvBlock(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )


class CenterHeadLite(nn.Module):
    # Suppression radii in meters, CenterPoint-style per-class tuning.
    DEFAULT_NMS_RADIUS = {
        "car": 4.0,
        "truck": 7.0,
        "bus": 7.0,
        "bicycle": 0.85,
        "motorcycle": 0.85,
        "adult": 0.175,
        "child": 0.175,
        "traffic_sign": 0.3,
        "traffic_light": 0.3,
    }

    def __init__(
        self,
        in_channels,
        class_names,
        bev_size=(128, 128),
        bev_fov=((-51.2, 51.2), (-51.2, 51.2)),
        share_channels=64,
        max_objs=500,
        gaussian_overlap=0.1,
        min_radius=2,
        heatmap_weight=1.0,
        bbox_weight=0.25,
        nms_radius=None,
    ):
        super().__init__()
        self.class_names = tuple(class_names)
        self.num_classes = len(self.class_names)
        self.bev_h, self.bev_w = bev_size
        self.fov = np.asarray(bev_fov, dtype=np.float64)  # (2, 2): [(x0,x1),(y0,y1)]
        self.res_x = (self.fov[0, 1] - self.fov[0, 0]) / self.bev_h
        self.res_y = (self.fov[1, 1] - self.fov[1, 0]) / self.bev_w
        self.max_objs = max_objs
        self.gaussian_overlap = gaussian_overlap
        self.min_radius = min_radius
        self.heatmap_weight = heatmap_weight
        self.bbox_weight = bbox_weight
        radius_by_name = dict(self.DEFAULT_NMS_RADIUS)
        if nms_radius:
            radius_by_name.update(nms_radius)
        self.nms_radius = [radius_by_name.get(name, 1.0) for name in self.class_names]

        self.shared = nn.Sequential(
            ConvBlock(in_channels, share_channels),
            ConvBlock(share_channels, share_channels),
        )
        # (name, out_dim): reg = sub-cell (row, col) offset, height = z center,
        # dim = log(l, w, h), rot = (sin yaw, cos yaw)
        self.branch_specs = (("heatmap", self.num_classes), ("reg", 2),
                             ("height", 1), ("dim", 3), ("rot", 2))
        self.branches = nn.ModuleDict()
        for name, out_dim in self.branch_specs:
            self.branches[name] = nn.Sequential(
                ConvBlock(share_channels, share_channels),
                nn.Conv2d(share_channels, out_dim, 1),
            )
        nn.init.constant_(self.branches["heatmap"][-1].bias, -2.19)

    def forward(self, x):
        x = self.shared(x)
        return {name: branch(x) for name, branch in self.branches.items()}

    @torch.no_grad()
    def get_targets(self, gt_boxes, gt_labels, device):
        """Build training targets for one batch (lists of per-sample tensors)."""
        B = len(gt_boxes)
        heatmap = torch.zeros(
            B, self.num_classes, self.bev_h, self.bev_w, device=device)
        anno = torch.zeros(B, self.max_objs, 8, device=device)
        inds = torch.zeros(B, self.max_objs, dtype=torch.long, device=device)
        mask = torch.zeros(B, self.max_objs, dtype=torch.bool, device=device)

        for b in range(B):
            boxes = gt_boxes[b].cpu().numpy()
            labels = gt_labels[b].cpu().numpy()
            n = 0
            for box, label in zip(boxes, labels):
                if n >= self.max_objs:
                    break
                x, y, z, l, w, h, yaw = box[:7]
                coor_row = (x - self.fov[0, 0]) / self.res_x
                coor_col = (y - self.fov[1, 0]) / self.res_y
                row, col = int(coor_row), int(coor_col)
                if not (0 <= row < self.bev_h and 0 <= col < self.bev_w):
                    continue
                if l <= 0 or w <= 0:
                    continue
                radius = gaussian_radius(
                    (l / self.res_x, w / self.res_y), self.gaussian_overlap)
                radius = max(self.min_radius, int(radius))
                draw_gaussian(heatmap[b, int(label)], (row, col), radius)

                inds[b, n] = row * self.bev_w + col
                mask[b, n] = True
                anno[b, n] = torch.tensor(
                    [coor_row - row, coor_col - col, z,
                     np.log(l), np.log(w), np.log(max(h, 1e-3)),
                     np.sin(yaw), np.cos(yaw)],
                    device=device)
                n += 1
        return heatmap, anno, inds, mask

    def loss(self, preds, gt_boxes, gt_labels):
        device = preds["heatmap"].device
        heatmap_gt, anno_gt, inds, mask = self.get_targets(
            gt_boxes, gt_labels, device)

        heatmap = torch.clamp(preds["heatmap"].sigmoid(), 1e-4, 1 - 1e-4)
        num_pos = heatmap_gt.eq(1).sum().clamp(min=1).float()
        loss_heatmap = gaussian_focal_loss(heatmap, heatmap_gt).sum() / num_pos

        # Gather regression predictions at GT cells: (B, max_objs, 8)
        pred_box = torch.cat(
            [preds["reg"], preds["height"], preds["dim"], preds["rot"]], dim=1)
        B, C = pred_box.shape[:2]
        pred_box = pred_box.view(B, C, -1).transpose(1, 2)  # (B, H*W, 8)
        pred_at_gt = pred_box.gather(
            1, inds.unsqueeze(-1).expand(-1, -1, C))

        num = mask.sum().clamp(min=1).float()
        l1 = (pred_at_gt - anno_gt).abs() * mask.unsqueeze(-1)
        # NOTE: normalized per component (/C); BEVDet's CenterHead divides by
        # N_objects only, i.e. its effective regression weight is C=8x larger.
        loss_bbox = l1.sum() / (num * C)

        # Per-component monitoring terms (match BEVDet's task_specific logs).
        components = {"xy": (0, 2), "z": (2, 3), "whl": (3, 6), "yaw": (6, 8)}
        losses = {
            "loss_heatmap": loss_heatmap * self.heatmap_weight,
            "loss_bbox": loss_bbox * self.bbox_weight,
            "loss": loss_heatmap * self.heatmap_weight + loss_bbox * self.bbox_weight,
        }
        for name, (a, b) in components.items():
            losses[f"loss_{name}"] = (
                l1[..., a:b].sum() / (num * (b - a))).detach() * self.bbox_weight
        return losses

    @torch.no_grad()
    def decode(self, preds, score_thr=0.05, topk=500, max_num=500):
        """Decode predictions to per-sample (boxes (M, 7), scores, labels)."""
        heatmap = preds["heatmap"].sigmoid()
        # Peak picking: keep local maxima only (3x3).
        peaks = torch.nn.functional.max_pool2d(
            heatmap, 3, stride=1, padding=1)
        heatmap = heatmap * (peaks == heatmap)

        B, K, H, W = heatmap.shape
        pred_box = torch.cat(
            [preds["reg"], preds["height"], preds["dim"], preds["rot"]], dim=1)
        pred_box = pred_box.view(B, 8, -1)

        results = []
        for b in range(B):
            scores, flat_inds = heatmap[b].reshape(-1).topk(min(topk, K * H * W))
            keep = scores > score_thr
            scores, flat_inds = scores[keep], flat_inds[keep]
            labels = flat_inds // (H * W)
            cell = flat_inds % (H * W)
            rows = (cell // W).float()
            cols = (cell % W).float()

            reg = pred_box[b][:, cell].transpose(0, 1)  # (M, 8)
            x = self.fov[0, 0] + (rows + reg[:, 0]) * self.res_x
            y = self.fov[1, 0] + (cols + reg[:, 1]) * self.res_y
            z = reg[:, 2]
            dims = reg[:, 3:6].exp()
            yaw = torch.atan2(reg[:, 6], reg[:, 7])
            boxes = torch.stack(
                [x, y, z, dims[:, 0], dims[:, 1], dims[:, 2], yaw], dim=1)

            boxes_np = boxes.float().cpu().numpy()
            scores_np = scores.float().cpu().numpy()
            labels_np = labels.cpu().numpy()
            keep_all = []
            for cls in np.unique(labels_np):
                cls_idx = np.where(labels_np == cls)[0]
                kept = circle_nms(
                    boxes_np[cls_idx, :2], scores_np[cls_idx],
                    self.nms_radius[int(cls)])
                keep_all.append(cls_idx[kept])
            if keep_all:
                keep_all = np.concatenate(keep_all)
                order = scores_np[keep_all].argsort()[::-1][:max_num]
                keep_all = keep_all[order]
            else:
                keep_all = np.empty(0, dtype=np.int64)

            results.append({
                "boxes": boxes_np[keep_all],
                "scores": scores_np[keep_all],
                "labels": labels_np[keep_all],
            })
        return results
