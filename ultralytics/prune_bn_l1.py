import argparse
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn as nn
import torch_pruning as tp

from ultralytics import YOLO
from ultralytics.nn.modules import C2f
from ultralytics.nn.modules.head import Detect
from ultralytics.nn.modules.wd import CSPOKM, PENet


class SafeBNScaleImportance(tp.importance.GroupMagnitudeImportance):
    """BN-gamma importance that skips invalid dependency indexes from complex YOLO concat groups."""

    def __init__(self, group_reduction="mean", normalizer="mean"):
        super().__init__(p=1, group_reduction=group_reduction, normalizer=normalizer, bias=False)

    @torch.no_grad()
    def __call__(self, group):
        group_imp = []
        group_idxs = []
        for i, (dep, idxs) in enumerate(group):
            layer = dep.layer
            if not isinstance(layer, nn.modules.batchnorm._BatchNorm) or not layer.affine:
                continue
            if dep.pruning_fn != tp.prune_batchnorm_out_channels:
                continue

            idxs_tensor = torch.as_tensor(idxs, device=layer.weight.device, dtype=torch.long)
            valid = idxs_tensor < layer.weight.numel()
            if not bool(valid.any()):
                continue

            root_idxs = torch.as_tensor(group[i].root_idxs, device=layer.weight.device, dtype=torch.long)
            local_imp = layer.weight.data[idxs_tensor[valid]].abs()
            group_imp.append(local_imp)
            group_idxs.append(root_idxs[valid].tolist())

        if not group_imp:
            return None
        group_imp = self._reduce(group_imp, group_idxs)
        return self._normalize(group_imp, self.normalizer)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default="/root/autodl-tmp/ultralytics/runs/detect/runs/train/tib/yolov8n_wd_constraint/weights/best.pt")
    parser.add_argument("--save", type=str, default="runs/prune/tib/pruned/pruned.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--ratio", type=float, default=0.5)
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)

    yolo = YOLO(args.weights)
    model = yolo.model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(True)

    example_inputs = torch.randn(1, 3, args.imgsz, args.imgsz).to(device)

    ignored_layers = []
    for m in model.modules():
        if isinstance(m, C2f):
            ignored_layers.append(m.cv1.conv)
            for block in m.m:
                ignored_layers.append(block.cv1.conv)
                ignored_layers.append(block.cv2.conv)
        elif isinstance(m, CSPOKM):
            ignored_layers.append(m.cv1.conv)
        elif isinstance(m, PENet):
            for submodule in m.modules():
                if isinstance(submodule, nn.Conv2d):
                    ignored_layers.append(submodule)

    detect = model.model[-1]
    if isinstance(detect, Detect):
        for seq in detect.cv2:
            ignored_layers.append(seq[-1])  # bbox final conv
        for seq in detect.cv3:
            ignored_layers.append(seq[-1])  # cls final conv
        if hasattr(detect, "dfl") and hasattr(detect.dfl, "conv"):
            ignored_layers.append(detect.dfl.conv)
        if hasattr(detect, "one2one_cv2"):
            for seq in detect.one2one_cv2:
                ignored_layers.append(seq[-1])
        if hasattr(detect, "one2one_cv3"):
            for seq in detect.one2one_cv3:
                ignored_layers.append(seq[-1])
    ignored_layers = list(dict.fromkeys(ignored_layers))

    base_macs, base_params = tp.utils.count_ops_and_params(model, example_inputs)
    print(f"Before pruning: MACs={base_macs / 1e9:.4f}G, Params={base_params / 1e6:.4f}M")

    importance = SafeBNScaleImportance()

    pruner = tp.pruner.BasePruner(
        model,
        example_inputs,
        importance=importance,
        pruning_ratio=args.ratio,
        ignored_layers=ignored_layers,
        round_to=8,
    )

    group_count = 0
    for group in pruner.step(interactive=True):
        group_count += 1
        group.prune()
    print(f"Pruned groups: {group_count}")

    pruned_macs, pruned_params = tp.utils.count_ops_and_params(model, example_inputs)
    print(f"After pruning:  MACs={pruned_macs / 1e9:.4f}G, Params={pruned_params / 1e6:.4f}M")

    model.eval()
    model.is_pruned = True
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    ckpt = {
        "model": deepcopy(model).half(),
        "ema": None,
        "train_args": getattr(model, "args", {}),
    }
    torch.save(ckpt, save_path)
    print(f"Saved pruned model to: {save_path}")


if __name__ == "__main__":
    main()
