"""
Regenerate the per-class outputs of ConditionalDiffusionUNet_Unified.py
(plots, metric JSON files, per-class .mat files, visual-validation grids, the
combined multi-class .mat and the overview plot) from an already-trained
checkpoint, without retraining.

Generation is a pure function of the checkpoint and of the options given to
the training script, so the options that shaped the training pool and the
generation (--esa-max-per-class, --class-guidance, --mode-aware-classes,
--n-synth, --seed, ...) must be passed again, exactly as in the training
command. The checkpoint itself is never modified. The same generation code
as the training script is used (generate_outputs), so a regeneration and a
fresh run differ only in the weights they start from.

Outputs go to --out-dir (by default the directory of this script).
"""
import os
import sys

import torch

_DIFF_DIR = os.path.dirname(os.path.abspath(__file__))
_UTILS_DIR = os.path.join(os.path.dirname(_DIFF_DIR), "Utils")
sys.path.insert(0, _DIFF_DIR)
sys.path.insert(0, _UTILS_DIR)

import common_utils as cu
import common_utils_V3 as cu3
from ConditionalDiffusionUNet_ProofOfConcept import ConditionalUNet1D
import ConditionalDiffusionUNet_Unified as unified


def main():
    """Rebuild the training pool, load the checkpoint and run the output generation of the training script with the given options."""
    parser = unified.build_arg_parser()
    parser.add_argument("--ckpt", type=str, default=os.path.join(_DIFF_DIR, "ConditionalDiffusionUNet_Unified.pth"),
                        help="Checkpoint to generate from.")
    args = parser.parse_args()

    cu.set_seed(args.seed)
    device = cu.get_device(args.cpu)
    out_dir = cu.resolve_out_dir(args, __file__)
    print(f"Using device: {device}")

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    class_names = ckpt["class_names"]
    class_sources = ckpt["class_sources"]
    seg_len = ckpt["seg_len"]

    # The pool is rebuilt with the training options (a cap of 0 means no cap),
    # then checked against the checkpoint so that classes and window length agree.
    data, labels, loaded_names, loaded_sources = unified.load_unified_pool(
        args.common_length, args.seed, args.dataset_root,
        esa_max_windows=args.esa_max_per_class or None)
    if loaded_names != class_names or loaded_sources != class_sources:
        raise RuntimeError(f"Class order mismatch between checkpoint and freshly loaded data: "
                           f"{class_names} vs {loaded_names}")
    if data.shape[1] != ckpt["full_seq_length"]:
        raise RuntimeError(f"Window length mismatch: checkpoint {ckpt['full_seq_length']}, data {data.shape[1]}")

    # Real segments extracted with the same detectors as in training.
    segments, seg_labels, _, _ = cu3.extract_anomaly_segments(data, labels, class_names, seg_len=seg_len)

    net = ConditionalUNet1D(num_classes=len(class_names), base_ch=ckpt["base_ch"]).to(device)
    net.load_state_dict(ckpt["state_dict"])

    unified.generate_outputs(net, args, out_dir, device, data, labels, class_names, class_sources,
                             segments, seg_labels, seg_len, ckpt["position_stats"])
    print("Checkpoint left untouched.")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"\n[regenerate_official_outputs] Fatal error: {exc}", file=sys.stderr)
        sys.exit(1)
