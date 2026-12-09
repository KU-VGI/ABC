import os
import sys

# Modality query prompt X_m used by SCMC to estimate the modality weights (w_a, w_v).
MODALITY_QUERY_PROMPT = "To answer this question, which modality is needed (audio or video): "

# Hyperparameters reported in the paper for VideoLLaMA2-AV.
ABC_DEFAULTS = dict(
    layer_start=23, layer_end=28,      # IAB on layers 23-27
    gamma=2.0,
    tau_a=2.0, k_gate_a=1.0,
    tau_v=2.0, k_gate_v=1.0,
    alpha_sup_a=1.0, alpha_res_a=0.75,
    beta_sup_v=1.0, beta_res_v=0.2,
)

# Official VideoLLaMA2 (audio_visual branch) cloned by setup.sh.
VIDEOLLAMA2_DIR = os.environ.get(
    "VIDEOLLAMA2_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "VideoLLaMA2"),
)


def add_videollama2_to_path():
    path = os.path.abspath(VIDEOLLAMA2_DIR)
    if not os.path.isdir(os.path.join(path, "videollama2")):
        raise FileNotFoundError(
            f"VideoLLaMA2 not found at {path}. Run `bash VideoLLaMA2/setup.sh` first "
            "or set VIDEOLLAMA2_DIR."
        )
    if path not in sys.path:
        sys.path.insert(0, path)


def add_abc_args(parser):
    """Command-line options for the ABC hyperparameters (defaults = paper)."""
    d = ABC_DEFAULTS
    g = parser.add_argument_group("ABC")
    g.add_argument("--layer-start", type=int, default=d["layer_start"], help="first IAB layer")
    g.add_argument("--layer-end", type=int, default=d["layer_end"], help="IAB is applied to [layer-start, layer-end)")
    g.add_argument("--gamma", type=float, default=d["gamma"], help="IAB strength")
    g.add_argument("--tau", type=float, default=d["tau_a"], help="SCMC gate threshold (both modalities)")
    g.add_argument("--k", type=float, default=d["k_gate_a"], help="SCMC gate slope (both modalities)")
    g.add_argument("--alpha-sup", type=float, default=d["alpha_sup_a"], help="audio suppression")
    g.add_argument("--alpha-res", type=float, default=d["alpha_res_a"], help="audio restoration")
    g.add_argument("--beta-sup", type=float, default=d["beta_sup_v"], help="visual suppression")
    g.add_argument("--beta-res", type=float, default=d["beta_res_v"], help="visual restoration")
    return parser


def abc_kwargs(args):
    return dict(
        layer_start=args.layer_start, layer_end=args.layer_end, gamma=args.gamma,
        tau_a=args.tau, k_gate_a=args.k, tau_v=args.tau, k_gate_v=args.k,
        alpha_sup_a=args.alpha_sup, alpha_res_a=args.alpha_res,
        beta_sup_v=args.beta_sup, beta_res_v=args.beta_res,
    )
