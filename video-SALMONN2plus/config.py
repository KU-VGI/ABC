import os
import sys

MODEL_PATH = "tsinghua-ee/video-SALMONN2_plus_3B_full"

# Modality query prompt X_m used by SCMC to estimate the modality weights.
MODALITY_QUERY_PROMPT = "To answer this question, which modality is needed (audio or video): "

# Hyperparameters reported in the paper for video-SALMONN2+.
ABC_DEFAULTS = dict(
    layer_start=29, layer_end=32,      # IAB on layers 29-31
    gamma=0.7,
    tau=2.0, k=1.0,
    alpha_sup=0.3, alpha_res=1.2,      # audio  (suppression / restoration)
    beta_sup=1.0, beta_res=1.2,        # visual (suppression / restoration)
)

# Official video-SALMONN 2 repository cloned by setup.sh.
SALMONN_DIR = os.environ.get(
    "VIDEO_SALMONN2_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "video-SALMONN-2"),
)


def add_salmonn_to_path():
    path = os.path.abspath(os.path.join(SALMONN_DIR, "video_SALMONN2_plus"))
    if not os.path.isdir(os.path.join(path, "qwenvl")):
        raise FileNotFoundError(
            f"video-SALMONN 2+ code not found at {path}. Run `bash video-SALMONN2plus/setup.sh` first "
            "or set VIDEO_SALMONN2_DIR."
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
    g.add_argument("--tau", type=float, default=d["tau"], help="SCMC gate threshold")
    g.add_argument("--k", type=float, default=d["k"], help="SCMC gate slope")
    g.add_argument("--alpha-sup", type=float, default=d["alpha_sup"], help="audio suppression")
    g.add_argument("--alpha-res", type=float, default=d["alpha_res"], help="audio restoration")
    g.add_argument("--beta-sup", type=float, default=d["beta_sup"], help="visual suppression")
    g.add_argument("--beta-res", type=float, default=d["beta_res"], help="visual restoration")
    return parser


def abc_kwargs(args):
    return dict(
        layer_start=args.layer_start, layer_end=args.layer_end, gamma=args.gamma,
        tau=args.tau, k=args.k,
        alpha_sup=args.alpha_sup, alpha_res=args.alpha_res,
        beta_sup=args.beta_sup, beta_res=args.beta_res,
    )
