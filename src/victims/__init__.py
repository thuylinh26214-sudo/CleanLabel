from .stgnn import STGNN
from .simple_transformer import SimpleTransformer
from .stgcn import STGCN


def build_model(kind, N, len_in, len_out, A, cfg):
    if kind == "stgnn":
        return STGNN(N, len_in, len_out, A, hidden=cfg.hidden_dim, n_layers=cfg.n_layers)
    if kind == "stgcn":
        return STGCN(N, len_in, len_out, A, hidden=cfg.hidden_dim, n_layers=cfg.n_layers,
                     K=cfg.get("cheb_k", 3))
    if kind == "simple_transformer":
        return SimpleTransformer(N, len_in, len_out, hidden=cfg.hidden_dim, n_layers=cfg.n_layers)
    raise ValueError(f"unknown victim {kind}")
