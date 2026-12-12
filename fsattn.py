"""
BERTology-meets-Biology (Vig et al., ICLR 2021) attention analysis, adapted to
fold-switching proteins and ESM-2.

What is kept from the paper / the salesforce `provis` repo
----------------------------------------------------------
* contact  = C-alpha distance < 8 A                       (provis datasets.py)
* only pairs with |i-j| >= 6 can count as contacts         (provis datasets.py)
* raw, directional attention a[i -> j] (no symmetrization, no APC)
* special tokens removed: <cls> (first) and <eos> (last)   (ESM-2's [CLS]/[SEP])
* metric p_a(f) = #{a_ij > theta and f(i,j)} / #{a_ij > theta},  theta = 0.3   (Eq. 1)
* continuous variant  sum a_ij f(i,j) / sum a_ij               (Appendix B.1)
* significance: proportion vs background frequency, Bonferroni over all heads (App. B.2)

What changes for fold switchers
-------------------------------
* f(i,j) is no longer one contact map but a family: fold-1, fold-2, shared, fold-1-unique,
  fold-2-unique. The question "does a head store both folds?" becomes "is a head enriched
  for fold-1-unique AND fold-2-unique contacts?".
* Two structures are mapped onto one model input sequence (the longer SEQRES) by alignment.
  Pairs involving a residue unresolved in EITHER structure are not labelled.
* The paper aggregates over 5000 sequences and needs >= 100 high-confidence arcs per head;
  here we look at one protein at a time, so the minimum-arc filter is much lower.
* Heads that are obviously not structural are flagged (attention sinks on <cls>/<eos>,
  purely local/positional heads, heads with ~no high-confidence arcs).
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field

import numpy as np

AA20 = "ACDEFGHIKLMNPQRSTVWY"
THREE_TO_ONE_EXTRA = {"MSE": "M", "SEC": "C", "PYL": "K", "HYP": "P", "MLY": "K", "CSO": "C"}

# ----------------------------------------------------------------------------------------
# Paper defaults
# ----------------------------------------------------------------------------------------
THETA = 0.3
CONTACT_A = 8.0
CONTACT_ATOM = "CA"   # paper (TAPE/ProteinNet) uses C-alpha; "CB" = CB with CA for Gly
MIN_SEP = 6

# Category colours used everywhere
COLORS = {"shared": (0.45, 0.45, 0.45), "f1u": (0.12, 0.38, 0.95), "f2u": (0.92, 0.15, 0.10)}


# ----------------------------------------------------------------------------------------
# Fold-switcher registry
# ----------------------------------------------------------------------------------------
CURATED = [
    dict(name="KaiB", fold1=dict(pdb="2qke", chain="E", label="KaiB ground (2QKE)"),
         fold2=dict(pdb="5jyt", chain="A", label="KaiB fold-switched (5JYT)"),
         frag="LAKVLPPPVRRIIGDLSNREKVLIGLDLLYEEIGD",
         note="The example in the proposal (Fig. S14 of the categorical-Jacobian paper)."),
    dict(name="RfaH", fold1=dict(pdb="2oug", chain="C", label="RfaH CTD alpha (2OUG)"),
         fold2=dict(pdb="2lcl", chain="A", label="RfaH CTD beta (2LCL)"),
         frag="AFEGFQAIFTEPDGEARSMLLLNLINKEIKHSVKNTEFRKL",
         note="2OUG is full length, 2LCL is the isolated CTD: only the CTD is co-observed."),
    dict(name="CLIC1", fold1=dict(pdb="1k0n", chain="A", label="CLIC1 soluble (1K0N)"),
         fold2=dict(pdb="1rk4", chain="B", label="CLIC1 oxidized (1RK4)"),
         frag="KGVTFNVTTVDTKRRTETVQKLCPGGELPFLLYGTEVHTDTN"),
    dict(name="XCL1", fold1=dict(pdb="1j9o", chain="A", label="XCL1 chemokine (1J9O)"),
         fold2=dict(pdb="2jp1", chain="A", label="XCL1 beta-sandwich (2JP1)")),
    dict(name="Mad2", fold1=dict(pdb="1duj", chain="A", label="O-Mad2 (1DUJ)"),
         fold2=dict(pdb="1s2h", chain="A", label="C-Mad2 (1S2H)")),
]


def load_porter_looger(path="data/porter_looger_TableS1.csv"):
    """Porter & Looger 2018 Table S1 -> registry entries named like '2qkeE_5jytA'."""
    out = []
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    for parts in rows[1:]:
        if len(parts) < 2:
            continue
        t1, t2 = parts[0].strip(), parts[1].strip()
        if len(t1) < 5 or len(t2) < 5:
            continue
        frag = parts[2].strip() if len(parts) > 2 else ""
        out.append(dict(name=f"{t1}_{t2}",
                        fold1=dict(pdb=t1[:4].lower(), chain=t1[4:], label=f"{t1[:4].upper()} {t1[4:]}"),
                        fold2=dict(pdb=t2[:4].lower(), chain=t2[4:], label=f"{t2[:4].upper()} {t2[4:]}"),
                        frag=frag or None))
    return out


# ----------------------------------------------------------------------------------------
# Structures -> two contact maps on one reference sequence
# ----------------------------------------------------------------------------------------
def _sanitize(s):
    return "".join(a if a in AA20 else "X" for a in s.upper())


def _align_map(obs_seq, ref_seq):
    """Global alignment obs->ref. Returns ({obs_idx: ref_idx}, identity over aligned pairs)."""
    from biotite.sequence import ProteinSequence
    from biotite.sequence.align import SubstitutionMatrix, align_optimal
    o, r = _sanitize(obs_seq), _sanitize(ref_seq)
    ali = align_optimal(ProteinSequence(o), ProteinSequence(r),
                        SubstitutionMatrix.std_protein_matrix(),
                        gap_penalty=(-10, -1), terminal_penalty=False)[0]
    m = {int(a): int(b) for a, b in ali.trace if a != -1 and b != -1}
    ident = float(np.mean([o[a] == r[b] for a, b in m.items()])) if m else 0.0
    return m, ident


def _seqres(cif, chain):
    """Canonical SEQRES one-letter sequence of an author chain id (None if not found)."""
    try:
        ep = cif.block["entity_poly"]
        strands = ep["pdbx_strand_id"].as_array(str)
        seqs = ep["pdbx_seq_one_letter_code_can"].as_array(str)
        for s_ids, s in zip(strands, seqs):
            if chain in [c.strip() for c in s_ids.split(",")]:
                return "".join(s.split())
    except Exception:
        pass
    return None


def fetch_chain(pdb_id, chain, cache_dir="pdb_cache", atom=CONTACT_ATOM):
    """-> (observed one-letter seq, per-residue coords [n,3], SEQRES or None)."""
    import biotite.structure as struc
    import biotite.structure.io.pdbx as pdbx
    from biotite.database import rcsb
    from biotite.sequence import ProteinSequence

    os.makedirs(cache_dir, exist_ok=True)
    path = rcsb.fetch(pdb_id.lower(), "bcif", cache_dir)
    cif = pdbx.BinaryCIFFile.read(path)
    atoms = pdbx.get_structure(cif, model=1)
    atoms = atoms[struc.filter_amino_acids(atoms) & (atoms.chain_id == chain)]
    if atoms.array_length() == 0:
        raise ValueError(f"{pdb_id} chain {chain}: no protein atoms (check the chain id)")
    seq, coords = [], []
    for res in struc.residue_iter(atoms):
        ca = res[res.atom_name == "CA"]
        cb = res[res.atom_name == "CB"]
        if atom == "CB" and cb.array_length() > 0:
            c = cb.coord[0]
        elif ca.array_length() > 0:
            c = ca.coord[0]
        else:
            continue
        name = res.res_name[0]
        try:
            aa = THREE_TO_ONE_EXTRA.get(name) or ProteinSequence.convert_letter_3to1(name)
        except Exception:
            aa = "X"
        seq.append(aa)
        coords.append(c)
    return "".join(seq), np.asarray(coords, float), _seqres(cif, chain)


@dataclass
class FoldPair:
    name: str
    seq: str                 # model input sequence (reference indexing)
    C1: np.ndarray           # [L, L] bool, contacts in fold 1 (only meaningful where obs1)
    C2: np.ndarray
    obs1: np.ndarray         # [L] bool, residue resolved in fold 1
    obs2: np.ndarray
    labels: tuple
    identity: tuple          # alignment identity of each structure to the reference
    frag: tuple | None = None   # (start, end) of the fold-switching fragment in reference indexing
    D1: np.ndarray | None = None  # distances (nan where unresolved), for hover/inspection
    D2: np.ndarray | None = None
    masks: dict = field(default_factory=dict)

    @property
    def L(self):
        return len(self.seq)


def _find_frag(frag, ref):
    if not frag:
        return None
    frag = _sanitize(frag)
    k = ref.find(frag)
    if k >= 0:
        return (k, k + len(frag))
    m, ident = _align_map(frag, ref)
    if not m or ident < 0.7:
        return None
    return (min(m.values()), max(m.values()) + 1)


def build_pair(entry, cache_dir="pdb_cache", atom=CONTACT_ATOM, cutoff=CONTACT_A,
               min_sep=MIN_SEP, reference="longer_seqres"):
    """entry: dict(name, fold1=dict(pdb, chain, label), fold2=..., [frag], [sequence])."""
    s1, x1, sr1 = fetch_chain(entry["fold1"]["pdb"], entry["fold1"]["chain"], cache_dir, atom)
    s2, x2, sr2 = fetch_chain(entry["fold2"]["pdb"], entry["fold2"]["chain"], cache_dir, atom)
    if entry.get("sequence"):
        ref = entry["sequence"]
    elif reference == "fold1":
        ref = sr1 or s1
    elif reference == "fold2":
        ref = sr2 or s2
    else:
        cands = [s for s in (sr1, sr2) if s] or [s1, s2]
        ref = max(cands, key=len)
    ref = _sanitize(ref)
    L = len(ref)

    def place(obs_seq, xyz):
        m, ident = _align_map(obs_seq, ref)
        src = np.array(sorted(m), int)
        dst = np.array([m[i] for i in src], int)
        D = np.full((L, L), np.nan)
        if len(src):
            d = np.linalg.norm(xyz[src][:, None] - xyz[src][None], axis=-1)
            D[np.ix_(dst, dst)] = d
        obs = np.zeros(L, bool)
        obs[dst] = True
        return D, obs, ident

    D1, obs1, id1 = place(s1, x1)
    D2, obs2, id2 = place(s2, x2)
    with np.errstate(invalid="ignore"):
        C1 = np.nan_to_num(D1, nan=np.inf) < cutoff
        C2 = np.nan_to_num(D2, nan=np.inf) < cutoff
    P = FoldPair(name=entry["name"], seq=ref, C1=C1, C2=C2, obs1=obs1, obs2=obs2,
                 labels=(entry["fold1"].get("label", "fold 1"), entry["fold2"].get("label", "fold 2")),
                 identity=(id1, id2), frag=_find_frag(entry.get("frag"), ref), D1=D1, D2=D2)
    P.masks = pair_masks(P, min_sep)
    return P


def pair_masks(P, min_sep=MIN_SEP):
    """Boolean [L, L] masks. All contact sets are restricted to `valid` pairs:
    |i-j| >= min_sep and both residues resolved in BOTH structures (so 'unique' means
    present-but-apart, not merely unresolved)."""
    L = P.L
    i, j = np.indices((L, L))
    co = P.obs1 & P.obs2
    valid = (np.abs(i - j) >= min_sep) & co[:, None] & co[None, :]
    c1, c2 = P.C1 & valid, P.C2 & valid
    return dict(valid=valid, fold1=c1, fold2=c2, union=c1 | c2, shared=c1 & c2,
                f1u=c1 & ~c2, f2u=c2 & ~c1, bg=valid & ~c1 & ~c2)


def describe(P):
    M = P.masks
    n = lambda k: int(M[k].sum() // 2)
    frag = f" frag={P.frag[0]}-{P.frag[1]}" if P.frag else ""
    return (f"{P.name}: L={P.L}  identity=({P.identity[0]:.2f}, {P.identity[1]:.2f})  "
            f"co-observed={int((P.obs1 & P.obs2).sum())}{frag}\n"
            f"  contacts (|i-j|>={MIN_SEP}, unordered pairs): shared={n('shared')}  "
            f"fold1-unique={n('f1u')}  fold2-unique={n('f2u')}  non-contact={n('bg')}")


# ----------------------------------------------------------------------------------------
# ESM-2 attention
# ----------------------------------------------------------------------------------------
def load_esm(model_name="facebook/esm2_t33_650M_UR50D", device=None):
    import torch
    from transformers import AutoTokenizer, EsmModel
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_name)
    # eager attention: the SDPA/flash kernels do not return attention probabilities
    model = EsmModel.from_pretrained(model_name, add_pooling_layer=False,
                                     attn_implementation="eager").to(device).eval()
    return model, tok, device


def get_attention(model, tok, seq, device="cpu"):
    """-> float32 [layers, heads, L+2, L+2] (index 0 = <cls>, -1 = <eos>), rows = 'from'."""
    import torch
    with torch.no_grad():
        enc = tok(seq, return_tensors="pt").to(device)
        out = model(**enc, output_attentions=True)
    A = torch.stack(out.attentions)[:, 0].float().cpu().numpy()
    assert A.shape[-1] == len(seq) + 2, "tokenizer did not produce one token per residue"
    return A


def apc(x):
    s1 = x.sum(-1, keepdims=True)
    s2 = x.sum(-2, keepdims=True)
    return x - s1 * s2 / (x.sum((-1, -2), keepdims=True) + 1e-8)


def residue_attention(A, mode="raw"):
    """Strip special tokens. mode: 'raw' (paper), 'sym' (a+a^T), 'sym_apc' (Rao et al. 2021)."""
    R = A[..., 1:-1, 1:-1]
    if mode == "raw":
        return R
    S = R + np.swapaxes(R, -1, -2)
    return apc(S) if mode == "sym_apc" else S


# ----------------------------------------------------------------------------------------
# Per-head scoring (Vig et al. Eq. 1 + App. B.1/B.2) and noise flags
# ----------------------------------------------------------------------------------------
FEATURES = ["union", "fold1", "fold2", "shared", "f1u", "f2u"]


def head_stats(A, P, theta=THETA, denom="all", min_arcs=20, sink_thresh=0.5, local_thresh=0.7,
               hub_thresh=0.15, alpha=0.05):
    """One row per head. Columns per feature f in FEATURES:
        pct_f   : proportion of high-confidence arcs (a > theta) that land on f      (Eq. 1)
        bg_f    : background frequency of f among the pairs in the denominator
        enr_f   : pct_f / bg_f
        cont_f  : continuous version, sum a f / sum a                                 (App. B.1)
        hits_f  : number of high-confidence arcs on f
        p_f     : binomial p (pct_f > bg_f), Bonferroni over all heads              (App. B.2)
    denom='all'   -> every residue pair counts in the denominator, as in provis (pairs with
                     |i-j| < 6 or unresolved residues count as non-contacts).
    denom='valid' -> only labelled pairs (|i-j| >= 6, resolved in both folds) count.
    Noise flags ('noise' column; 'noise_struct' omits the theta-dependent few-arcs flag):
      few-arcs : n_arcs < min_arcs
      sink     : mean attention mass on <cls>/<eos> > sink_thresh
      local    : share of residue attention within |i-j| < MIN_SEP > local_thresh
      hub      : share of residue attention received by the single most-attended residue > hub_thresh
                 (every residue looks at one position; such heads hit contacts along one row by chance)
    """
    import pandas as pd
    from scipy.stats import binom

    nl, nh = A.shape[:2]
    R = residue_attention(A, "raw")
    L = R.shape[-1]
    Rf = R.reshape(nl * nh, L * L)
    i, j = np.indices((L, L))
    local = (np.abs(i - j) < MIN_SEP).ravel()
    D = np.ones(L * L, bool) if denom == "all" else P.masks["valid"].ravel()

    hi = (Rf > theta) & D
    n_arcs = hi.sum(1)
    massD = (Rf * D).sum(1)
    rows = dict(layer=np.repeat(np.arange(nl), nh), head=np.tile(np.arange(nh), nl), n_arcs=n_arcs)
    rows["sink"] = (A[:, :, 1:-1, 0] + A[:, :, 1:-1, -1]).mean(-1).ravel()
    rows["local"] = (Rf[:, local].sum(1) / (Rf.sum(1) + 1e-12))
    colmass = R.sum(-2).reshape(nl * nh, L)
    rows["hub"] = colmass.max(1) / (colmass.sum(1) + 1e-12)
    rows["hub_res"] = colmass.argmax(1)
    nheads = nl * nh
    for f in FEATURES:
        F = P.masks[f].ravel() & D
        hits = (hi & F).sum(1)
        bg = F.sum() / max(D.sum(), 1)
        pct = np.where(n_arcs > 0, hits / np.maximum(n_arcs, 1), np.nan)
        rows[f"hits_{f}"] = hits
        rows[f"pct_{f}"] = pct
        rows[f"bg_{f}"] = np.full(nheads, bg)
        rows[f"enr_{f}"] = pct / bg if bg > 0 else np.full(nheads, np.nan)
        rows[f"cont_{f}"] = (Rf * F).sum(1) / (massD + 1e-12)
        p = binom.sf(hits - 1, n_arcs, bg) if bg > 0 else np.ones(nheads)
        rows[f"p_{f}"] = np.minimum(p * nheads, 1.0)
    df = pd.DataFrame(rows)
    ns = pd.Series("", index=df.index)
    ns[df.sink > sink_thresh] += "sink "
    ns[df.local > local_thresh] += "local "
    ns[df.hub > hub_thresh] += "hub "
    df["noise_struct"] = ns.str.strip()
    df["noise"] = (np.where(df.n_arcs < min_arcs, "few-arcs ", "") + ns).str.strip()
    # log2 ratio of fold-2-unique to fold-1-unique enrichment (continuous, so defined for every head)
    e1 = df.cont_f1u / max(df.bg_f1u.iloc[0], 1e-9)
    e2 = df.cont_f2u / max(df.bg_f2u.iloc[0], 1e-9)
    df["pref_log2"] = np.log2((e2 + 1e-3) / (e1 + 1e-3))
    df["both"] = np.minimum(e1, e2)   # continuous enrichment for BOTH unique sets
    df["sig_f1u"] = df.p_f1u < alpha
    df["sig_f2u"] = df.p_f2u < alpha
    df["sig_union"] = df.p_union < alpha
    df.index = [f"{l}-{h}" for l, h in zip(df["layer"], df["head"])]
    return df


def suggest(stats, n=8, min_hits=2):
    """Ranked short-lists of heads worth looking at (noise-flagged heads removed).
    Heads are named '<layer>-<head>' with 0-based indices."""
    ok = stats[stats.noise == ""]
    s = {}
    s["contact (paper metric)"] = ok.sort_values("pct_union", ascending=False).head(n)
    s["fold-1-unique"] = ok[ok.hits_f1u >= min_hits].sort_values("enr_f1u", ascending=False).head(n)
    s["fold-2-unique"] = ok[ok.hits_f2u >= min_hits].sort_values("enr_f2u", ascending=False).head(n)
    s["both unique sets"] = ok[(ok.hits_f1u >= 1) & (ok.hits_f2u >= 1)].sort_values(
        "both", ascending=False).head(n)
    # continuous metric needs no theta, so only the structural flags (sink/local/hub) apply
    ok2 = stats[stats.noise_struct == ""]
    s["continuous: fold-1-unique"] = ok2.sort_values("cont_f1u", ascending=False).head(n)
    s["continuous: fold-2-unique"] = ok2.sort_values("cont_f2u", ascending=False).head(n)
    s["continuous: both"] = ok2.sort_values("both", ascending=False).head(n)
    return s


def suggestion_table(stats, n=8):
    import pandas as pd
    cols = ["n_arcs", "pct_union", "pct_shared", "pct_f1u", "pct_f2u", "enr_f1u", "enr_f2u",
            "sig_f1u", "sig_f2u", "cont_f1u", "cont_f2u", "pref_log2", "noise"]
    parts = []
    for k, d in suggest(stats, n).items():
        t = d[cols].copy()
        t.insert(0, "list", k)
        parts.append(t)
    return pd.concat(parts)


# ----------------------------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------------------------
def _composite(P, which=("shared", "f1u", "f2u")):
    img = np.ones((P.L, P.L, 3))
    unobs = ~(P.obs1 & P.obs2)
    img[unobs, :] = 0.93
    img[:, unobs] = 0.93
    for k in which:
        img[P.masks[k]] = COLORS[k]
    return img


def _frag_box(ax, P, color="0.2"):
    if P.frag:
        a, b = P.frag[0] - 0.5, P.frag[1] - 0.5
        for v in (a, b):
            ax.axvline(v, color=color, lw=0.7, ls=":")
            ax.axhline(v, color=color, lw=0.7, ls=":")


def plot_contact_maps(P, figsize=(15, 5)):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    for ax, C, obs, lab in [(axes[0], P.masks["fold1"], P.obs1, P.labels[0]),
                            (axes[1], P.masks["fold2"], P.obs2, P.labels[1])]:
        img = np.ones((P.L, P.L, 3))
        img[~obs, :] = 0.93
        img[:, ~obs] = 0.93
        img[C] = 0.0
        ax.imshow(img, interpolation="nearest")
        ax.set_title(f"{lab}\nCA<{CONTACT_A:g} A, |i-j|>={MIN_SEP}  ({int(C.sum() // 2)} contacts)",
                     fontsize=10)
        _frag_box(ax, P)
    axes[2].imshow(_composite(P), interpolation="nearest")
    _frag_box(axes[2], P)
    axes[2].set_title("difference\ngrey=shared  blue=fold-1-unique  red=fold-2-unique", fontsize=10)
    for ax in axes:
        ax.set_xlabel("residue j")
        ax.set_ylabel("residue i")
    fig.suptitle(f"{P.name}   (shaded = unresolved in a structure; dotted = fold-switching fragment)",
                 fontsize=11)
    fig.tight_layout()
    return fig


def _head_image(A, layer, head, mode):
    return residue_attention(A[layer, head], mode)


def draw_head(ax, A, P, layer, head, mode="raw", theta=THETA, show=("f1u", "f2u", "shared"),
              split=True, arcs=True, vmax_pct=99.5, title=True, marker_size=None):
    """Attention of one head with the fold labels on top.
    split=True: upper triangle = attention, lower triangle = contact difference map
                (raw attention is shown as max(a_ij, a_ji) in the upper triangle).
    split=False: full directional attention (rows = from), contacts as hollow markers.
    arcs: circle the high-confidence arcs (a > theta, raw mode only)."""
    S = _head_image(A, layer, head, mode)
    L = S.shape[0]
    ms = marker_size or max(4, 900 / L)
    if split:
        U = np.maximum(S, S.T) if mode == "raw" else S
        vmax = np.percentile(U[np.triu_indices(L, 1)], vmax_pct) if L > 1 else 1
        img = np.ones((L, L, 3))
        x = np.clip(U / (vmax + 1e-12), 0, 1)
        shade = 1 - x
        up = np.triu(np.ones((L, L), bool), 1)
        for c in range(3):
            img[..., c][up] = shade[up]
        comp = _composite(P, which=show)
        lo = np.tril(np.ones((L, L), bool), -1)
        img[lo] = comp[lo]
        ax.imshow(img, interpolation="nearest")
        # mark, in the attention half, where the fold-unique contacts are
        for k in ("f1u", "f2u"):
            if k in show:
                ii, jj = np.where(np.triu(P.masks[k], 1))
                ax.scatter(jj, ii, s=ms, facecolors="none", edgecolors=[COLORS[k]], linewidths=0.6)
        if arcs and mode == "raw":
            R = S
            hi = np.triu((R > theta) | (R.T > theta), 1)
            ii, jj = np.where(hi)
            ax.scatter(jj, ii, s=ms * 0.35, c="gold", edgecolors="k", linewidths=0.3, zorder=3)
    else:
        vmax = np.percentile(S, vmax_pct)
        ax.imshow(S, cmap="Greys", vmin=min(0, S.min()) if mode == "sym_apc" else 0, vmax=vmax,
                  interpolation="nearest")
        for k in show:
            ii, jj = np.where(P.masks[k])
            ax.scatter(jj, ii, s=ms, facecolors="none", edgecolors=[COLORS[k]], linewidths=0.6)
        if arcs and mode == "raw":
            ii, jj = np.where(S > theta)
            ax.scatter(jj, ii, s=ms * 0.35, c="gold", edgecolors="k", linewidths=0.3, zorder=3)
    _frag_box(ax, P)
    ax.set_xlim(-0.5, L - 0.5)
    ax.set_ylim(L - 0.5, -0.5)
    if title:
        ax.set_title(f"head {layer}-{head} ({mode})", fontsize=9)


def plot_head(A, P, layer, head, stats=None, mode="raw", theta=THETA, show=("f1u", "f2u", "shared"),
              split=True, arcs=True, grid_metric="enr_f2u", figsize=(17, 6)):
    """Main inspection figure: [head attention vs contacts] [head's metrics vs background]
    [layer x head grid of `grid_metric` with the current head marked]."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 0.8, 1.0])
    ax0 = fig.add_subplot(gs[0])
    draw_head(ax0, A, P, layer, head, mode, theta, show, split, arcs, title=False)
    half = "upper: attention / lower: contacts" if split else "attention (rows=from) + contacts"
    ax0.set_title(f"{P.name} — head {layer}-{head} [{mode}]\n{half}", fontsize=10)
    handles = [Line2D([], [], marker="o", ls="", mfc="none", mec=COLORS["f1u"], label="fold-1-unique"),
               Line2D([], [], marker="o", ls="", mfc="none", mec=COLORS["f2u"], label="fold-2-unique")]
    if arcs and mode == "raw":
        handles.append(Line2D([], [], marker="o", ls="", mfc="gold", mec="k", label=f"a > {theta:g}"))
    ax0.legend(handles=handles, loc="lower left", fontsize=7, framealpha=0.85)

    if stats is not None:
        r = stats.loc[f"{layer}-{head}"]
        ax1 = fig.add_subplot(gs[1])
        feats = ["union", "shared", "f1u", "f2u"]
        names = ["any contact", "shared", "fold-1-uniq", "fold-2-uniq"]
        x = np.arange(len(feats))
        cols = [(0.2, 0.2, 0.2), COLORS["shared"], COLORS["f1u"], COLORS["f2u"]]
        ax1.bar(x - 0.27, [r[f"pct_{f}"] * 100 for f in feats], 0.27, color=cols, label="a>θ (Eq.1)")
        ax1.bar(x, [r[f"cont_{f}"] * 100 for f in feats], 0.27, color=cols, alpha=0.45,
                hatch="//", label="continuous")
        ax1.bar(x + 0.27, [r[f"bg_{f}"] * 100 for f in feats], 0.27, color="white", edgecolor="k",
                label="background")
        for xi, f in zip(x, feats):
            star = "*" if r[f"p_{f}"] < 0.05 else ""
            ax1.text(xi - 0.27, r[f"pct_{f}"] * 100 if np.isfinite(r[f"pct_{f}"]) else 0,
                     f"{int(r[f'hits_{f}'])}{star}", ha="center", va="bottom", fontsize=8)
        ax1.set_xticks(x)
        ax1.set_xticklabels(names, fontsize=8)
        ax1.set_ylabel("% of attention")
        flag = f"   NOISE: {r.noise}" if r.noise else ""
        ax1.set_title(f"n_arcs={int(r.n_arcs)}  sink={r.sink:.2f}  local={r.local:.2f}  "
                      f"hub={r.hub:.2f} (res {int(r.hub_res)}){flag}\n"
                      f"labels: #arcs (* = Bonferroni p<0.05)", fontsize=9)
        ax1.legend(fontsize=7)

        ax2 = fig.add_subplot(gs[2])
        grid = stats.pivot(index="layer", columns="head", values=grid_metric).values.astype(float)
        noise = _noise_grid(stats, grid_metric)
        g = np.ma.masked_array(grid, mask=noise | ~np.isfinite(grid))
        cmap = plt.get_cmap("RdBu_r" if grid_metric == "pref_log2" else "viridis").copy()
        cmap.set_bad("0.85")
        if grid_metric == "pref_log2":
            lim = np.nanmax(np.abs(g.compressed())) if g.count() else 1
            im = ax2.imshow(g, aspect="auto", cmap=cmap, vmin=-lim, vmax=lim)
        else:
            im = ax2.imshow(g, aspect="auto", cmap=cmap)
        ax2.scatter([head], [layer], s=120, facecolors="none", edgecolors="red", linewidths=2)
        ax2.set_xlabel("head")
        ax2.set_ylabel("layer")
        ax2.set_title(f"{grid_metric} per head (grey = noise-flagged)", fontsize=9)
        fig.colorbar(im, ax=ax2, fraction=0.046)
    fig.tight_layout()
    return fig


def _noise_grid(stats, metric):
    """Mask for a layer x head grid: theta-based metrics hide every noise head, theta-free ones
    (continuous, pref_log2, both, sink, local, hub) hide only sink/local/hub heads."""
    col = "noise" if metric.startswith(("pct_", "enr_", "hits_", "p_")) else "noise_struct"
    if metric in ("sink", "local", "hub", "n_arcs"):
        return np.zeros((stats.layer.max() + 1, stats["head"].max() + 1), bool)
    return stats.pivot(index="layer", columns="head", values=col).values != ""


def plot_grids(stats, metrics=("pct_union", "enr_f1u", "enr_f2u", "pref_log2"), figsize=(18, 6)):
    """Paper Fig. 2-style layer x head heatmaps, one per metric (noise-flagged heads greyed)."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(metrics), figsize=figsize, sharey=True)
    for ax, m in zip(np.atleast_1d(axes), metrics):
        noise = _noise_grid(stats, m)
        grid = stats.pivot(index="layer", columns="head", values=m).values.astype(float)
        g = np.ma.masked_array(grid, mask=noise | ~np.isfinite(grid))
        cmap = plt.get_cmap("RdBu_r" if m == "pref_log2" else "viridis").copy()
        cmap.set_bad("0.85")
        if m == "pref_log2":
            lim = np.nanmax(np.abs(g.compressed())) if g.count() else 1
            im = ax.imshow(g, aspect="auto", cmap=cmap, vmin=-lim, vmax=lim)
        else:
            im = ax.imshow(g, aspect="auto", cmap=cmap)
        if m.startswith(("pct_", "enr_")):
            sig = stats.pivot(index="layer", columns="head", values="p_" + m[4:]).values < 0.05
            yy, xx = np.where(sig & ~noise)
            ax.scatter(xx, yy, marker="*", s=18, c="white", edgecolors="k", linewidths=0.3)
        ax.set_title(m, fontsize=10)
        ax.set_xlabel("head")
        fig.colorbar(im, ax=ax, fraction=0.046)
    np.atleast_1d(axes)[0].set_ylabel("layer")
    fig.suptitle("grey = noise-flagged (θ metrics: few-arcs/sink/local/hub; continuous: sink/local/hub);"
                 "  * = Bonferroni p < 0.05", fontsize=10)
    fig.tight_layout()
    return fig


def gallery(A, P, heads, mode="raw", theta=THETA, ncols=4, size=3.6, stats=None, split=True):
    """Small multiples for quick triage. heads: list of (layer, head) or '<l>-<h>' strings."""
    import matplotlib.pyplot as plt
    heads = [tuple(int(v) for v in h.split("-")) if isinstance(h, str) else h for h in heads]
    nrows = int(np.ceil(len(heads) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(size * ncols, size * nrows), squeeze=False)
    for ax, (l, h) in zip(axes.flat, heads):
        draw_head(ax, A, P, l, h, mode, theta, split=split, arcs=(mode == "raw"), title=False,
                  marker_size=max(2, 400 / P.L))
        t = f"{l}-{h}"
        if stats is not None:
            r = stats.loc[t]
            t += f"  c={r.pct_union:.0%} f1u×{r.enr_f1u:.1f} f2u×{r.enr_f2u:.1f}"
        ax.set_title(t, fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in list(axes.flat)[len(heads):]:
        ax.axis("off")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------------------
# Interactive viewer
# ----------------------------------------------------------------------------------------
def viewer(A, P, stats):
    """ipywidgets explorer. Pick a head by slider or from the suggestion lists."""
    import ipywidgets as W
    import matplotlib.pyplot as plt
    from IPython.display import display

    nl, nh = A.shape[:2]
    sugg = suggest(stats)
    options = [("— browse with sliders —", None)]
    for k, d in sugg.items():
        for name, r in d.iterrows():
            options.append((f"[{k}] {name}  c={r.pct_union:.0%}  f1u×{r.enr_f1u:.1f}  "
                            f"f2u×{r.enr_f2u:.1f}", name))

    layer = W.IntSlider(value=nl - 1, min=0, max=nl - 1, description="layer", continuous_update=False)
    head = W.IntSlider(value=0, min=0, max=nh - 1, description="head", continuous_update=False)
    pick = W.Dropdown(options=options, description="suggested", layout=W.Layout(width="620px"))
    mode = W.ToggleButtons(options=[("raw (paper)", "raw"), ("a+aᵀ", "sym"), ("a+aᵀ, APC", "sym_apc")],
                           description="attention")
    theta = W.FloatSlider(value=THETA, min=0.05, max=0.9, step=0.05, description="θ",
                          continuous_update=False)
    split = W.Checkbox(value=True, description="split (upper attn / lower contacts)")
    arcs = W.Checkbox(value=True, description="mark a>θ arcs")
    show = W.SelectMultiple(options=[("shared", "shared"), ("fold-1-unique", "f1u"),
                                     ("fold-2-unique", "f2u")], value=("shared", "f1u", "f2u"),
                            description="contacts", rows=3)
    grid_metric = W.Dropdown(options=["pct_union", "enr_f1u", "enr_f2u", "both", "pref_log2",
                                      "cont_f1u", "cont_f2u", "sink", "local", "hub"],
                             value="enr_f2u", description="grid")
    skip_noise = W.Checkbox(value=True, description="◀ ▶ skip noise heads")
    prev_b, next_b = W.Button(description="◀ prev"), W.Button(description="next ▶")
    out = W.Output()

    order = [(l, h) for l in range(nl) for h in range(nh)]
    busy = [False]   # suppress the redraws triggered while several widgets are set at once

    def goto(l, h):
        busy[0] = True
        head.value, layer.value = h, l
        busy[0] = False
        render()

    def step(d):
        k = order.index((layer.value, head.value))
        for _ in range(len(order)):
            k = (k + d) % len(order)
            l, h = order[k]
            if not skip_noise.value or stats.loc[f"{l}-{h}"].noise == "":
                break
        goto(l, h)

    def on_pick(change):
        if change["new"]:
            l, h = (int(v) for v in change["new"].split("-"))
            goto(l, h)

    def render(*_):
        if busy[0]:
            return
        with out:
            out.clear_output(wait=True)
            fig = plot_head(A, P, layer.value, head.value, stats=None if theta.value != THETA else stats,
                            mode=mode.value, theta=theta.value, show=show.value, split=split.value,
                            arcs=arcs.value, grid_metric=grid_metric.value)
            if theta.value != THETA:
                print(f"θ changed from {THETA}: metrics panel hidden (stats were computed at θ={THETA}; "
                      f"recompute with head_stats(A, P, theta=...)).")
            plt.show()
            r = stats.loc[f"{layer.value}-{head.value}"]
            print(f"head {layer.value}-{head.value}: pct_union={r.pct_union:.1%}  "
                  f"f1u {int(r.hits_f1u)} arcs (×{r.enr_f1u:.2f}, p={r.p_f1u:.2g})  "
                  f"f2u {int(r.hits_f2u)} arcs (×{r.enr_f2u:.2f}, p={r.p_f2u:.2g})  "
                  f"pref_log2={r.pref_log2:+.2f}  noise='{r.noise}'")

    pick.observe(on_pick, names="value")
    for w in (layer, head, mode, theta, split, arcs, show, grid_metric):
        w.observe(render, names="value")
    prev_b.on_click(lambda _: step(-1))
    next_b.on_click(lambda _: step(+1))

    ui = W.VBox([pick,
                 W.HBox([layer, head, prev_b, next_b, skip_noise]),
                 W.HBox([mode, theta]),
                 W.HBox([show, W.VBox([split, arcs]), grid_metric]),
                 out])
    display(ui)
    render()
    return ui
