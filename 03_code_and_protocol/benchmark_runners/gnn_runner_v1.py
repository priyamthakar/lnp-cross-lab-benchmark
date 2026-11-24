"""Clean v1.1 GNN & MLP runner for the LNP cross-study benchmark.

Changes from legacy gnn_runner.py:
  1. Reads ONLY manifest_v1.1/rows.csv & partitions.csv (curated directly from official Zenodo LNP Atlas v1).
     Zero dependency on undocumented LNP_Atlas_Bioactivity_Reextracted.csv.
  2. Uses clean desalted SMILES (clean_*_smiles) and 12 clean tabular inputs:
       [can_ion, can_help, can_ster, can_peg,
        Process_FlowRate_clean, Process_Ratio_AqOrg_clean, Process_Is_Microfluidic_clean, Process_pH_clean,
        ratio_missing, Process_FlowRate_missing, Process_Ratio_AqOrg_missing, Process_pH_missing]
     with strictly fold-wise training-only median imputation and StandardScaler (+ clip at +/-5).
  3. Pre-specified 5 seeds by default: [42, 1337, 2026, 7, 13].
  4. Adds 4 pre-specified data-curation sensitivity arms (P3):
       S_STRICT   -- strict Atlas Table 1 positional molar ratios (strict_*)
       S_NORATIO  -- omits all molar-ratio columns (structures + process settings only)
       S_FIRSTNUM -- legacy first-number particle-size target (size_nm_firstnum)
       S_NORANGE  -- excludes the 16 range-midpoint particle-size rows (size_is_range == 0)
  5. Fixes cmd_launch exit-code bug: fails non-zero if ANY worker fails OR if expected JSONs are missing.

Usage:
  python gnn_runner_v1.py run       --root <pkg> --out <dir> --arm G0c [--protocol P1|P2a|P2b] --deterministic
  python gnn_runner_v1.py launch    --root <pkg> --out <dir> --arm G0c --workers 4 --deterministic
  python gnn_runner_v1.py summarize --out <dir>
  python gnn_runner_v1.py hash      --out <dir>
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import hashlib
import json
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

LIPID_NAMES = ["ionizable", "helper", "sterol", "peg"]
SMILES_COLS = [f"clean_{n}_smiles" for n in LIPID_NAMES]

TABULAR_COLS = [
    "can_ion",
    "can_help",
    "can_ster",
    "can_peg",
    "Process_FlowRate_clean",
    "Process_Ratio_AqOrg_clean",
    "Process_Is_Microfluidic_clean",
    "Process_pH_clean",
    "ratio_missing",
    "Process_FlowRate_missing",
    "Process_Ratio_AqOrg_missing",
    "Process_pH_missing",
]
TABULAR_COLS_STRICT = [
    "strict_ion",
    "strict_help",
    "strict_ster",
    "strict_peg",
    "Process_FlowRate_clean",
    "Process_Ratio_AqOrg_clean",
    "Process_Is_Microfluidic_clean",
    "Process_pH_clean",
    "ratio_missing",
    "Process_FlowRate_missing",
    "Process_Ratio_AqOrg_missing",
    "Process_pH_missing",
]
TABULAR_COLS_NORATIO = [
    "Process_FlowRate_clean",
    "Process_Ratio_AqOrg_clean",
    "Process_Is_Microfluidic_clean",
    "Process_pH_clean",
    "Process_FlowRate_missing",
    "Process_Ratio_AqOrg_missing",
    "Process_pH_missing",
]

ATOM_FEATURES_DIM = 33
BOND_FEATURES_DIM = 6
DIVERGENCE_Z = 10.0
ECFP_RADIUS, ECFP_BITS = 2, 1024
MIXER_HIDDEN = 64
SYN_SNR = 1.0
DEFAULT_SEEDS = "42,1337,2026,7,13"

HYPER = dict(
    hidden_dim=128, n_gin_layers=3, n_heads=4, dropout=0.2,
    study_emb_dim=16, lr=5e-4, weight_decay=1e-4,
    batch_size=32, epochs=150, patience=30, grad_clip=1.0,
)

MODEL_DEFAULTS = dict(attention="mha", encoders="separate", study_emb=True, flat=None, backbone="gin")

BASE_CLEAN = dict(
    protocol="P3", target="z_clean", tab_mode="canonical",
    log_flow=True, clip=5.0, val_uses_unknown=True, drop_range_rows=False,
)

ARMS = {
    # Primary reference model
    "G0c": dict(BASE_CLEAN),
    # Primary Holm architecture family (4 contrasts)
    "A1": dict(BASE_CLEAN, model=dict(attention="identity")),
    "A2": dict(BASE_CLEAN, model=dict(encoders="shared")),
    "A3": dict(BASE_CLEAN, model=dict(encoders="ecfp")),
    "C1": dict(BASE_CLEAN, model=dict(flat="ident")),
    # Exploratory & Tier-2 controls
    "NSE": dict(BASE_CLEAN, model=dict(study_emb=False)),
    "A4": dict(BASE_CLEAN, model=dict(flat="ecfp")),
    "C2": dict(BASE_CLEAN, model=dict(flat="tab")),
    "B1": dict(BASE_CLEAN, model=dict(backbone="gcn")),
    "B2": dict(BASE_CLEAN, model=dict(backbone="sage")),
    "B5": dict(BASE_CLEAN, model=dict(attention="mixer")),
    "E1": dict(BASE_CLEAN, model=dict(backbone="gine")),
    # Raw-size absolute prediction
    "GR": dict(BASE_CLEAN, target="log_raw"),
    # Shuffled-label control (D7)
    "AN": dict(BASE_CLEAN, shuffle="within_study"),
    # Gate G2 synthetic positive control
    "SYN_G0c": dict(BASE_CLEAN, target="synthetic"),
    "SYN_C1": dict(BASE_CLEAN, target="synthetic", model=dict(flat="ident")),
    "SYN_A4": dict(BASE_CLEAN, target="synthetic", model=dict(flat="ecfp")),
    # Pre-specified data-curation sensitivity controls (P3)
    "S_STRICT": dict(BASE_CLEAN, tab_mode="strict"),
    "S_NORATIO": dict(BASE_CLEAN, tab_mode="noratio"),
    "S_FIRSTNUM": dict(BASE_CLEAN, target="z_firstnum"),
    "S_NORANGE": dict(BASE_CLEAN, drop_range_rows=True),
}

KNOWN_LAB = ("P1", "P2a", "P2b")


def tabular_cols_for(tab_mode):
    if tab_mode == "canonical":
        return TABULAR_COLS
    if tab_mode == "strict":
        return TABULAR_COLS_STRICT
    if tab_mode == "noratio":
        return TABULAR_COLS_NORATIO
    raise ValueError(f"Unknown tab_mode: {tab_mode}")


def arm_cfg(arm, protocol=None):
    cfg = ARMS[arm]
    if protocol is None or protocol == cfg["protocol"]:
        return cfg
    assert cfg["protocol"] == "P3" and protocol in KNOWN_LAB, f"arm {arm} cannot run on {protocol}"
    target = cfg["target"] if cfg["target"] == "log_raw" else "z_train"
    return dict(cfg, protocol=protocol, target=target, val_uses_unknown=False)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_int(text):
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:8], 16)


def cgroup_cpus():
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()
        if quota != "max":
            return max(1, int(float(quota) / float(period)))
    except Exception:
        pass
    try:
        return len(os.sched_getaffinity(0))
    except Exception:
        return os.cpu_count() or 1


def write_atomic(path, writer):
    tmp = f"{path}.{os.getpid()}.tmp"
    writer(tmp)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- featurisation
def _atom_tables():
    from rdkit import Chem
    hyb = [
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3,
        Chem.rdchem.HybridizationType.SP3D,
        Chem.rdchem.HybridizationType.SP3D2,
    ]
    return [6, 7, 8, 9, 15, 16, 17, 35, 53, 0], hyb


def one_hot(val, allowed):
    enc = [0] * (len(allowed) + 1)
    if val in allowed:
        enc[allowed.index(val)] = 1
    else:
        enc[-1] = 1
    return enc


def smiles_to_graph(smiles):
    from rdkit import Chem
    if pd.isna(smiles) or not isinstance(smiles, str) or len(smiles) < 3:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    atom_list, hyb = _atom_tables()
    x = []
    for a in mol.GetAtoms():
        f = (
            one_hot(a.GetAtomicNum(), atom_list)
            + one_hot(a.GetDegree(), [0, 1, 2, 3, 4, 5])
            + one_hot(a.GetFormalCharge(), [-1, 0, 1, 2])
            + one_hot(a.GetNumRadicalElectrons(), [0, 1])
            + one_hot(a.GetHybridization(), hyb)
            + [a.GetIsAromatic()]
        )
        x.append(f)
    x = torch.FloatTensor(x)
    edges, feats = [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bt = b.GetBondType()
        bf = [float(v) for v in (
            bt == Chem.rdchem.BondType.SINGLE,
            bt == Chem.rdchem.BondType.DOUBLE,
            bt == Chem.rdchem.BondType.TRIPLE,
            bt == Chem.rdchem.BondType.AROMATIC,
            b.GetIsConjugated(),
            b.IsInRing(),
        )]
        edges.extend([[i, j], [j, i]])
        feats.extend([bf, bf])
    if not edges:
        edge_index, edge_attr = torch.LongTensor([[0], [0]]), torch.zeros(1, BOND_FEATURES_DIM)
    else:
        edge_index, edge_attr = torch.LongTensor(edges).t().contiguous(), torch.FloatTensor(feats)
    assert x.shape[1] == ATOM_FEATURES_DIM
    return {"x": x, "edge_index": edge_index, "edge_attr": edge_attr, "num_atoms": x.shape[0]}


class GraphStore:
    def __init__(self, graphs, device):
        self.device = device
        n_atoms = torch.tensor([g["num_atoms"] for g in graphs], dtype=torch.long)
        n_edges = torch.tensor([g["edge_index"].shape[1] for g in graphs], dtype=torch.long)
        self.x = torch.cat([g["x"] for g in graphs], 0).to(device)
        self.ei = torch.cat([g["edge_index"] for g in graphs], 1).to(device)
        self.ea = torch.cat([g["edge_attr"] for g in graphs], 0).to(device)
        self.n_atoms, self.n_edges = n_atoms.to(device), n_edges.to(device)
        self.atom_off = (torch.cumsum(n_atoms, 0) - n_atoms).to(device)
        self.edge_off = (torch.cumsum(n_edges, 0) - n_edges).to(device)

    def batch(self, mol_ids, edges=False):
        na, ne = self.n_atoms[mol_ids], self.n_edges[mol_ids]
        start = torch.cumsum(na, 0) - na
        graph_of_atom = torch.repeat_interleave(torch.arange(len(mol_ids), device=self.device), na)
        atom_src = torch.arange(int(na.sum()), device=self.device) - start[graph_of_atom] + self.atom_off[mol_ids][graph_of_atom]
        estart = torch.cumsum(ne, 0) - ne
        graph_of_edge = torch.repeat_interleave(torch.arange(len(mol_ids), device=self.device), ne)
        edge_src = torch.arange(int(ne.sum()), device=self.device) - estart[graph_of_edge] + self.edge_off[mol_ids][graph_of_edge]
        ei = self.ei[:, edge_src] + start[graph_of_edge]
        if edges:
            return self.x[atom_src], ei, graph_of_atom, na, self.ea[edge_src]
        return self.x[atom_src], ei, graph_of_atom, na


class Data:
    """Clean v1.1 cohort loaded directly from manifest_v1.1/rows.csv & partitions.csv."""

    def __init__(self, root, device="cpu"):
        self.root = root
        man = os.path.join(root, "manifest_v1.1")
        p_rows = os.path.join(man, "rows.csv")
        p_parts = os.path.join(man, "partitions.csv")
        p_clean = os.path.join(root, "data", "LNP_Atlas_Clean_Cohort_712.csv")
        self.hashes = {
            "clean_csv": sha256_file(p_clean),
            "rows": sha256_file(p_rows),
            "partitions": sha256_file(p_parts),
        }
        manifest = json.load(open(os.path.join(man, "MANIFEST.json"), encoding="utf-8"))
        for key, value in self.hashes.items():
            manifest_key = "source_clean_sha256" if key == "clean_csv" else key + "_sha256"
            if value != manifest[manifest_key]:
                raise ValueError(f"Manifest hash mismatch: {key}")
        rows = pd.read_csv(p_rows)
        assert len(rows) == 712, f"Expected 712 rows, got {len(rows)}"
        assert list(rows["row_id"]) == list(range(712))
        self.rows = rows
        self.n = len(rows)
        self.study = rows["study"].values.astype(str)
        self.size = rows["size_nm_clean"].values.astype(np.float64)
        self.size_firstnum = rows["size_nm_firstnum"].values.astype(np.float64)
        self.is_range = rows["size_is_range"].values.astype(bool)

        # Build molecular graphs from clean desalted SMILES
        cache, mol_index, graphs = {}, {}, []
        mol_ids = np.full((self.n, 4), -1, dtype=np.int64)
        for k, col in enumerate(SMILES_COLS):
            for i, s in enumerate(rows[col].values):
                assert isinstance(s, str) and "." not in s, f"Invalid or salted SMILES in {col}: {s!r}"
                if s not in cache:
                    cache[s] = smiles_to_graph(s)
                    assert cache[s] is not None, f"Unparseable SMILES: {s!r}"
                    mol_index[s] = len(graphs)
                    graphs.append(cache[s])
                mol_ids[i, k] = mol_index[s]
        self.mol_ids = mol_ids
        self.n_molecules = len(graphs)
        self.graphs = graphs
        self.store = GraphStore(graphs, device)
        self.mol_ids_t = torch.from_numpy(self.mol_ids).to(device)

        # Fixed-length hashed ECFP4 per molecule
        from rdkit import Chem
        from rdkit.Chem import rdFingerprintGenerator, Descriptors
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=ECFP_RADIUS, fpSize=ECFP_BITS)
        mol_smiles = sorted(mol_index, key=mol_index.get)
        self.fp = np.stack([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in mol_smiles]).astype(np.float32)
        self.fp_t = torch.from_numpy(self.fp).to(device)
        self.can_ids = np.stack([pd.factorize(rows[c])[0] for c in SMILES_COLS], 1).astype(np.int64)

        # Tabular arrays by mode (NaN preserved for fold-wise training-only imputation!)
        self.tab_by_mode = {
            "canonical": rows[TABULAR_COLS].values.astype(np.float64),
            "strict": rows[TABULAR_COLS_STRICT].values.astype(np.float64),
            "noratio": rows[TABULAR_COLS_NORATIO].values.astype(np.float64),
        }

        # Within-study z-targets (sample SD, ddof=1; 0.0 when study has 1 row or SD == 0)

        # Gate G2 synthetic transferable target (clean ratios + Crippen logP + MolWt of ionizable lipid)
        mdesc = np.array([
            [Descriptors.MolLogP(Chem.MolFromSmiles(s)), Descriptors.MolWt(Chem.MolFromSmiles(s))]
            for s in mol_smiles
        ])
        t_can = self.tab_by_mode["canonical"]
        feats = np.column_stack([t_can[:, 0], t_can[:, 3], mdesc[self.mol_ids[:, 0], 0], mdesc[self.mol_ids[:, 0], 1]])
        feats = np.where(np.isnan(feats), np.nanmedian(feats, axis=0), feats)
        fz = (feats - feats.mean(0)) / feats.std(0)
        sig = fz @ np.array([0.5, 0.5, 1.0, 0.5])
        within = np.concatenate([sig[self.study == s] - sig[self.study == s].mean() for s in np.unique(self.study)])
        noise_sd = within.std() / SYN_SNR
        noise = np.random.default_rng(2026).normal(0, noise_sd, self.n)
        self.z_syn = self._within_study_z(sig + noise)
        self.syn_signal = sig

        parts = pd.read_csv(p_parts, dtype={"partition": str, "role": str})
        self.parts = {p: g for p, g in parts.groupby("protocol")}

    def _within_study_z(self, vals, used=None):
        z = np.full(self.n, np.nan)
        if used is None:
            used = np.arange(self.n)
        for s in np.unique(self.study[used]):
            idx = used[self.study[used] == s]
            sd = np.std(vals[idx], ddof=1) if len(idx) > 1 else np.nan
            if not np.isfinite(sd) or sd == 0:
                z[idx] = 0.0
            else:
                z[idx] = (vals[idx] - vals[idx].mean()) / sd
        return z

    def partitions(self, protocol):
        return sorted(self.parts[protocol]["partition"].unique())

    def roles(self, protocol, partition):
        g = self.parts[protocol]
        g = g[g["partition"] == partition]
        role = np.array(["absent"] * self.n, dtype=object)
        role[g["row_id"].values] = g["role"].values
        return role


def prepare_fold(data, arm, partition, protocol=None, seed=42):
    cfg = arm_cfg(arm, protocol)
    role = data.roles(cfg["protocol"], partition)
    tr, va, te = (np.where(role == r)[0] for r in ("train", "val", "test"))

    if cfg.get("drop_range_rows"):
        tr = tr[~data.is_range[tr]]
        va = va[~data.is_range[va]]
        te = te[~data.is_range[te]]

    assert len(tr) and len(va) and len(te), f"Empty split for {arm} {partition}"
    assert len(set(tr) | set(va) | set(te)) == len(tr) + len(va) + len(te), "roles overlap"
    if cfg["protocol"] == "P3":
        assert set(data.study[te]) == {partition}
        assert not (data.study[np.concatenate([tr, va])] == partition).any()
        assert not (set(data.study[va]) & set(data.study[tr])), "validation study also in training"

    study_train_n = pd.Series(np.isin(np.arange(data.n), tr).astype(int)).groupby(data.study).transform("sum").values
    if cfg["protocol"] in ("P2a", "P2b"):
        key = data.rows["set_id" if cfg["protocol"] == "P2a" else "ion_id"].values
        used = np.concatenate([tr, va, te])
        assert (pd.Series(role[used]).groupby(key[used]).nunique() == 1).all(), "group split across roles"
        assert (study_train_n[np.concatenate([va, te])] >= 3).all(), "held-out row with < 3 training rows in its study"

    # Tabular inputs: strictly training-fold-only median imputation and StandardScaler
    tcols = tabular_cols_for(cfg["tab_mode"])
    flow_col = tcols.index("Process_FlowRate_clean")
    tab = data.tab_by_mode[cfg["tab_mode"]].copy()
    if cfg["log_flow"]:
        assert np.nanmin(tab[:, flow_col]) > 0
        tab[:, flow_col] = np.log10(tab[:, flow_col])
    fill = np.nan_to_num(np.nanmedian(tab[tr], axis=0), nan=0.0)
    tab = np.where(np.isnan(tab), fill, tab)
    mean, std = tab[tr].mean(0), tab[tr].std(0)
    std = np.where(std == 0, 1.0, std)
    tab = (tab - mean) / std
    if cfg["clip"] is not None:
        tab = np.clip(tab, -cfg["clip"], cfg["clip"])

    # Targets
    y_scale = None
    n_fallback = 0
    if cfg["target"] == "log_raw":
        lg = np.log10(data.size)
        y_scale = (float(lg[tr].mean()), float(lg[tr].std(ddof=1)))
        y = np.full(data.n, np.nan)
        used = np.concatenate([tr, va, te])
        y[used] = (lg[used] - y_scale[0]) / y_scale[1]
    elif cfg["target"] == "z_train":
        y = np.full(data.n, np.nan)
        s_tr, st_tr = data.size[tr], data.study[tr]
        g_mean, g_sd = s_tr.mean(), s_tr.std(ddof=1)
        stats = {}
        for s in np.unique(st_tr):
            v = s_tr[st_tr == s]
            if len(v) >= 2 and v.std(ddof=1) > 0:
                stats[s] = (v.mean(), v.std(ddof=1))
        used = np.concatenate([tr, va, te])
        ms = np.array([stats.get(s, (g_mean, g_sd)) for s in data.study[used]])
        y[used] = (data.size[used] - ms[:, 0]) / ms[:, 1]
        n_fallback = int(sum(data.study[i] not in stats for i in te))
    elif cfg["target"] in ("z_clean", "z_firstnum"):
        used = np.concatenate([tr, va, te])
        vals = data.size if cfg["target"] == "z_clean" else data.size_firstnum
        y = data._within_study_z(vals, used)
    elif cfg["target"] == "synthetic":
        y = data.z_syn
    else:
        raise ValueError(f"Unknown target: {cfg['target']}")

    assert np.isfinite(y[np.concatenate([tr, va, te])]).all()

    if cfg.get("shuffle") == "within_study":
        y = y.copy()
        rng = np.random.default_rng(stable_int(f"AN|{partition}|{seed}"))
        fit = np.concatenate([tr, va])
        for s in np.unique(data.study[fit]):
            idx = fit[data.study[fit] == s]
            y[idx] = y[idx][rng.permutation(len(idx))]

    # Study slots (training studies only + 1 unknown slot)
    sid = np.full(data.n, -1, dtype=np.int64)
    train_studies = sorted(set(data.study[tr]))
    unknown = len(train_studies)
    lut = {s: i for i, s in enumerate(train_studies)}
    sid[tr] = [lut[s] for s in data.study[tr]]
    train_slots = np.arange(unknown)
    if cfg["protocol"] in KNOWN_LAB:
        held = np.concatenate([va, te])
        sid[held] = [lut.get(s, unknown) for s in data.study[held]]
    else:
        sid[te] = unknown
        if cfg["val_uses_unknown"]:
            sid[va] = unknown
    assert (sid[np.concatenate([tr, va, te])] >= 0).all()

    # Lipid-identity one-hot vocabulary from training rows only
    ident, off = np.full((data.n, 4), -1, dtype=np.int64), 0
    for k in range(4):
        vocab = np.unique(data.can_ids[tr, k])
        pos = np.searchsorted(vocab, data.can_ids[:, k])
        hit = (pos < len(vocab)) & (vocab[np.minimum(pos, len(vocab) - 1)] == data.can_ids[:, k])
        ident[hit, k] = pos[hit] + off
        off += len(vocab)

    return dict(
        tr=tr, va=va, te=te, tab=tab.astype(np.float32), tabular_dim=tab.shape[1],
        y=y.astype(np.float32), sid=sid, unknown=unknown, n_slots=unknown + 1,
        train_slots=train_slots, ident=ident, ident_dim=off,
        study_train_n=study_train_n, n_test_target_fallback=n_fallback, y_scale=y_scale,
        scaler=dict(mean=mean.tolist(), std=std.tolist(), fill=fill.tolist()),
    )


# ----------------------------------------------------------------------------- models
class GINLayer(nn.Module):
    def __init__(self, in_dim, out_dim, eps=0.0):
        super().__init__()
        self.eps = nn.Parameter(torch.tensor(eps))
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, out_dim), nn.BatchNorm1d(out_dim), nn.ReLU(),
            nn.Linear(out_dim, out_dim), nn.ReLU(),
        )

    def forward(self, x, edge_index):
        row, col = edge_index
        agg = torch.zeros_like(x)
        agg.index_add_(0, col, x[row])
        return self.mlp((1 + self.eps) * x + agg)


class GINELayer(GINLayer):
    def __init__(self, in_dim, out_dim, eps=0.0):
        super().__init__(in_dim, out_dim, eps)
        self.edge_lin = nn.Linear(BOND_FEATURES_DIM, in_dim)

    def forward(self, x, edge_index, edge_attr):
        row, col = edge_index
        agg = torch.zeros_like(x)
        agg.index_add_(0, col, torch.relu(x[row] + self.edge_lin(edge_attr)))
        return self.mlp((1 + self.eps) * x + agg)


class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)

    def forward(self, x, edge_index):
        row, col = edge_index
        deg = torch.ones(x.shape[0], device=x.device, dtype=x.dtype)
        deg.index_add_(0, col, torch.ones(len(col), device=x.device, dtype=x.dtype))
        norm = (deg[row] * deg[col]).rsqrt()
        h = self.lin(x)
        agg = h / deg.unsqueeze(1)
        agg = agg.index_add(0, col, h[row] * norm.unsqueeze(1))
        return torch.relu(self.bn(agg))


class SAGELayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.lin_self = nn.Linear(in_dim, out_dim)
        self.lin_neigh = nn.Linear(in_dim, out_dim, bias=False)
        self.bn = nn.BatchNorm1d(out_dim)

    def forward(self, x, edge_index):
        row, col = edge_index
        cnt = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
        cnt.index_add_(0, col, torch.ones(len(col), device=x.device, dtype=x.dtype))
        mean = torch.zeros_like(x).index_add(0, col, x[row]) / cnt.clamp(min=1).unsqueeze(1)
        return torch.relu(self.bn(self.lin_self(x) + self.lin_neigh(mean)))


class GINEncoder(nn.Module):
    def __init__(self, atom_dim, hidden_dim, out_dim, n_layers, dropout, backbone="gin"):
        super().__init__()
        self.atom_embed = nn.Linear(atom_dim, hidden_dim)
        layer = {"gin": GINLayer, "gine": GINELayer, "gcn": GCNLayer, "sage": SAGELayer}[backbone]
        self.layers = nn.ModuleList([layer(hidden_dim, hidden_dim) for _ in range(n_layers)])
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(hidden_dim, out_dim)
        self.uses_edges = backbone == "gine"

    def forward(self, x, edge_index, graph_of_atom, atoms_per_graph, edge_attr=None):
        h = self.atom_embed(x)
        for layer in self.layers:
            h = self.dropout(layer(h, edge_index, edge_attr) if self.uses_edges else layer(h, edge_index))
        pooled = torch.zeros(len(atoms_per_graph), h.shape[1], device=h.device, dtype=h.dtype)
        pooled.index_add_(0, graph_of_atom, h)
        return self.out_proj(pooled / atoms_per_graph.unsqueeze(1).to(h.dtype))


class CrossComponentAttention(nn.Module):
    def __init__(self, embed_dim, n_heads, dropout, attention="mha"):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, n_heads, dropout=dropout, batch_first=True)
        if attention == "identity":
            self.attn = None
        self.mode = attention
        self.norm1 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        if attention == "mixer":
            self.attn = None
            self.mixer = nn.Sequential(
                nn.Linear(4 * embed_dim, MIXER_HIDDEN), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(MIXER_HIDDEN, 4 * embed_dim),
            )

    def forward(self, lipid_embeds):
        if self.mode == "mixer":
            b = lipid_embeds.shape[0]
            attn_out = self.mixer(lipid_embeds.reshape(b, -1)).reshape(lipid_embeds.shape)
            attn_weights = torch.zeros(b, 4, 4, device=lipid_embeds.device)
        elif self.attn is None:
            attn_out = lipid_embeds
            attn_weights = torch.eye(lipid_embeds.shape[1], device=lipid_embeds.device).expand(lipid_embeds.shape[0], -1, -1)
        else:
            attn_out, attn_weights = self.attn(lipid_embeds, lipid_embeds, lipid_embeds)
        x = self.norm1(lipid_embeds + attn_out)
        x = self.norm2(x + self.ffn(x))
        return x.mean(dim=1), attn_weights


class LNPMFGO(nn.Module):
    def __init__(self, n_slots, tabular_dim, hp=HYPER, mf=None):
        super().__init__()
        mf = dict(MODEL_DEFAULTS, **(mf or {}))
        h, d = hp["hidden_dim"], hp["dropout"]
        names = ["shared"] if mf["encoders"] == "shared" else LIPID_NAMES
        if mf["encoders"] == "ecfp":
            self.gin_encoders = nn.ModuleDict({
                n: nn.Sequential(
                    nn.Linear(ECFP_BITS, h), nn.ReLU(), nn.Dropout(d),
                    nn.Linear(h, h), nn.ReLU(), nn.Dropout(d), nn.Linear(h, h),
                )
                for n in names
            })
        else:
            self.gin_encoders = nn.ModuleDict({
                n: GINEncoder(ATOM_FEATURES_DIM, h, h, hp["n_gin_layers"], d, mf["backbone"])
                for n in names
            })
        self.input_kind = "ecfp" if mf["encoders"] == "ecfp" else "graph"
        self.needs_edges = mf["backbone"] == "gine"
        self.cross_attn = CrossComponentAttention(h, hp["n_heads"], d, mf["attention"])
        self.study_embedding = nn.Embedding(n_slots, hp["study_emb_dim"])
        self.tabular_encoder = nn.Sequential(nn.Linear(tabular_dim, 32), nn.ReLU(), nn.Dropout(d), nn.Linear(32, 32))
        if not mf["study_emb"]:
            self.study_embedding = None
        fusion = h + 32 + (hp["study_emb_dim"] if mf["study_emb"] else 0)
        self.predictor = nn.Sequential(nn.Linear(fusion, 64), nn.ReLU(), nn.Dropout(d), nn.Linear(64, 1))
        self.role_embedding = nn.Embedding(len(LIPID_NAMES), h) if mf["encoders"] == "shared" else None

    def forward(self, graph_batch, tabular, study_ids):
        if self.input_kind == "ecfp":
            embs = [self.gin_encoders[n](graph_batch[:, k]) for k, n in enumerate(LIPID_NAMES)]
        elif self.role_embedding is None:
            embs = [self.gin_encoders[n](*graph_batch[n]) for n in LIPID_NAMES]
        else:
            embs = [self.gin_encoders["shared"](*graph_batch[n]) + self.role_embedding.weight[k] for k, n in enumerate(LIPID_NAMES)]
        formulation, attn = self.cross_attn(torch.stack(embs, dim=1))
        parts = [formulation, self.tabular_encoder(tabular)]
        if self.study_embedding is not None:
            parts.append(self.study_embedding(study_ids))
        return self.predictor(torch.cat(parts, dim=-1)).squeeze(-1), attn


class FlatMLP(nn.Module):
    def __init__(self, n_slots, kind, ident_dim, tabular_dim, hp=HYPER):
        super().__init__()
        d = hp["dropout"]
        self.input_kind, self.ident_dim = kind, ident_dim
        feat = {"ecfp": 4 * ECFP_BITS, "ident": ident_dim, "tab": 0}[kind]
        self.study_embedding = nn.Embedding(n_slots, hp["study_emb_dim"])
        self.net = nn.Sequential(
            nn.Linear(feat + tabular_dim + hp["study_emb_dim"], 256), nn.ReLU(), nn.Dropout(d),
            nn.Linear(256, 64), nn.ReLU(), nn.Dropout(d), nn.Linear(64, 1),
        )

    def forward(self, x, tabular, study_ids):
        parts = []
        if self.input_kind == "ecfp":
            parts.append(x.reshape(x.shape[0], -1))
        elif self.input_kind == "ident":
            oh = torch.zeros(x.shape[0], self.ident_dim + 1, device=tabular.device)
            oh.scatter_(1, torch.where(x >= 0, x, torch.full_like(x, self.ident_dim)), 1.0)
            parts.append(oh[:, :self.ident_dim])
        parts += [tabular, self.study_embedding(study_ids)]
        pred = self.net(torch.cat(parts, dim=-1)).squeeze(-1)
        return pred, torch.zeros(len(pred), 4, 4, device=pred.device)


def build_model(fold, hp, mf):
    mf = dict(MODEL_DEFAULTS, **(mf or {}))
    if mf["flat"]:
        return FlatMLP(fold["n_slots"], mf["flat"], fold["ident_dim"], fold["tabular_dim"], hp=hp)
    return LNPMFGO(fold["n_slots"], fold["tabular_dim"], hp=hp, mf=mf)


def param_counts(model):
    out = {name: sum(p.numel() for p in mod.parameters()) for name, mod in model.named_children()}
    out["total"] = sum(p.numel() for p in model.parameters())
    if hasattr(model, "gin_encoders"):
        out["per_encoder"] = sum(p.numel() for p in next(iter(model.gin_encoders.values())).parameters())
        out["n_encoders"] = len(model.gin_encoders)
    return out


# ----------------------------------------------------------------------------- training
def set_numerics(deterministic=False):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(bool(deterministic))


def graph_batch(data, rows_t, edges=False):
    ids = data.mol_ids_t[rows_t]
    return {n: data.store.batch(ids[:, k], edges) for k, n in enumerate(LIPID_NAMES)}


def set_unknown(model, slots_t, unknown):
    if model.study_embedding is None:
        return
    with torch.no_grad():
        model.study_embedding.weight[unknown] = model.study_embedding.weight[slots_t].mean(dim=0)


def forward_rows(model, data, fold_t, rows_t):
    kind = model.input_kind
    if kind == "graph":
        x = graph_batch(data, rows_t, model.needs_edges)
    elif kind == "ecfp":
        x = data.fp_t[data.mol_ids_t[rows_t]]
    elif kind == "ident":
        x = fold_t["ident"][rows_t]
    else:
        x = None
    return model(x, fold_t["tab"][rows_t], fold_t["sid"][rows_t])


def predict_rows(model, data, fold_t, rows, bs):
    model.eval()
    preds, attns = [], []
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            p, a = forward_rows(model, data, fold_t, rows[i:i + bs])
            preds.append(p)
            attns.append(a)
    return torch.cat(preds), torch.cat(attns)


def absolute_metrics(nm_true, nm_pred, nm_base):
    t, p = np.asarray(nm_true, float), np.asarray(nm_pred, float)
    lt, lp, lb = np.log10(t), np.log10(p), np.log10(nm_base)
    sse = lambda a, b: float(((a - b) ** 2).sum())
    return dict(
        RMSE_nm=float(np.sqrt(((t - p) ** 2).mean())),
        MAE_nm=float(np.abs(t - p).mean()),
        RMSE_nm_base=float(np.sqrt(((t - nm_base) ** 2).mean())),
        MAE_nm_base=float(np.abs(t - nm_base).mean()),
        R2_vs_mean_nm=1 - sse(t, p) / sse(t, nm_base),
        R2_vs_mean_log=1 - sse(lt, lp) / sse(lt, lb),
        median_abs_pct_err=float(np.median(np.abs(p - t) / t) * 100),
        base_nm=float(nm_base),
    )


def fold_metrics(y_true, y_pred):
    from scipy.stats import pearsonr, spearmanr
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    import warnings
    yt, yp = np.asarray(y_true, float), np.asarray(y_pred, float)
    m = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[m], yp[m]
    out = {"N": int(len(yt)), "n_nonfinite": int((~m).sum())}
    if len(yt) < 3:
        out.update(R2=None, RMSE=None, MAE=None, Pearson_r=None, Spearman_rho=None, rho_undefined=True)
        return out
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rho = float(spearmanr(yt, yp)[0]) if m.all() else float("nan")
        r = float(pearsonr(yt, yp)[0])
    out.update(
        R2=float(r2_score(yt, yp)),
        RMSE=float(np.sqrt(mean_squared_error(yt, yp))),
        MAE=float(mean_absolute_error(yt, yp)),
        Pearson_r=None if np.isnan(r) else r,
        Spearman_rho=None if np.isnan(rho) else rho,
        rho_undefined=bool(np.isnan(rho)),
    )
    return out


def train_one(data, arm, partition, seed, hp=HYPER, device="cuda", hooks=None, protocol=None):
    cfg = arm_cfg(arm, protocol)
    fold = prepare_fold(data, arm, partition, protocol, seed)
    if hooks and "fold" in hooks:
        fold = hooks["fold"](fold)
    run_seed = (seed * 1000003 + stable_int(partition)) % (2 ** 31 - 1)
    torch.manual_seed(run_seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(run_seed)
    shuffle_gen = torch.Generator().manual_seed(run_seed + 1)

    model = build_model(fold, hp, cfg.get("model")).to(device)
    fold_t = {k: torch.from_numpy(fold[k]).to(device) for k in ("tab", "y", "sid", "ident")}
    tr, va, te = (torch.from_numpy(fold[k]).to(device) for k in ("tr", "va", "te"))
    all_slots = torch.arange(fold["unknown"], device=device)
    train_slots = torch.from_numpy(fold["train_slots"]).to(device)
    set_unknown(model, all_slots, fold["unknown"])

    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=hp["epochs"])
    crit, bs = nn.MSELoss(), hp["batch_size"]
    best, best_state, wait, t0, epoch, curve = float("inf"), None, 0, time.time(), -1, []
    for epoch in range(hp["epochs"]):
        model.train()
        perm = tr[torch.randperm(len(tr), generator=shuffle_gen).to(device)]
        for i in range(0, len(perm), bs):
            rows_t = perm[i:i + bs]
            opt.zero_grad()
            pred, _ = forward_rows(model, data, fold_t, rows_t)
            loss = crit(pred, fold_t["y"][rows_t])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=hp["grad_clip"])
            opt.step()
        sched.step()

        if cfg["val_uses_unknown"]:
            set_unknown(model, train_slots, fold["unknown"])
        model.eval()
        vloss, nb = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(va), bs):
                pred, _ = forward_rows(model, data, fold_t, va[i:i + bs])
                vloss += crit(pred, fold_t["y"][va[i:i + bs]]).item()
                nb += 1
        vloss /= max(nb, 1)
        curve.append(vloss)
        if vloss < best:
            best, wait = vloss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= hp["patience"]:
                break

    failed = best_state is None
    if not failed:
        model.load_state_dict(best_state)
    set_unknown(model, train_slots, fold["unknown"])
    p_te, attn = predict_rows(model, data, fold_t, te, bs)
    p_va, _ = predict_rows(model, data, fold_t, va, bs)
    p_te, p_va, attn = p_te.cpu().numpy().astype(np.float64), p_va.cpu().numpy().astype(np.float64), attn.cpu().numpy()
    y_te = fold["y"][fold["te"]].astype(np.float64)

    metrics = fold_metrics(y_te, p_te)
    max_abs = float(np.nanmax(np.abs(p_te))) if np.isfinite(p_te).any() else float("nan")
    res = dict(
        arm=arm, protocol=cfg["protocol"], partition=partition, seed=seed, run_seed=run_seed,
        metrics=metrics, n_epochs=epoch + 1, best_val_loss=None if failed else best,
        train_size=int(len(fold["tr"])), val_size=int(len(fold["va"])), test_size=int(len(fold["te"])),
        n_slots=int(fold["n_slots"]), n_train_slots=int(len(fold["train_slots"])),
        max_abs_pred=max_abs, diverged=bool(not np.isfinite(p_te).all() or max_abs > DIVERGENCE_Z),
        failed=bool(failed), any_nan_pred=bool(not np.isfinite(p_te).all()),
        params=param_counts(model), scaler=fold["scaler"], seconds=round(time.time() - t0, 2),
        n_test_target_fallback=fold["n_test_target_fallback"], target=cfg["target"],
    )
    if fold["y_scale"] is not None:
        mu, sd = fold["y_scale"]
        nm_true, nm_pred = data.size[fold["te"]], 10 ** (p_te * sd + mu)
        res["absolute"] = absolute_metrics(nm_true, nm_pred, 10 ** mu)
        res["y_scale"] = [mu, sd]
    arrays = dict(
        row_id=fold["te"], y_true=y_te, y_pred=p_te, attn=attn.astype(np.float32),
        test_study_train_n=fold["study_train_n"][fold["te"]],
        val_row_id=fold["va"], val_true=fold["y"][fold["va"]].astype(np.float64), val_pred=p_va,
        val_curve=np.array(curve),
    )
    if fold["y_scale"] is not None:
        arrays.update(nm_true=nm_true, nm_pred=nm_pred)
    return res, arrays


# ----------------------------------------------------------------------------- stage driver
def config_for(data, arm, hp, deterministic, protocol=None):
    acfg = arm_cfg(arm, protocol)
    cfg = dict(
        arm=arm, arm_flags=acfg, hyper=hp, inputs=data.hashes,
        runner_sha256=sha256_file(__file__), torch_version=torch.__version__,
        tabular_cols=tabular_cols_for(acfg["tab_mode"]),
        numerics=dict(dtype="float32", tf32=False, amp=False, compile=False, deterministic=bool(deterministic)),
    )
    return cfg, hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def run_name(arm, protocol, fold_idx, seed):
    return f"{arm}__{protocol}__f{fold_idx:02d}__s{seed}"


def job_list(data, arm, seeds, folds, protocol=None):
    parts = data.partitions(arm_cfg(arm, protocol)["protocol"])
    idx = range(len(parts)) if folds is None else folds
    return [(i, parts[i], s) for i in idx for s in seeds]


def cmd_run(a):
    device = a.device if a.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if a.threads:
        torch.set_num_threads(a.threads)
    set_numerics(a.deterministic)
    hp = dict(HYPER)
    if a.epochs:
        hp["epochs"] = a.epochs
    data = Data(a.root, device)
    assert data.n == 712, "cohort counts changed"
    cfg, chash = config_for(data, a.arm, hp, a.deterministic, a.protocol)
    os.makedirs(a.out, exist_ok=True)
    proto = arm_cfg(a.arm, a.protocol)["protocol"]
    cfg_path = os.path.join(a.out, f"config__{a.arm}__{proto}.json")
    if os.path.exists(cfg_path):
        old = json.load(open(cfg_path))
        if old["config_hash"] != chash:
            sys.exit(f"REFUSED: {a.out} holds {a.arm}/{proto} with config {old['config_hash'][:10]}, this call has {chash[:10]}")
    else:
        write_atomic(cfg_path, lambda p: json.dump(dict(config=cfg, config_hash=chash), open(p, "w"), indent=1, sort_keys=True))

    jobs = job_list(data, a.arm, a.seeds, a.folds, a.protocol)
    if a.shard:
        k, n = (int(v) for v in a.shard.split("/"))
        jobs = [j for i, j in enumerate(jobs) if i % n == k]
    env = dict(
        torch=torch.__version__, device=device,
        gpu=torch.cuda.get_device_name(0) if device == "cuda" else None,
        numpy=np.__version__, pandas=pd.__version__, python=sys.version.split()[0],
        cpus=cgroup_cpus(), threads=torch.get_num_threads(),
        code_sha256=sha256_file(os.path.abspath(__file__)),
    )
    for fold_idx, partition, seed in jobs:
        name = run_name(a.arm, proto, fold_idx, seed)
        jpath, npath = os.path.join(a.out, name + ".json"), os.path.join(a.out, name + ".npz")
        if os.path.exists(jpath):
            if not os.path.isfile(npath):
                sys.exit(f"REFUSED: missing prediction artifact {npath}")
            if json.load(open(jpath))["config_hash"] != chash:
                sys.exit(f"REFUSED: {jpath} was written with a different config")
            continue
        res, arrays = train_one(data, a.arm, partition, seed, hp, device, protocol=a.protocol)
        res.update(fold_idx=fold_idx, config_hash=chash, env=env, name=name)
        write_atomic(npath, lambda p: np.savez_compressed(open(p, "wb"), **arrays))
        write_atomic(jpath, lambda p: json.dump(res, open(p, "w"), indent=1, sort_keys=True))
        mt = res["metrics"]
        r2_s = "nan" if mt["R2"] is None else f"{mt['R2']:+.4f}"
        rho_s = "nan" if mt["Spearman_rho"] is None else f"{mt['Spearman_rho']:+.3f}"
        div_s = "  DIVERGED" if res["diverged"] else ""
        print(
            f"{name}  N={mt['N']}  R2={r2_s}  rho={rho_s}  "
            f"ep={res['n_epochs']}  max|pred|={res['max_abs_pred']:.2f}{div_s}  {res['seconds']:.0f}s",
            flush=True,
        )


def cmd_launch(a):
    """Fixed launcher: fails non-zero if ANY worker fails OR if any expected JSON is missing."""
    n = a.workers or max(1, min(4, cgroup_cpus() // 4))
    threads = a.threads or max(1, min(4, cgroup_cpus() // n))
    os.makedirs(a.out, exist_ok=True)
    base = [
        sys.executable, os.path.abspath(__file__), "run",
        "--root", a.root, "--out", a.out, "--arm", a.arm,
        "--seeds", ",".join(str(s) for s in a.seeds),
        "--device", a.device, "--threads", str(threads),
    ]
    if a.folds is not None:
        base += ["--folds", ",".join(str(f) for f in a.folds)]
    if a.protocol:
        base += ["--protocol", a.protocol]
    if a.epochs:
        base += ["--epochs", str(a.epochs)]
    if a.deterministic:
        base += ["--deterministic"]
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), CUBLAS_WORKSPACE_CONFIG=":4096:8")
    procs = []
    for k in range(n):
        log = open(os.path.join(a.out, f"worker_{a.arm}_{k}.log"), "a")
        procs.append(subprocess.Popen(base + ["--shard", f"{k}/{n}"], stdout=log, stderr=subprocess.STDOUT, env=env))
    codes = [p.wait() for p in procs]
    print("workers finished with exit codes", codes, flush=True)
    if any(c != 0 for c in codes):
        sys.exit(1)

    # Verify every expected run JSON exists
    data = Data(a.root, "cpu")
    proto = arm_cfg(a.arm, a.protocol)["protocol"]
    expected = [run_name(a.arm, proto, i, s) + ext
                for i, _, s in job_list(data, a.arm, a.seeds, a.folds, a.protocol)
                for ext in (".json", ".npz")]
    missing = [f for f in expected if not os.path.exists(os.path.join(a.out, f))]
    if missing:
        print(f"ERROR: {len(missing)} expected runs missing after launch (first 5: {missing[:5]})", flush=True)
        sys.exit(2)
    print(f"Verified all {len(expected)} expected runs present for {a.arm}/{proto}.", flush=True)


def load_runs(out):
    runs = []
    for f in sorted(os.listdir(out)):
        if f.endswith(".json") and "__f" in f:
            runs.append(json.load(open(os.path.join(out, f))))
    return runs


def cmd_summarize(a):
    runs = load_runs(a.out)
    assert runs, f"no runs in {a.out}"
    rec = []
    for r in runs:
        m = r["metrics"]
        rec.append(dict(
            arm=r["arm"], protocol=r["protocol"], partition=r["partition"], fold_idx=r["fold_idx"],
            seed=r["seed"], N=m["N"], R2=np.nan if m["R2"] is None else m["R2"],
            rho=0.0 if m["Spearman_rho"] is None else m["Spearman_rho"],
            rho_undefined=m["rho_undefined"], n_epochs=r["n_epochs"], train_size=r["train_size"],
            max_abs_pred=r["max_abs_pred"], diverged=r["diverged"], failed=r["failed"], seconds=r["seconds"],
        ))
    df = pd.DataFrame(rec)
    df.to_csv(os.path.join(a.out, "runs.csv"), index=False)
    lines = [f"# Stage summary: {os.path.basename(os.path.normpath(a.out))}", ""]
    for (arm, proto), g in df.groupby(["arm", "protocol"]):
        fold = g.groupby("partition").agg(
            R2=("R2", "mean"), rho=("rho", "mean"), N=("N", "first"), seeds=("seed", "nunique"),
            diverged=("diverged", "sum"), failed=("failed", "sum"),
            max_abs_pred=("max_abs_pred", "max"), n_epochs=("n_epochs", "mean"),
        )
        fold.to_csv(os.path.join(a.out, f"folds__{arm}__{proto}.csv"))
        lines += [
            f"## {arm} ({proto})", "",
            f"Runs: {len(g)} ({len(fold)} folds x {g['seed'].nunique()} seeds). Diverged: {int(g['diverged'].sum())}, failed: {int(g['failed'].sum())}, undefined rho: {int(g['rho_undefined'].sum())}.",
            "",
            "| statistic over folds (seeds averaged within fold) | value |", "|---|---:|",
            f"| mean R2 (oracle diagnostic in P3) | {fold['R2'].mean():+.4f} |",
            f"| median R2 | {fold['R2'].median():+.4f} |",
            f"| mean Spearman rho | {fold['rho'].mean():+.4f} |",
            f"| median Spearman rho | {fold['rho'].median():+.4f} |",
            f"| minimum fold R2 | {fold['R2'].min():+.2f} |",
            f"| mean epochs | {g['n_epochs'].mean():.1f} |",
            f"| mean seconds per run | {g['seconds'].mean():.1f} |", "",
        ]
    open(os.path.join(a.out, "SUMMARY.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def cmd_hash(a):
    names = sorted(
        f for f in os.listdir(a.out)
        if os.path.isfile(os.path.join(a.out, f))
        and f != "SHA256SUMS.txt" and not f.endswith(".tmp") and not f.endswith(".log")
    )
    write_atomic(
        os.path.join(a.out, "SHA256SUMS.txt"),
        lambda p: open(p, "w").write("".join(f"{sha256_file(os.path.join(a.out, f))}  {f}\n" for f in names)),
    )
    print(f"hashed {len(names)} files in {a.out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "launch"):
        p = sub.add_parser(name)
        p.add_argument("--root", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--arm", required=True, choices=sorted(ARMS))
        p.add_argument("--seeds", default=DEFAULT_SEEDS, type=lambda s: [int(v) for v in s.split(",")])
        p.add_argument("--protocol", default=None, choices=("P3", *KNOWN_LAB))
        p.add_argument("--folds", default=None, type=lambda s: [int(v) for v in s.split(",")])
        p.add_argument("--epochs", type=int, default=0)
        p.add_argument("--device", default="auto")
        p.add_argument("--threads", type=int, default=0)
        p.add_argument("--deterministic", action="store_true")
        p.add_argument("--shard", default=None)
        p.add_argument("--workers", type=int, default=0)
    p = sub.add_parser("summarize")
    p.add_argument("--out", required=True)
    p = sub.add_parser("hash")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"run": cmd_run, "launch": cmd_launch, "summarize": cmd_summarize, "hash": cmd_hash}[a.cmd](a)


if __name__ == "__main__":
    main()
