"""Fragment GFlowNet using torchgfn with rewards derived only from two QSAR classifiers."""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass
from itertools import islice

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, rdBase
from rdkit.Chem import BRICS, Lipinski
from torch import nn

from gfn.env import DiscreteEnv
from gfn.estimators import DiscretePolicyEstimator
from gfn.gflownet import TBGFlowNet
from gfn.states import DiscreteStates

from .chemistry import canonicalize_smiles, count_elements, calculate_properties
from .qsar import predict_model_proba, validate_classifier_bundle


ALLOWED_ATOMIC_NUMBERS = {6, 7, 8, 9, 15, 16, 17, 35, 53}
RARE_ATOMIC_NUMBERS = {15, 35, 53}  # P, Br, I


def normalize_checkpoint_signature(signature: dict | None) -> dict | None:
    """Translate old vocabulary field names without changing their values."""
    if not isinstance(signature, dict) or "vocabulary_config" not in signature:
        return signature
    legacy_keys = {
        "tan_suat_toi_thieu": "min_frequency",
        "tan_suat_hiem_toi_thieu": "min_rare_frequency",
        "so_fragment_toi_da": "max_fragments",
        "heavy_toi_thieu": "min_heavy_atoms",
        "heavy_toi_da": "max_heavy_atoms",
        "dummy_toi_da": "max_dummy_atoms",
    }
    normalized = signature.copy()
    normalized["vocabulary_config"] = {
        legacy_keys.get(key, key): value
        for key, value in signature["vocabulary_config"].items()
    }
    return normalized


def set_torch_seed(seed: int = 42) -> None:
    """Set deterministic seeds for Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _brics_label_number(label: str) -> int:
    """BRICS uses labels 7a/7b, but dummy-atom isotopes in SMILES retain only the number 7."""
    return int("".join(c for c in str(label) if c.isdigit()))


def _brics_compatible_pairs() -> set[tuple[int, int]]:
    pair: set[tuple[int, int]] = set()
    for group in BRICS.reactionDefs:
        for a, b, _ in group:
            ia, ib = _brics_label_number(a), _brics_label_number(b)
            pair.add((ia, ib))
            pair.add((ib, ia))
    return pair


BRICS_COMPATIBLE_PAIRS = _brics_compatible_pairs()

# BRICSBuild can generate many intermediate products that cannot be sanitized or kekulized.
# These are normal rejected candidates, not errors that should stop training.
# Instead of allowing RDKit to print every warning to stderr, count them for quantitative auditing.
_BRICS_BUILD_STATS: Counter[str] = Counter()


def get_brics_build_stats(reset: bool = False) -> dict[str, int | float]:
    """Return statistics for attempted BRICS products and their rejection rate."""
    attempts = int(_BRICS_BUILD_STATS["attempted_assemblies"])
    products = int(_BRICS_BUILD_STATS["attempted_products"])
    failed = int(_BRICS_BUILD_STATS["failed_sanitization"])
    empty_attempts = int(_BRICS_BUILD_STATS["no_products"])
    result: dict[str, int | float] = {
        "attempted_assemblies": attempts,
        "attempted_products": products,
        "failed_sanitization": failed,
        "valid_products": int(_BRICS_BUILD_STATS["valid_products"]),
        "no_products": empty_attempts,
        "brics_build_errors": int(_BRICS_BUILD_STATS["brics_build_errors"]),
        "failed_sanitization_rate": float(failed / products) if products else 0.0,
        "empty_assembly_rate": float(empty_attempts / attempts) if attempts else 0.0,
    }
    if reset:
        _BRICS_BUILD_STATS.clear()
    return result


def get_dummy_labels(mol: Chem.Mol) -> tuple[int, ...]:
    """Return isotope labels on BRICS dummy atoms."""
    return tuple(sorted(int(a.GetIsotope()) for a in mol.GetAtoms() if a.GetAtomicNum() == 0))


def count_real_heavy_atoms(mol: Chem.Mol) -> int:
    """Count real heavy atoms, excluding BRICS dummy atoms."""
    return sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() > 1)


def has_disallowed_atoms(mol: Chem.Mol) -> bool:
    """Reject fragments with radicals, real isotopes, or elements outside common drug-like space."""
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 0:
            continue
        if atom.GetAtomicNum() not in ALLOWED_ATOMIC_NUMBERS:
            return True
        if atom.GetNumRadicalElectrons() != 0:
            return True
        if atom.GetIsotope() not in (0,):
            return True
    return False


def pair_dummies_with_hydrogen(mol: Chem.Mol) -> Chem.Mol | None:
    """Remove remaining open BRICS dummy atoms; RDKit adds hydrogens by valence during sanitization."""
    try:
        rw = Chem.RWMol(mol)
        for idx in sorted(
            [a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0], reverse=True
        ):
            rw.RemoveAtom(idx)
        result = rw.GetMol()
        # Do not log candidates that are expected to fail; simply return None.
        with rdBase.BlockLogs():
            status = Chem.SanitizeMol(result, catchErrors=True)
        if status != Chem.SanitizeFlags.SANITIZE_NONE:
            return None
        return result
    except Exception:
        return None


def attach_brics_fragment(current_mol: Chem.Mol, fragment: Chem.Mol) -> Chem.Mol | None:
    """Attach exactly one fragment through a BRICS reaction and select the smallest canonical product.

    Selecting the lexicographically smallest canonical product makes the transition
    deterministic: the same state and action always produce the same next state.
    Because the state stores fragment order, the implemented DAG is a tree and the
    backward probability is 1.
    """
    _BRICS_BUILD_STATS["attempted_assemblies"] += 1
    products: list[tuple[str, Chem.Mol]] = []
    try:
        # RDKit writes kekulization errors to stderr before raising an exception.
        # Restrict BlockLogs to candidate evaluation so RDKit errors elsewhere remain visible.
        with rdBase.BlockLogs():
            generator = BRICS.BRICSBuild(
                [fragment],
                seeds=[current_mol],
                onlyCompleteMols=False,
                uniquify=True,
                scrambleReagents=False,
                maxDepth=0,
            )
            for p in islice(generator, 64):
                _BRICS_BUILD_STATS["attempted_products"] += 1
                status = Chem.SanitizeMol(p, catchErrors=True)
                if status != Chem.SanitizeFlags.SANITIZE_NONE:
                    _BRICS_BUILD_STATS["failed_sanitization"] += 1
                    continue
                try:
                    smi = Chem.MolToSmiles(p, canonical=True, isomericSmiles=True)
                except Exception:
                    _BRICS_BUILD_STATS["failed_sanitization"] += 1
                    continue
                _BRICS_BUILD_STATS["valid_products"] += 1
                products.append((smi, Chem.Mol(p)))
    except Exception:
        _BRICS_BUILD_STATS["brics_build_errors"] += 1
        return None
    if not products:
        _BRICS_BUILD_STATS["no_products"] += 1
        return None
    products.sort(key=lambda x: x[0])
    return Chem.Mol(products[0][1])


def build_fragment_vocabulary(
    smiles: list[str] | pd.Series,
    min_frequency: int = 8,
    min_rare_frequency: int = 20,
    max_fragments: int = 512,
    min_heavy_atoms: int = 3,
    max_heavy_atoms: int = 20,
    max_dummy_atoms: int = 3,
) -> pd.DataFrame:
    """Build an action vocabulary from BRICS fragments observed in the development set.

    Frequency is counted by the number of molecules containing a fragment, not the
    number of repeated occurrences within a molecule. P/Br/I fragments are retained
    only when sufficiently frequent to avoid reproducing the rare-token amplification
    caused by exploration in the earlier SELFIES implementation.
    """
    count: Counter[str] = Counter()
    for smi in smiles:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            continue
        try:
            frags = BRICS.BRICSDecompose(
                mol,
                minFragmentSize=min_heavy_atoms,
                keepNonLeafNodes=False,
                returnMols=False,
            )
        except Exception:
            continue
        # Each molecule contributes at most once to a fragment's frequency.
        # Sort so Counter insertion order does not depend on Python's hash seed.
        # This is critical because fragment_id is the checkpoint action ID.
        for frag_smi in sorted(set(frags)):
            count[str(frag_smi)] += 1

    rows = []
    for frag_smi, freq in count.items():
        if freq < min_frequency:
            continue
        mol = Chem.MolFromSmiles(frag_smi)
        if mol is None or has_disallowed_atoms(mol):
            continue
        labels = get_dummy_labels(mol)
        if not labels or len(labels) > max_dummy_atoms:
            continue
        heavy = count_real_heavy_atoms(mol)
        if not (min_heavy_atoms <= heavy <= max_heavy_atoms):
            continue
        real_atomic_nums = {a.GetAtomicNum() for a in mol.GetAtoms() if a.GetAtomicNum() > 0}
        if real_atomic_nums & RARE_ATOMIC_NUMBERS and freq < min_rare_frequency:
            continue
        rows.append(
            {
                "fragment_smiles": Chem.MolToSmiles(mol, canonical=True),
                "frequency": int(freq),
                "heavy_atoms": int(heavy),
                "n_dummy": int(len(labels)),
                "dummy_labels": ";".join(map(str, labels)),
                "has_ring": int(Lipinski.RingCount(mol) > 0),
                "has_aromatic_ring": int(Lipinski.NumAromaticRings(mol) > 0),
                "contains_P": int(15 in real_atomic_nums),
                "contains_S": int(16 in real_atomic_nums),
                "contains_Br": int(35 in real_atomic_nums),
            }
        )

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("No BRICS fragment vocabulary remained after curation.")
    frame = (
        frame.sort_values(
            ["frequency", "has_aromatic_ring", "heavy_atoms", "fragment_smiles"],
            ascending=[False, False, False, True],
            kind="mergesort",
        )
        .drop_duplicates("fragment_smiles")
        .head(int(max_fragments))
        .reset_index(drop=True)
    )
    frame.insert(0, "fragment_id", np.arange(len(frame), dtype=int))
    return frame


@dataclass
class FragmentRecord:
    smiles: str
    mol: Chem.Mol
    frequency: int
    heavy_atoms: int
    labels: tuple[int, ...]
    has_ring: bool
    has_aromatic_ring: bool


class FragmentGFNEnv(DiscreteEnv):
    """TorchGFN DiscreteEnv for a sequence of add-fragment actions.

    A state is a fixed-length tensor of size `max_fragments`; 0 denotes padding and
    fragment action `a` is stored as `a+1`. Exit is the final action managed by
    DiscreteEnv.
    """

    supports_enumeration = False

    def __init__(
        self,
        fragment_table: pd.DataFrame,
        bundle_bace1: dict,
        bundle_ache: dict,
        max_fragments: int = 6,
        min_fragments: int = 2,
        max_heavy_atoms: int = 50,
        min_terminal_heavy_atoms: int = 12,
        max_fragment_repeat: int = 2,
        start_with_ring_fragment: bool = True,
        reward_beta: float = 1.0,
        device: str | torch.device = "cpu",
        debug: bool = False,
    ) -> None:
        self.fragment_table = fragment_table.reset_index(drop=True).copy()
        self.fragments: list[FragmentRecord] = []
        for _, r in self.fragment_table.iterrows():
            mol = Chem.MolFromSmiles(r["fragment_smiles"])
            if mol is None:
                raise ValueError(f"Invalid fragment: {r['fragment_smiles']}")
            self.fragments.append(
                FragmentRecord(
                    smiles=str(r["fragment_smiles"]),
                    mol=mol,
                    frequency=int(r["frequency"]),
                    heavy_atoms=int(r["heavy_atoms"]),
                    labels=tuple(int(x) for x in str(r["dummy_labels"]).split(";") if x),
                    has_ring=bool(r["has_ring"]),
                    has_aromatic_ring=bool(r["has_aromatic_ring"]),
                )
            )
        self.vocab_size = len(self.fragments)
        self.max_fragments = int(max_fragments)
        self.min_fragments = int(min_fragments)
        self.max_heavy_atoms = int(max_heavy_atoms)
        self.min_terminal_heavy_atoms = int(min_terminal_heavy_atoms)
        self.max_fragment_repeat = int(max_fragment_repeat)
        self.reward_beta = float(reward_beta)
        self.bundle_bace1 = bundle_bace1
        self.bundle_ache = bundle_ache
        self._mol_cache: dict[tuple[int, ...], Chem.Mol | None] = {(): None}
        self._smiles_cache: dict[tuple[int, ...], str | None] = {}

        if start_with_ring_fragment:
            starter = [i for i, f in enumerate(self.fragments) if f.has_ring]
            if not starter:
                starter = list(range(self.vocab_size))
        else:
            starter = list(range(self.vocab_size))
        self.starter_ids = tuple(starter)

        device = torch.device(device)
        s0 = torch.zeros(self.max_fragments, dtype=torch.long, device=device)
        sf = torch.full((self.max_fragments,), -1, dtype=torch.long, device=device)
        super().__init__(
            n_actions=self.vocab_size + 1,
            s0=s0,
            state_shape=(self.max_fragments,),
            sf=sf,
            debug=debug,
        )

    def make_states_class(self) -> type[DiscreteStates]:
        env = self

        class FragmentStates(DiscreteStates):
            state_shape = env.state_shape
            s0 = env.s0
            sf = env.sf
            n_actions = env.n_actions

            def _compute_forward_masks(self) -> torch.Tensor:
                return env._forward_masks(self.tensor)

            def _compute_backward_masks(self) -> torch.Tensor:
                return env._backward_masks(self.tensor)

        return FragmentStates

    @staticmethod
    def _seq_from_row(row: torch.Tensor | np.ndarray | list[int]) -> tuple[int, ...]:
        vals = row.detach().cpu().tolist() if isinstance(row, torch.Tensor) else list(row)
        return tuple(int(v) - 1 for v in vals if int(v) > 0)

    def _mol_from_seq(self, seq: tuple[int, ...]) -> Chem.Mol | None:
        if seq in self._mol_cache:
            mol = self._mol_cache[seq]
            return Chem.Mol(mol) if mol is not None else None
        if not seq:
            return None
        prefix = seq[:-1]
        if not prefix:
            mol = Chem.Mol(self.fragments[seq[-1]].mol)
        else:
            current = self._mol_from_seq(prefix)
            if current is None:
                self._mol_cache[seq] = None
                return None
            mol = attach_brics_fragment(current, self.fragments[seq[-1]].mol)
        self._mol_cache[seq] = Chem.Mol(mol) if mol is not None else None
        return Chem.Mol(mol) if mol is not None else None

    def seq_to_smiles(self, seq: tuple[int, ...]) -> str | None:
        if seq in self._smiles_cache:
            return self._smiles_cache[seq]
        mol = self._mol_from_seq(seq)
        if mol is None:
            self._smiles_cache[seq] = None
            return None
        closed = pair_dummies_with_hydrogen(mol)
        if closed is None:
            self._smiles_cache[seq] = None
            return None
        smi = canonicalize_smiles(Chem.MolToSmiles(closed, canonical=True, isomericSmiles=True))
        self._smiles_cache[seq] = smi
        return smi

    def states_to_smiles(self, states: DiscreteStates) -> list[str | None]:
        flat = states.tensor.reshape(-1, self.max_fragments)
        return [self.seq_to_smiles(self._seq_from_row(row)) for row in flat]

    def _can_attach(self, current_labels: tuple[int, ...], fragment_labels: tuple[int, ...]) -> bool:
        return any((a, b) in BRICS_COMPATIBLE_PAIRS for a in current_labels for b in fragment_labels)

    def _forward_masks(self, tensor: torch.Tensor) -> torch.Tensor:
        flat = tensor.reshape(-1, self.max_fragments)
        masks = torch.zeros((flat.shape[0], self.n_actions), dtype=torch.bool, device=tensor.device)
        for i, row in enumerate(flat):
            if torch.all(row == -1):
                continue
            seq = self._seq_from_row(row)
            n = len(seq)
            if n == 0:
                masks[i, list(self.starter_ids)] = True
                continue

            mol = self._mol_from_seq(seq)
            if mol is None:
                continue
            heavy_now = count_real_heavy_atoms(mol)
            labels_now = get_dummy_labels(mol)

            # Enable exit only after the structure reaches the minimum size.
            if n >= self.min_fragments:
                smi = self.seq_to_smiles(seq)
                if smi is not None:
                    m = Chem.MolFromSmiles(smi)
                    if m is not None and count_real_heavy_atoms(m) >= self.min_terminal_heavy_atoms:
                        masks[i, -1] = True

            if n >= self.max_fragments or not labels_now:
                # If no attachment points remain, stopping is the only valid action.
                if not masks[i, -1] and n >= self.min_fragments:
                    masks[i, -1] = True
                continue

            count = Counter(seq)
            for a, frag in enumerate(self.fragments):
                if count[a] >= self.max_fragment_repeat:
                    continue
                if heavy_now + frag.heavy_atoms > self.max_heavy_atoms:
                    continue
                if self._can_attach(labels_now, frag.labels):
                    masks[i, a] = True

            # Avoid all-false rows that would break the sampler. A valid state may
            # always stop when no attachment is possible, even below the terminal minimum.
            if not masks[i].any():
                masks[i, -1] = True

        return masks.reshape(*tensor.shape[:-1], self.n_actions)

    def _backward_masks(self, tensor: torch.Tensor) -> torch.Tensor:
        flat = tensor.reshape(-1, self.max_fragments)
        masks = torch.zeros((flat.shape[0], self.vocab_size), dtype=torch.bool, device=tensor.device)
        for i, row in enumerate(flat):
            if torch.all(row == -1):
                continue
            seq = self._seq_from_row(row)
            if seq:
                masks[i, seq[-1]] = True
        return masks.reshape(*tensor.shape[:-1], self.vocab_size)

    def step(self, states: DiscreteStates, actions) -> DiscreteStates:
        x = states.tensor.clone()
        flat_x = x.reshape(-1, self.max_fragments)
        flat_a = actions.tensor.reshape(-1).long()
        for i, a in enumerate(flat_a.tolist()):
            zeros = torch.nonzero(flat_x[i] == 0, as_tuple=False)
            if len(zeros) == 0:
                continue
            flat_x[i, int(zeros[0, 0])] = int(a) + 1
        return self.States(x)

    def backward_step(self, states: DiscreteStates, actions) -> DiscreteStates:
        x = states.tensor.clone()
        flat_x = x.reshape(-1, self.max_fragments)
        for i in range(flat_x.shape[0]):
            nz = torch.nonzero(flat_x[i] > 0, as_tuple=False)
            if len(nz):
                flat_x[i, int(nz[-1, 0])] = 0
        return self.States(x)

    def reward(self, states: DiscreteStates) -> torch.Tensor:
        """Reward depends only on BACE1 and AChE QSAR active-class probabilities."""
        smiles = self.states_to_smiles(states)
        valid_idx = [i for i, s in enumerate(smiles) if s is not None]
        rewards = np.full(len(smiles), 1e-8, dtype=np.float32)
        if valid_idx:
            valid_smiles = [str(smiles[i]) for i in valid_idx]
            p_b = predict_model_proba(self.bundle_bace1, valid_smiles)
            p_a = predict_model_proba(self.bundle_ache, valid_smiles)
            dual = np.sqrt(np.clip(p_b, 1e-8, 1.0) * np.clip(p_a, 1e-8, 1.0))
            dual = np.power(dual, self.reward_beta)
            rewards[np.asarray(valid_idx)] = np.maximum(dual, 1e-8)
        out = torch.tensor(rewards, dtype=torch.get_default_dtype(), device=states.device)
        return out.reshape(states.batch_shape)

    # The APIs below are not used for the very large molecular state space, but are
    # defined so the environment class satisfies the torchgfn contract.
    def make_random_states(self, batch_shape, conditions=None, device=None, debug=False):
        raise NotImplementedError("Random-state initialization is not used for the molecular GFlowNet.")

    @property
    def n_states(self) -> int:
        v = self.vocab_size
        return sum(v**k for k in range(self.max_fragments + 1))

    @property
    def n_terminating_states(self) -> int:
        return self.n_states

    @property
    def all_states(self):
        raise NotImplementedError("The molecular state space is not enumerated.")

    @property
    def terminating_states(self):
        raise NotImplementedError("The terminal molecular state space is not enumerated.")

    def get_states_indices(self, states):
        raise NotImplementedError("Tabular enumeration is not used.")

    def get_terminating_states_indices(self, states):
        raise NotImplementedError("Tabular enumeration is not used.")

    def true_dist(self, condition=None):
        raise NotImplementedError("The target distribution is known only up to a normalization constant.")

    def log_partition(self, condition=None):
        raise NotImplementedError("logZ is learned by Trajectory Balance.")

    def sample_conditions(self, batch_shape):
        raise NotImplementedError("The current environment is not conditional.")


class FragmentPolicyNet(nn.Module):
    """GRU policy over fragment-ID sequences; torchgfn handles masking and sampling."""

    def __init__(
        self,
        max_fragments: int,
        vocab_size: int,
        frequencies: np.ndarray,
        embedding_dim: int = 128,
        hidden_dim: int = 256,
        n_layers: int = 2,
    ) -> None:
        super().__init__()
        self.input_dim = int(max_fragments)
        self.embedding = nn.Embedding(vocab_size + 1, embedding_dim, padding_idx=0)
        self.gru = nn.GRU(
            embedding_dim,
            hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=0.1 if n_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, vocab_size + 1),
        )
        # Initialize action biases from fragment frequencies in development chemistry.
        freq = np.asarray(frequencies, dtype=float)
        prior = freq / max(freq.sum(), 1.0)
        bias = np.log(np.clip(prior, 1e-8, None))
        with torch.no_grad():
            self.head[-1].bias[:vocab_size].copy_(torch.tensor(bias, dtype=torch.float32))
            self.head[-1].bias[vocab_size] = -2.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The estimator may pass a regular batch (B, L) or a trajectory batch
        # (T, B, L); flatten all batch dimensions and restore them at the output.
        batch_shape = x.shape[:-1]
        ids = x.long().clamp(min=0).reshape(-1, self.input_dim)
        emb = self.embedding(ids)
        out, _ = self.gru(emb)
        lengths = (ids > 0).sum(dim=-1)
        gather_idx = torch.clamp(lengths - 1, min=0)
        batch_idx = torch.arange(ids.shape[0], device=ids.device)
        h = out[batch_idx, gather_idx]
        logits = self.head(h)
        return logits.reshape(*batch_shape, logits.shape[-1])


def build_torchgfn(
    fragment_table: pd.DataFrame,
    bundle_bace1: dict,
    bundle_ache: dict,
    device: str | torch.device,
    max_fragments: int = 6,
    min_fragments: int = 2,
    max_heavy_atoms: int = 50,
    min_terminal_heavy_atoms: int = 12,
    max_fragment_repeat: int = 2,
    start_with_ring_fragment: bool = True,
    reward_beta: float = 1.0,
    embedding_dim: int = 128,
    hidden_dim: int = 256,
    n_layers: int = 2,
):
    """Initialize the environment, PF estimator, and torchgfn TBGFlowNet."""
    validate_classifier_bundle(bundle_bace1, "BACE1")
    validate_classifier_bundle(bundle_ache, "ACHE")
    env = FragmentGFNEnv(
        fragment_table=fragment_table,
        bundle_bace1=bundle_bace1,
        bundle_ache=bundle_ache,
        max_fragments=max_fragments,
        min_fragments=min_fragments,
        max_heavy_atoms=max_heavy_atoms,
        min_terminal_heavy_atoms=min_terminal_heavy_atoms,
        max_fragment_repeat=max_fragment_repeat,
        start_with_ring_fragment=start_with_ring_fragment,
        reward_beta=reward_beta,
        device=device,
    )
    module_pf = FragmentPolicyNet(
        max_fragments=max_fragments,
        vocab_size=env.vocab_size,
        frequencies=fragment_table["frequency"].to_numpy(dtype=float),
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
    )
    pf = DiscretePolicyEstimator(module=module_pf, n_actions=env.n_actions)
    gflownet = TBGFlowNet(
        pf=pf,
        pb=None,
        init_logZ=0.0,
        constant_pb=True,
        log_reward_clip_min=math.log(1e-8),
    ).to(device)
    return env, gflownet


def score_smiles(
    smiles: list[str],
    bundle_bace1: dict,
    bundle_ache: dict,
) -> pd.DataFrame:
    """Score QSAR and audit properties; QED and other properties do not enter the reward."""
    smiles_canonical = [canonicalize_smiles(s) for s in smiles]
    rows = []
    valid = [s for s in smiles_canonical if s is not None]
    if not valid:
        return pd.DataFrame()
    p_b = predict_model_proba(bundle_bace1, valid)
    p_a = predict_model_proba(bundle_ache, valid)
    for smi, pb, pa in zip(valid, p_b, p_a):
        props = calculate_properties(smi) or {}
        atoms = count_elements(smi)
        rows.append(
            {
                "SMILES": smi,
                "p_BACE1": float(pb),
                "p_ACHE": float(pa),
                "dual_score": float(math.sqrt(max(pb, 1e-8) * max(pa, 1e-8))),
                **props,
                "n_P": int(atoms.get("P", 0)),
                "n_S": int(atoms.get("S", 0)),
                "n_Br": int(atoms.get("Br", 0)),
            }
        )
    return pd.DataFrame(rows)
