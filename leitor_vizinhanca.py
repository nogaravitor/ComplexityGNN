"""
leitor_vizinhanca.py — Passe de Neighborhood Signatures por nó.

Calcula histogramas de vizinhança para raios k=1 e k=2 via arestas estruturais,
armazenando-os em mol.extra["neighborhood_sigs"]. O contexto local de um nó
(e.g. For rodeado de outro For vs. de Assign) é um sinal útil para estimar complexidade.

O mol_to_data() em gnn_model_modular.py consome esses histogramas quando
FeatureSet.NEIGHBORHOOD_SIG está ativo na config.
"""
from __future__ import annotations
__version__ = "1.0"

from collections import defaultdict
from reader_protocol import ReaderPass
from schema import MoleculeGraph


_STRUCTURAL_EDGE_TYPES = frozenset({
    "enlace", "enlace_transitive", "sequencia",
    "seq", "func_entry", "branch_true", "branch_false",
})


class NeighborhoodSigPass(ReaderPass):
    """
    Para cada átomo, calcula histogramas de tipos de vizinhos a k=1 e k=2 hops.
    Armazena em mol.extra["neighborhood_sigs"]: {atom_id: {"k1": {tipo: n}, "k2": {tipo: n}}}.
    Idempotente: re-execução limpa e recalcula.
    """

    def __init__(self, use_structural_only: bool = True):
        """
        use_structural_only: se True, usa apenas arestas enlace/sequencia.
        Se False, inclui também arestas de fluxo (mais contexto, mais custo).
        """
        self._struct_only = use_structural_only

    @property
    def pass_name(self) -> str:
        return "neighborhood_sig"

    def required_passes(self) -> list:
        return ["atomic", "topological"]

    def enrich(self, code_str: str, language: str,
               mol: MoleculeGraph) -> MoleculeGraph:
        """Calcula neighborhood signatures para todos os átomos da molécula."""
        atoms = mol.atoms
        if not atoms:
            return mol

        atom_type = {a.atom_id: a.atom_type for a in atoms}
        all_atom_types = sorted(set(atom_type.values()))

        adj: dict[int, set] = defaultdict(set)
        edges_to_use = mol.structural_edges()
        if not self._struct_only:
            edges_to_use += mol.flow_edges()

        for e in edges_to_use:
            s, t = e.source_id, e.target_id
            if s in atom_type and t in atom_type:
                adj[s].add(t)
                adj[t].add(s)   # não-dirigido para vizinhança

        sigs: dict = {}
        for atom in atoms:
            aid = atom.atom_id

            k1_neighbors = adj.get(aid, set())
            k1_hist = defaultdict(int)
            for nb in k1_neighbors:
                k1_hist[atom_type[nb]] += 1

            k2_frontier = set()
            for nb in k1_neighbors:
                k2_frontier.update(adj.get(nb, set()))
            k2_frontier -= k1_neighbors
            k2_frontier.discard(aid)
            k2_hist = defaultdict(int)
            for nb in k2_frontier:
                k2_hist[atom_type[nb]] += 1

            sigs[aid] = {
                "k1": dict(k1_hist),
                "k2": dict(k2_hist),
            }

        mol.extra["neighborhood_sigs"] = sigs
        mol.extra["neighborhood_atom_types"] = all_atom_types
        return mol


def neighborhood_sig_to_vector(atom_id: int,
                                sigs: dict,
                                atom_type_vocab: list) -> list:
    """
    Converte a neighborhood signature de um átomo em vetor numérico.
    Retorna vetor de tamanho 2 × len(atom_type_vocab): primeira metade k=1, segunda k=2.
    Os valores são normalizados pela contagem total de cada raio.
    """
    n = len(atom_type_vocab)
    vec = [0.0] * (2 * n)
    if atom_id not in sigs:
        return vec

    sig = sigs[atom_id]
    idx_map = {t: i for i, t in enumerate(atom_type_vocab)}

    total_k1 = max(sum(sig["k1"].values()), 1)
    for atype, cnt in sig["k1"].items():
        if atype in idx_map:
            vec[idx_map[atype]] = cnt / total_k1

    total_k2 = max(sum(sig["k2"].values()), 1)
    for atype, cnt in sig["k2"].items():
        if atype in idx_map:
            vec[n + idx_map[atype]] = cnt / total_k2

    return vec


# Vocabulário global padrão (expandido dinamicamente na prática)
DEFAULT_ATOM_VOCAB = [
    "Module", "FunctionDef", "AsyncFunctionDef", "ClassDef",
    "For", "While", "If", "Try", "With", "Return",
    "Assign", "AugAssign", "AnnAssign", "Expr",
    "Call", "Import", "ImportFrom", "Lambda",
    "Yield", "Raise",
]
