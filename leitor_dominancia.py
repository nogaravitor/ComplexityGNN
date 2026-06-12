"""
leitor_dominancia.py — Passe de arestas de dominância (ProGraML).

__version__ = "1.0"

Dominância (Lengauer-Tarjan / Cooper et al.):
  O nó A DOMINA o nó B se e somente se todo caminho do entry até B
  passa por A. Em código, isso captura estruturas como:
    - O header de um loop domina o corpo inteiro do loop
    - Uma guarda `if x > 0` domina o bloco then

Tipos de aresta adicionados ao MoleculeGraph:
  dominance      — A domina B (A está em todo caminho do entry para B)
  post_dominance — B pós-domina A (B está em todo caminho de A ao exit)

Em ProGraML (Cummins 2020), arestas de dominância permitem que a GNN
aprenda relações de controle que não aparecem nas arestas de fluxo direto.
Ex: o header `for i in range(n)` domina o `if arr[i] > 0` dois níveis
abaixo — informação que só aparece implicitamente nas arestas CFG.

Referências:
  - ProGraML (Cummins et al. 2020): https://arxiv.org/abs/2003.10536
  - Cooper, Harvey, Kennedy (2001): "A Simple, Fast Dominance Algorithm"

Uso:
    from leitor_dominancia import DominancePass
    orchestrator.register_pass(DominancePass(), after="pdg")
    # ou standalone:
    python leitor_dominancia.py
"""

from __future__ import annotations

__version__ = "1.0"

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from reader_protocol import ReaderPass
from schema import MoleculeGraph, GraphEdge
from edge_registry import get_registry


def compute_dominators(entry: int, nodes: set, edges: list) -> dict:
    """
    Calcula o conjunto de dominadores de cada nó via algoritmo iterativo
    (Cooper et al. 2001). Retorna {node_id: set_of_dominator_ids}, onde
    o nó está sempre incluído no seu próprio conjunto de dominadores.
    """
    if not nodes:
        return {}

    preds: dict = {n: set() for n in nodes}
    for src, tgt in edges:
        if tgt in preds:
            preds[tgt].add(src)

    # Inicializa: dom(entry) = {entry}, dom(todos) = N (todos os nós)
    dom: dict = {}
    dom[entry] = {entry}
    for n in nodes:
        if n != entry:
            dom[n] = set(nodes)

    changed = True
    while changed:
        changed = False
        for n in nodes:
            if n == entry:
                continue
            pred_doms = [dom[p] for p in preds[n] if p in dom]
            if not pred_doms:
                new_dom = {n}
            else:
                new_dom = set.intersection(*pred_doms) | {n}
            if new_dom != dom.get(n):
                dom[n] = new_dom
                changed = True

    return dom


def immediate_dominator(n: int, dom: dict) -> int | None:
    """
    Retorna o dominador imediato de n (o mais próximo, excluindo n mesmo).
    O dominador imediato é o que tem o maior conjunto de dominadores próprios,
    ou seja, o mais profundo na árvore de dominância.
    """
    candidates = dom.get(n, set()) - {n}
    if not candidates:
        return None
    return max(candidates, key=lambda d: len(dom.get(d, set())))


def build_dominance_tree(dom: dict) -> dict:
    """
    Constrói a árvore de dominância: {parent_id: [child_ids]}.
    A raiz é o nó cuja dom = {nó mesmo}.
    """
    tree: dict = {}
    for n in dom:
        idom = immediate_dominator(n, dom)
        if idom is not None:
            tree.setdefault(idom, []).append(n)
    return tree


# Tipos de aresta CFG usados para construir o grafo de fluxo
_CFG_EDGE_TYPES = frozenset({
    "func_entry", "seq", "branch_true", "branch_false",
    "loop_entry", "loop_exit", "call",
})

# Registra tipos de aresta no registry
try:
    _reg = get_registry()
    _reg.register_edge_type("dominance",      layer="dominance", weight=0.85)
    _reg.register_edge_type("post_dominance", layer="dominance", weight=0.75)
except Exception:
    pass


class DominancePass(ReaderPass):
    """
    Adiciona arestas de dominância e pós-dominância ao MoleculeGraph usando
    o algoritmo iterativo de Cooper et al. Requer que o passe 'flow' já tenha
    rodado (usa arestas CFG para construir o grafo de dominância).

    Apenas arestas idom → n são adicionadas (dominador imediato), não todos
    os dominadores — isso evita O(n²) arestas. Átomos fora do CFG herdam o
    dominador do seu ancestral CFG mais próximo via arestas enlace estruturais.
    Grafos com mais de 200 nós CFG são ignorados (Cooper et al. é O(n²) no
    pior caso — funções maiores que isso causam timeouts).
    """

    @property
    def pass_name(self) -> str:
        return "dominance"

    @property
    def pass_layer(self) -> str:
        return "dominance"

    def required_passes(self) -> list:
        return ["flow", "pdg"]

    def enrich(self, code_str: str, language: str,
               mol: MoleculeGraph) -> MoleculeGraph:
        # Remove arestas de dominância existentes (idempotente)
        mol.edges = [e for e in mol.edges
                     if e.edge_type not in ("dominance", "post_dominance")]

        flow_edges = mol.flow_edges()
        if not flow_edges:
            return mol

        atom_ids = {a.atom_id for a in mol.atoms}

        cfg_edges: list = []
        for e in flow_edges:
            if e.edge_type in _CFG_EDGE_TYPES:
                # Exclui loop_back para evitar ciclos que quebram a dominância
                if e.edge_type != "loop_back":
                    cfg_edges.append((e.source_id, e.target_id))

        if not cfg_edges:
            return mol

        # Nó de entrada: quem tem func_entry chegando, ou menor ID
        targets_with_entry = {tgt for src, tgt in cfg_edges
                              for e in flow_edges
                              if e.edge_type == "func_entry"
                              and e.source_id == src and e.target_id == tgt}
        # Fallback: nó sem predecessores no CFG
        all_targets = {tgt for _, tgt in cfg_edges}
        all_sources = {src for src, _ in cfg_edges}
        roots = all_sources - all_targets
        entry = (min(targets_with_entry) if targets_with_entry
                 else min(roots) if roots
                 else min(atom_ids))

        relevant_nodes = {n for pair in cfg_edges for n in pair} & atom_ids
        if len(relevant_nodes) < 2:
            return mol

        # Guarda de performance: Cooper et al. é O(n²) no pior caso.
        # Grafos Java com centenas de nós CFG causam timeouts (> 30s).
        # Limite conservador: 200 nós → ~40k operações de set.intersection.
        _MAX_CFG_NODES = 200
        if len(relevant_nodes) > _MAX_CFG_NODES:
            return mol

        dom = compute_dominators(entry, relevant_nodes, cfg_edges)
        dom_tree = build_dominance_tree(dom)

        new_edges: list = []
        for parent_id, children in dom_tree.items():
            for child_id in children:
                if parent_id != child_id:
                    new_edges.append(GraphEdge(
                        source_id = parent_id,
                        target_id = child_id,
                        edge_type = "dominance",
                        layer     = "dominance",
                        weight    = 0.85,
                    ))

        # Pós-dominância (grafo invertido)
        reversed_cfg = [(tgt, src) for src, tgt in cfg_edges]
        no_successors = all_sources - {src for src, _ in reversed_cfg}
        exit_node = (min(no_successors) if no_successors
                     else max(relevant_nodes))

        post_dom = compute_dominators(exit_node, relevant_nodes, reversed_cfg)
        post_dom_tree = build_dominance_tree(post_dom)

        for parent_id, children in post_dom_tree.items():
            for child_id in children:
                if parent_id != child_id:
                    new_edges.append(GraphEdge(
                        source_id = parent_id,
                        target_id = child_id,
                        edge_type = "post_dominance",
                        layer     = "dominance",
                        weight    = 0.75,
                    ))

        # Propaga dominância via contenção estrutural (enlace/enlace_transitive).
        # Átomos que não estão no CFG (ex: Assign dentro de um Expr com tree-sitter)
        # herdam o dominador do seu ancestral CFG mais próximo.
        struct = mol.structural_edges() + mol.transitive_edges()
        atom_ids = {a.atom_id for a in mol.atoms}
        cfg_node_ids = relevant_nodes

        # parent_cfg[atom_id] = o nó CFG mais próximo que o contém
        # Construído via enlace: se A (CFG) enlace B (não-CFG), B herda dom de A
        parent_cfg: dict = {}
        for e in struct:
            if (e.edge_type in ("enlace", "enlace_transitive")
                    and e.source_id in cfg_node_ids
                    and e.target_id in atom_ids
                    and e.target_id not in cfg_node_ids):
                if e.target_id not in parent_cfg:
                    parent_cfg[e.target_id] = e.source_id

        dominator_of: dict = {}
        for parent_id, children in dom_tree.items():
            for child_id in children:
                dominator_of[child_id] = parent_id

        propagated: list = []
        seen_pairs: set = {(e.source_id, e.target_id) for e in new_edges}
        for child_atom, parent_cfg_node in parent_cfg.items():
            dominator = dominator_of.get(parent_cfg_node)
            if dominator and dominator != child_atom:
                pair = (dominator, child_atom)
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    propagated.append(GraphEdge(
                        source_id = dominator,
                        target_id = child_atom,
                        edge_type = "dominance",
                        layer     = "dominance",
                        weight    = 0.75,
                    ))

        mol.edges.extend(new_edges + propagated)
        return mol


if __name__ == "__main__":
    import tempfile

    print(f"leitor_dominancia.py  v{__version__}")
    print("Arestas de dominância (ProGraML)\n")

    from leitor_molecular import LeitorMolecular

    cases = {
        "Linear O(n)": (
            "python",
            "def f(n):\n    for i in range(n):\n        x = i\n    return x",
        ),
        "Quadrático O(n²)": (
            "python",
            "def f(n):\n    for i in range(n):\n        for j in range(n):\n            x = i*j",
        ),
        "Com branch": (
            "python",
            "def f(n):\n    for i in range(n):\n        if i > 0:\n            x = i\n    return x",
        ),
    }

    with tempfile.TemporaryDirectory() as d:
        # Registra DominancePass ANTES de qualquer parse
        from leitor_molecular import build_default_orchestrator
        from biblioteca_atomica import BibliotecaAtomica
        from biblioteca_topologica import BibliotecaTopologica
        from biblioteca_fluxo import BibliotecaFluxo
        from biblioteca_molecular import BibliotecaMolecular
        import os

        def _p(name): return os.path.join(d, name)
        lib_a = BibliotecaAtomica(_p("biblioteca_atomica.json"))
        lib_t = BibliotecaTopologica(_p("biblioteca_topologica.json"))
        lib_f = BibliotecaFluxo(_p("biblioteca_fluxo.json"))
        lib_m = BibliotecaMolecular(_p("biblioteca_molecular.json"))

        from leitor_molecular import LeitorMolecular
        leitor = LeitorMolecular(d)
        leitor.orchestrator.register_pass(DominancePass(), after="pdg")
        print(f"Passes: {leitor.orchestrator.pass_names()}\n")

        print(f"{'Caso':<22} {'Dominance':>10} {'PostDom':>10} {'Flow':>8}")
        print("-" * 57)
        for label, (lang, code) in cases.items():
            mol = leitor.parse_molecule(code, lang, {"complexity": label})
            dom_e  = [e for e in mol.edges if e.edge_type == "dominance"]
            pdom_e = [e for e in mol.edges if e.edge_type == "post_dominance"]
            flow_e = mol.flow_edges()
            print(f"{label:<22} {len(dom_e):>10} {len(pdom_e):>10} {len(flow_e):>8}")

        # Demonstra: For domina Assign dentro do loop
        code = "def f(n):\n    for i in range(n):\n        x = i\n"
        mol = leitor.parse_molecule(code, "python")
        dom_edges = [e for e in mol.edges if e.edge_type == "dominance"]
        print(f"\nArestas dominância em 'for i: x=i':")
        for e in dom_edges:
            src_t = next((a.atom_type for a in mol.atoms if a.atom_id == e.source_id), "?")
            tgt_t = next((a.atom_type for a in mol.atoms if a.atom_id == e.target_id), "?")
            print(f"  [{e.source_id}]{src_t} domina [{e.target_id}]{tgt_t}")
