"""
leitor_funcional.py — Passe de delimitação de moléculas por função.

Cada FunctionDef é registrada como uma molécula independente na biblioteca.
O grafo do arquivo inteiro continua existindo, mas agora cada função também
tem seu próprio mol_id, assinatura e votos de complexidade. Isso permite
reutilização de sub-estruturas comuns entre arquivos, composição de funções
conhecidas e votação de complexidade por função de forma independente.

Passes fornecidos:
  FunctionBoundaryPass  — adiciona mol_id por função ao mol.extra["function_mols"]
  FunctionMoleculePass  — versão pesada: re-parseia cada função individualmente

Como usar:
  # Leve: só registra assinaturas por função, sem re-parsear
  orchestrator.register_pass(FunctionBoundaryPass(lib_molecular), after="signature")

  # Pesado: re-parseia cada função como código independente
  orchestrator.register_pass(FunctionMoleculePass(leitor), after="signature")
"""
from __future__ import annotations
__version__ = "2.4"

import ast as _pyast
from typing import Optional

from reader_protocol import ReaderPass
from schema import MoleculeGraph, AtomNode, GraphEdge
from biblioteca_molecular import BibliotecaMolecular


# Tipos de nó que representam funções (top-level boundaries)
_FUNC_ATOM_TYPES = frozenset({
    "FunctionDef", "AsyncFunctionDef", "Lambda",
})


class FunctionBoundaryPass(ReaderPass):
    """
    Passe leve: percorre os átomos já existentes na molécula, identifica funções
    (FunctionDef, AsyncFunctionDef) e registra cada uma como molécula independente
    na BibliotecaMolecular. Não re-parseia nada — usa os dados já calculados.

    Popula mol.extra["function_mols"] com dicts contendo func_name, mol_id,
    signature, atom_ids e is_nested.
    """

    def __init__(self, lib_molecular: BibliotecaMolecular):
        self._lib = lib_molecular

    @property
    def pass_name(self) -> str: return "function_boundary"

    def required_passes(self) -> list: return ["atomic", "topological", "signature"]

    def enrich(self, code_str: str, language: str,
               mol: MoleculeGraph) -> MoleculeGraph:
        from reader_protocol import is_thread_cancelled
        if is_thread_cancelled():
            return mol
        func_mols = []
        label     = mol.complexity_label()
        language  = mol.metadata.get("language", language)

        enlace_children: dict = {}
        for e in mol.edges:
            if e.edge_type == "enlace" and e.layer == "structural":
                enlace_children.setdefault(e.source_id, []).append(e.target_id)

        atom_map = {a.atom_id: a for a in mol.atoms}

        def collect_subtree(root_id: int) -> list:
            """BFS: coleta todos os atom_ids contidos nesta função."""
            result = [root_id]
            queue  = [root_id]
            visited = {root_id}
            while queue:
                cur = queue.pop()
                for child_id in enlace_children.get(cur, []):
                    if child_id not in visited:
                        visited.add(child_id)
                        result.append(child_id)
                        queue.append(child_id)
            return result

        def subtree_signature(root_id: int) -> str:
            """
            Constrói assinatura minimal da sub-árvore de controle desta função,
            filtrando apenas os átomos estruturais do esqueleto (For, While, If, etc.)
            contidos como filhos diretos via enlace.
            """
            contained_ids = set(collect_subtree(root_id))
            contained_types = frozenset(
                atom_map[aid].atom_type
                for aid in contained_ids
                if aid in atom_map
            )
            _SKEL = frozenset({
                "FunctionDef","AsyncFunctionDef","Lambda","ClassDef",
                "For","While","If","Match","ListComp","SetComp",
                "DictComp","GeneratorExp","Try",
            })
            root_atom = atom_map.get(root_id)
            if not root_atom:
                return "FunctionDef"
            children_of_root = enlace_children.get(root_id, [])
            skel_children = sorted(set(
                atom_map[cid].atom_type
                for cid in children_of_root
                if cid in atom_map and atom_map[cid].atom_type in _SKEL
            ))
            if skel_children:
                return f"{root_atom.atom_type}({','.join(skel_children)})"
            return root_atom.atom_type

        top_level_funcs = set()
        nested_funcs    = set()

        for atom in mol.atoms:
            if atom.atom_type not in _FUNC_ATOM_TYPES:
                continue
            is_nested = False
            for candidate_id, children in enlace_children.items():
                if atom.atom_id in children:
                    parent_atom = atom_map.get(candidate_id)
                    if parent_atom and parent_atom.atom_type in _FUNC_ATOM_TYPES:
                        is_nested = True
                        break
            if is_nested:
                nested_funcs.add(atom.atom_id)
            else:
                top_level_funcs.add(atom.atom_id)

        all_func_ids = top_level_funcs | nested_funcs

        for func_id in sorted(all_func_ids):
            atom     = atom_map.get(func_id)
            if not atom:
                continue
            sub_ids  = collect_subtree(func_id)
            sig      = subtree_signature(func_id)
            # properties['name'] is set by _extract_props_from_parsenode
            # which now also extracts from named_fields['name'] for tree-sitter
            func_name = atom.properties.get("name", "") or atom.properties.get("id", "")

            mol_id = self._lib.register_molecule(
                sig, language, label,
                atoms = [atom_map[aid].to_dict() for aid in sub_ids if aid in atom_map],
                edges = [e.to_dict() for e in mol.edges
                         if e.source_id in sub_ids and e.target_id in sub_ids],
            )

            func_mols.append({
                "func_name":  func_name,
                "mol_id":     mol_id,
                "signature":  sig,
                "atom_ids":   sub_ids,
                "is_nested":  func_id in nested_funcs,
            })

        mol.extra["function_mols"] = func_mols
        return mol


class FunctionMoleculePass(ReaderPass):
    """
    Passe pesado (Python only): extrai o código-fonte de cada função e
    re-parseia como molécula independente usando ast.get_source_segment.
    Para outras linguagens delega a FunctionBoundaryPass.
    """

    def __init__(self, leitor_molecular):
        self._leitor = leitor_molecular
        # Cria orquestrador interno SEM este passe (evita recursão infinita)
        self._inner_orc = None

    def _get_inner_orc(self):
        """Cria orquestrador base (sem function_molecule) sob demanda."""
        if self._inner_orc is None:
            from leitor_molecular import build_default_orchestrator
            self._inner_orc = build_default_orchestrator(
                self._leitor.lib_atomic,
                self._leitor.lib_topo,
                self._leitor.lib_fluxo,
                self._leitor.lib_molecular,
            )
        return self._inner_orc

    @property
    def pass_name(self) -> str: return "function_molecule"

    def required_passes(self) -> list: return ["signature"]

    def enrich(self, code_str: str, language: str,
               mol: MoleculeGraph) -> MoleculeGraph:
        if language != "python":
            return FunctionBoundaryPass(
                self._leitor.lib_molecular
            ).enrich(code_str, language, mol)

        func_mols = []
        label     = mol.complexity_label()

        try:
            tree = _pyast.parse(code_str)
        except SyntaxError:
            mol.extra["function_mols"] = []
            return mol

        lines   = code_str.splitlines(keepends=True)
        inner   = self._get_inner_orc()

        for node in _pyast.walk(tree):
            if not isinstance(node, (_pyast.FunctionDef,
                                     _pyast.AsyncFunctionDef)):
                continue
            func_code = _extract_func_source(node, code_str, lines)
            if not func_code:
                continue
            try:
                sub_mol = inner.parse(
                    func_code, "python",
                    {"complexity": label, "source": "function_extract",
                     "func_name": node.name}
                )
                func_mols.append({
                    "func_name": node.name,
                    "mol_id":    sub_mol.molecule_id,
                    "signature": sub_mol.signature,
                    "is_nested": False,
                })
            except Exception:
                pass

        mol.extra["function_mols"] = func_mols
        return mol


def _extract_func_source(func_node: _pyast.AST, full_code: str,
                          lines: list) -> Optional[str]:
    """Extrai o código-fonte de uma função do código completo."""
    try:
        # Python 3.8+: ast.get_source_segment
        seg = _pyast.get_source_segment(full_code, func_node)
        if seg:
            return seg
    except Exception:
        pass

    # Fallback: usa lineno/end_lineno
    try:
        start = getattr(func_node, "lineno", 1) - 1
        end   = getattr(func_node, "end_lineno", start + 1)
        return "".join(lines[start:end])
    except Exception:
        return None


def add_function_passes(orchestrator, leitor_molecular,
                         mode: str = "light") -> None:
    """
    Adiciona passes de função ao orquestrador existente.

    mode="light"  → FunctionBoundaryPass + FunctionSplitterPass
    mode="heavy"  → FunctionMoleculePass + FunctionSplitterPass
    mode="split"  → Só FunctionSplitterPass (mais rápido, sem re-parsear nada)

    FunctionSplitterPass é sempre adicionado — é ele que faz cada função
    virar um exemplo de treino independente.
    """
    lib_mol = leitor_molecular.lib_molecular

    if mode == "heavy":
        orchestrator.register_pass(FunctionMoleculePass(leitor_molecular),
                                   after="signature")
    elif mode == "light":
        orchestrator.register_pass(FunctionBoundaryPass(lib_mol),
                                   after="signature")

    # FunctionSplitterPass sempre ao final — depende de todos os outros
    if "function_splitter" not in orchestrator.pass_names():
        orchestrator.register_pass(FunctionSplitterPass(lib_mol),
                                   after="community")


class FunctionSplitterPass(ReaderPass):
    """
    Divide o MoleculeGraph em sub-grafos por função, sem re-parsear o código.
    Cada função top-level vira um exemplo de treino independente, armazenado
    em mol.extra["function_index"] como lista de índices compactos — NÃO
    serializa atoms/edges do sub-grafo para evitar duplicação de volume.

    Um arquivo com bubble_sort O(n²) e linear_search O(n) produz dois exemplos
    distintos; sem este passe, a GNN treina em grafo mesclado cuja label O(n²)
    contamina linear_search. Se nenhuma função é encontrada (script sem def),
    usa o grafo do arquivo inteiro como único exemplo.

    Algoritmo:
      1. Identifica FunctionDef atoms filhos diretos de Module via arestas enlace.
      2. Coleta sub-árvore de cada função via BFS nas arestas enlace.
      3. Calcula max_loop_depth e has_recursion localmente.
      4. Registra a função como molécula independente na biblioteca.
      5. A função "primária" é a de maior max_loop_depth (desempate: n_atoms).
    """

    def __init__(self, lib_molecular: BibliotecaMolecular):
        self._lib = lib_molecular

    @property
    def pass_name(self) -> str: return "function_splitter"

    def required_passes(self) -> list:
        return ["atomic", "topological", "flow", "pdg", "signature"]

    def enrich(self, code_str: str, language: str,
               mol: MoleculeGraph) -> MoleculeGraph:
        from reader_protocol import is_thread_cancelled
        if is_thread_cancelled():
            return mol
        label    = mol.complexity_label()
        language = mol.metadata.get("language", language)

        atom_map     = {a.atom_id: a for a in mol.atoms}
        enlace_out   = {}
        for e in mol.edges:
            if e.edge_type == "enlace" and e.layer == "structural":
                enlace_out.setdefault(e.source_id, []).append(e.target_id)

        # Module = átomo sem pai enlace
        all_targets = {e.target_id for e in mol.edges
                       if e.edge_type == "enlace" and e.layer == "structural"}
        module_ids  = [a.atom_id for a in mol.atoms
                       if a.atom_type == "Module"
                       or (a.atom_id not in all_targets
                           and a.atom_type in _FUNC_ATOM_TYPES)]

        top_func_ids = []
        for mid in module_ids:
            for child_id in enlace_out.get(mid, []):
                child = atom_map.get(child_id)
                if child and child.atom_type in _FUNC_ATOM_TYPES:
                    top_func_ids.append(child_id)

        # Se não achou via Module, pega todas as funções que não têm pai-função
        if not top_func_ids:
            func_ids  = [a.atom_id for a in mol.atoms
                         if a.atom_type in _FUNC_ATOM_TYPES]
            func_set  = set(func_ids)
            nested    = set()
            for fid in func_ids:
                for child_id in _bfs_subtree(fid, enlace_out):
                    if child_id != fid and child_id in func_set:
                        nested.add(child_id)
            top_func_ids = [fid for fid in func_ids if fid not in nested]

        function_index = []

        for func_id in top_func_ids:
            subtree_ids = set(_bfs_subtree(func_id, enlace_out))
            sub_atoms   = [atom_map[aid] for aid in sorted(subtree_ids)
                           if aid in atom_map]
            if not sub_atoms:
                continue

            local_max_depth = max((a.loop_depth for a in sub_atoms), default=0)
            local_recursion = any(
                e.edge_type == "call" and e.source_id in subtree_ids
                and e.target_id in subtree_ids
                for e in mol.edges
                if e.layer == "flow"
            )

            func_atom = atom_map.get(func_id)
            func_name = func_atom.properties.get("name", "") if func_atom else ""
            func_sig  = _subtree_sig(func_id, enlace_out, atom_map)

            sub_atoms_dict   = [a.to_dict() for a in sub_atoms]
            sub_edges_for_lib = [e.to_dict() for e in mol.edges
                                 if e.source_id in subtree_ids
                                 and e.target_id in subtree_ids
                                 and e.layer in ("structural", "flow")]
            func_mol_id = self._lib.register_molecule(
                func_sig, language, label,
                atoms = sub_atoms_dict,
                edges = sub_edges_for_lib,
            )

            func_sub_ids = []
            rec = self._lib.get_molecule(func_mol_id)
            if rec:
                func_sub_ids = rec.get("sub_molecule_ids", [])

            # Índice compacto — NÃO serializa atoms nem edges do sub-grafo.
            # mol_to_data_list reconstrói filtrando o mol pai por atom_ids.
            fi = {
                "atom_ids":         sorted(subtree_ids),
                "func_name":        func_name,
                "molecule_id":      func_mol_id,
                "signature":        func_sig,
                "sub_molecule_ids": func_sub_ids,
                "max_loop_depth":   local_max_depth,
                "has_recursion":    local_recursion,
                "complexity_hint":  self._lib.get_complexity_hint(func_mol_id),
                "is_secondary":     False,
                "n_atoms":          len(sub_atoms),
            }
            function_index.append(fi)

        # Fallback: sem funções → arquivo inteiro é o único exemplo
        if not function_index:
            function_index = [{
                "atom_ids":         [a.atom_id for a in mol.atoms],
                "func_name":        "",
                "molecule_id":      mol.molecule_id or "",
                "signature":        mol.extra.get("signature", ""),
                "sub_molecule_ids": [],
                "max_loop_depth":   mol.extra.get("max_loop_depth", 0),
                "has_recursion":    mol.extra.get("has_recursion", False),
                "complexity_hint":  mol.complexity_label(),
                "is_secondary":     False,
                "n_atoms":          len(mol.atoms),
            }]
        else:
            # Função primária: maior max_loop_depth; em empate, maior n_atoms
            primary_idx = max(
                range(len(function_index)),
                key=lambda i: (
                    function_index[i].get("max_loop_depth", 0),
                    function_index[i].get("n_atoms", 0),
                ),
            )
            for i, fi in enumerate(function_index):
                fi["is_secondary"] = (i != primary_idx)

        mol.extra["function_index"] = function_index
        return mol


def _bfs_subtree(root_id: int, enlace_out: dict) -> list:
    """BFS sobre arestas enlace a partir de root_id. Retorna lista de ids."""
    visited = [root_id]
    queue   = [root_id]
    seen    = {root_id}
    while queue:
        cur = queue.pop(0)
        for child in enlace_out.get(cur, []):
            if child not in seen:
                seen.add(child)
                visited.append(child)
                queue.append(child)
    return visited


_SKEL_TYPES = frozenset({
    "FunctionDef","AsyncFunctionDef","Lambda","ClassDef",
    "For","While","If","Match","ListComp","SetComp",
    "DictComp","GeneratorExp","Try",
})


def _subtree_sig(root_id: int, enlace_out: dict, atom_map: dict) -> str:
    """
    Constrói assinatura canônica da sub-árvore de controle a partir de root_id.
    Module é transparente — nunca aparece como raiz.
    """
    root = atom_map.get(root_id)
    if not root:
        return "FunctionDef"

    def _sig(aid: int, depth: int = 0) -> str | None:
        if depth > 8:
            return None
        atom = atom_map.get(aid)
        if not atom:
            return None
        atype    = atom.atom_type
        is_skel  = atype in _SKEL_TYPES
        children = enlace_out.get(aid, [])
        child_sigs = sorted(set(
            s for cid in children
            for s in [_sig(cid, depth + 1)]
            if s
        ))
        if atype == "Module":
            # Transparente: retorna conteúdo diretamente
            if not child_sigs:
                return None
            return child_sigs[0] if len(child_sigs) == 1 else ",".join(child_sigs)
        if is_skel:
            if child_sigs:
                return f"{atype}({','.join(child_sigs)})"
            return atype
        else:
            return ",".join(child_sigs) if child_sigs else None

    sig = _sig(root_id) or root.atom_type
    if sig.startswith("Module(") and sig.endswith(")"):
        sig = sig[7:-1]
    elif sig == "Module":
        sig = "Script"
    return sig


if __name__ == "__main__":
    import tempfile, sys
    sys.path.insert(0, ".")
    from leitor_molecular import LeitorMolecular

    code_pairs = [
        (
            "O(n^2)",
            """
def bubble_sort(arr):
    n = len(arr)
    for i in range(n):
        for j in range(n - 1):
            if arr[j] > arr[j + 1]:
                arr[j], arr[j + 1] = arr[j + 1], arr[j]

def linear_search(arr, t):
    for x in arr:
        if x == t:
            return True
    return False
""",
        ),
        (
            "O(2^n)",
            """
def backtrack(n):
    if n == 0:
        return
    backtrack(n - 1)
    backtrack(n - 1)
""",
        ),
    ]

    with tempfile.TemporaryDirectory() as d:
        leitor = LeitorMolecular(d)

        add_function_passes(leitor.orchestrator, leitor, mode="light")
        print(leitor.orchestrator.summary())
        print()

        for complexity, code in code_pairs:
            mol = leitor.parse_molecule(code, "python", {"complexity": complexity})
            func_mols = mol.extra.get("function_mols", [])
            print(f"Arquivo: complexity={complexity}")
            print(f"  Assinatura global: {mol.signature}")
            print(f"  Funções detectadas: {len(func_mols)}")
            for fm in func_mols:
                flag = "(nested)" if fm.get("is_nested") else ""
                print(f"    {fm['func_name']}{flag}: {fm['signature']} → id={fm['mol_id'][:8]}")
            print()

        lib = leitor.lib_molecular
        print(f"Total de moléculas na biblioteca: {len(lib.molecules)}")
        shared = {
            mid: rec for mid, rec in lib.molecules.items()
            if rec.get("seen_count", 0) > 1 and not rec.get("is_community_mol")
        }
        print(f"Moléculas vistas mais de uma vez: {len(shared)}")
        for mid, rec in list(shared.items())[:5]:
            print(f"  {rec['signature']:<50} seen={rec['seen_count']}")
