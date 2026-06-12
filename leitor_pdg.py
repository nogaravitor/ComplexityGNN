"""
Leitor PDG (Program Dependence Graph): extrai arestas de dependência de dados
entre definições e usos de variáveis.

Baseado em: Allamanis et al. 2018 "Learning to Represent Programs with Graphs"
e ProGraML (Cummins et al. 2020).

Tipos de aresta adicionados:
  data_dep   — var definida em nó A e usada em nó B (fluxo de dados)
  loop_dep   — variável de controle de loop (i em for i in range(n))

Funciona em paralelo com os outros leitores — usa a mesma ordem DFS
walk_named() para garantir IDs consistentes.
"""
__version__ = "1.5"

from collections import defaultdict
from leitor_base import LeitorBase, ParseNode


_LOOP_NODE_TYPES = frozenset({
    "For", "While", "AsyncFor",
    "ListComp", "SetComp", "DictComp", "GeneratorExp",
})


def extract_loop_depths(root: ParseNode) -> dict:
    """
    Retorna {id(ParseNode): loop_depth} para cada nó na árvore.
    loop_depth = número de loops contendo o nó (0 para código de nível top).
    """
    depths = {}

    def walk(node: ParseNode, depth: int):
        depths[id(node)] = depth
        is_loop = node.canonical_type in _LOOP_NODE_TYPES
        child_depth = depth + (1 if is_loop else 0)
        for child in node.children:
            walk(child, child_depth)

    walk(root, 0)
    return depths


def extract_data_dep_edges(atoms: list,
                            code_str: str,
                            language: str) -> list:
    """
    Extrai arestas de dependência de dados entre átomos.

    Para Python usa o AST nativo para rastrear Store (def) → Load (use) por
    variável, respeitando a ordem de linhas. Para outras linguagens usa
    heurística baseada em atom IDs com mesmo 'name' field, onde defs precedem
    usos na ordem de aparição. Retorna lista de dicts com chaves source, target,
    type e var.
    """
    if language == "python":
        return _extract_python_pdg(atoms, code_str)
    else:
        return _extract_heuristic_pdg(atoms)


def _extract_python_pdg(atoms: list, code_str: str) -> list:
    """PDG preciso via Python AST, mapeado por (lineno, col_offset)."""
    import ast as pyast

    try:
        tree = pyast.parse(code_str)
    except SyntaxError as e:
        print(f"[~] PDG: SyntaxError no AST Python, usando heurística ({e})")
        return _extract_heuristic_pdg(atoms)

    # Mapeia (lineno, col_offset) → atom_id para Name e arg nodes.
    # arg nodes são parâmetros de função (def f(n, arr): ...) — são defs implícitos.
    pos_to_atom: dict = {}
    for a in atoms:
        if a["type"] in ("Name", "arg"):
            lineno = a.get("properties", {}).get("lineno")
            col    = a.get("properties", {}).get("col_offset")
            if lineno is not None and col is not None:
                pos_to_atom[(lineno, col)] = a["id"]

    defs: dict = defaultdict(list)  # {var: [(lineno, col, atom_id)]}
    uses: dict = defaultdict(list)

    for node in pyast.walk(tree):
        if isinstance(node, pyast.Name):
            key = (node.lineno, node.col_offset)
            aid = pos_to_atom.get(key)
            if aid is None:
                continue
            if isinstance(node.ctx, pyast.Store):
                defs[node.id].append((node.lineno, node.col_offset, aid))
            elif isinstance(node.ctx, pyast.Load):
                uses[node.id].append((node.lineno, node.col_offset, aid))
        elif isinstance(node, pyast.arg):
            # Parâmetros de função são definições implícitas.
            # Ex: def f(n, arr) → n e arr são defs disponíveis no corpo.
            key = (node.lineno, node.col_offset)
            aid = pos_to_atom.get(key)
            if aid is None:
                continue
            defs[node.arg].append((node.lineno, node.col_offset, aid))

    edges = []
    seen_pairs: set = set()

    for var in set(defs) & set(uses):
        for def_line, def_col, def_id in defs[var]:
            for use_line, use_col, use_id in uses[var]:
                if use_line < def_line:
                    continue
                if use_line == def_line and use_col <= def_col:
                    continue
                pair = (def_id, use_id)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                edges.append({
                    "source": def_id,
                    "target": use_id,
                    "type":   "data_dep",
                    "var":    var,
                })

    return edges


def _extract_heuristic_pdg(atoms: list) -> list:
    """
    Heurística multi-linguagem: grafo estrela Def → Uses.

    A primeira ocorrência de cada nome é tratada como definição; as seguintes
    como usos. Isso evita criar arestas uso→uso, que são ruído topológico.
    Variáveis com mais de 15 usos recebem amostra determinística de 10 para
    evitar explosão de arestas em variáveis muito referenciadas (self, n, arr).

    Reconhece Name, Assign, AugAssign, arg (Python) e Identifier,
    VariableDeclarator, Parameter, FormalParameter e similares (Java/C#/C++).
    """
    # Tipos de átomo que portam um nome de variável (em qualquer linguagem)
    _VAR_TYPES = frozenset({
        # Python
        "Name", "Assign", "AugAssign", "arg",
        # Java / C# / C++
        "Identifier", "VariableDeclarator", "LocalVariableDeclaration",
        "Parameter", "FormalParameter", "VariableDeclaration",
        "FieldDeclaration", "FieldAccess",
    })
    # Propriedades que carregam o nome da variável
    _NAME_PROPS = ("id", "name", "arg", "value", "identifier", "declarator")

    by_name: dict = defaultdict(list)
    for a in atoms:
        if a["type"] not in _VAR_TYPES:
            continue
        props = a.get("properties", {})
        name = ""
        for prop in _NAME_PROPS:
            v = props.get(prop) or ""
            if isinstance(v, str) and len(v) > 1:
                name = v
                break
        # Fallback: texto do nó (atom_type genérico)
        if not name:
            name = props.get("text", "") or ""
        if name and len(name) > 1 and name.isidentifier():
            by_name[name].append(a["id"])

    edges = []
    for name, ids in by_name.items():
        if len(ids) < 2:
            continue
        def_id = ids[0]   # primeira aparição = definição
        uses = ids[1:]
        if len(uses) > 15:
            import random as _rnd
            uses = _rnd.Random(ids[0]).sample(uses, 10)
        for use_id in uses:
            edges.append({
                "source": def_id,
                "target": use_id,
                "type":   "data_dep",
                "var":    name,
            })
    return edges


def extract_atom_loop_depths(root: ParseNode, atoms: list) -> dict:
    """
    Retorna {atom_id: loop_depth} mapeando cada átomo à sua profundidade
    de aninhamento de loops. Usa walk_named() (mesma ordem que AtomicParser)
    para garantir que a posição DFS bate com o atom_id.
    """
    node_depths = extract_loop_depths(root)

    atom_loop_depths = {}
    counter = 0
    for node in root.walk_named():
        counter += 1
        atom_loop_depths[counter] = node_depths.get(id(node), 0)

    result = {}
    for atom in atoms:
        aid = atom["id"]
        result[aid] = atom_loop_depths.get(aid, 0)
    return result


class PDGParser:
    """
    Extrai arestas PDG e profundidades de loop por átomo.

    Retorna dict com 'data_dep_edges' (lista de arestas) e
    'atom_loop_depths' ({atom_id: depth}).
    """

    def __init__(self):
        self.base = LeitorBase()

    def parse_code(self, code_str: str, language: str,
                   atoms: list, parse_tree: ParseNode = None) -> dict:
        if parse_tree is None:
            parse_tree = self.base.parse(code_str, language)

        data_dep_edges = extract_data_dep_edges(atoms, code_str, language)
        atom_loop_depths = extract_atom_loop_depths(parse_tree, atoms)

        return {
            "data_dep_edges":   data_dep_edges,
            "atom_loop_depths": atom_loop_depths,
        }


if __name__ == "__main__":
    import sys, tempfile, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    print("=" * 60)
    print(f"leitor_pdg.py  v{__version__}")
    print("Program Dependence Graph — extração de dependências de dados")
    print("=" * 60)

    from leitor_base import LeitorBase
    from leitor_atomico import AtomicParser
    from biblioteca_atomica import BibliotecaAtomica

    lib  = BibliotecaAtomica()
    base = LeitorBase()

    casos = {
        "Linear simples": (
            "python",
            "def f(arr):\n    s = 0\n    for x in arr:\n        s += x\n    return s",
        ),
        "Quadrático": (
            "python",
            "def f(n):\n    for i in range(n):\n        for j in range(n):\n            pass",
        ),
        "Com dependência explícita": (
            "python",
            "def g(a, b):\n    c = a + b\n    d = c * 2\n    return d",
        ),
    }

    pdg = PDGParser()
    for nome, (lang, code) in casos.items():
        atoms = AtomicParser(lib).parse_code(code, lang)
        tree  = base.parse(code, lang)
        result = pdg.parse_code(code, lang, atoms, tree)
        n_deps = len(result["data_dep_edges"])
        depths = list(result["atom_loop_depths"].values())
        max_d  = max(depths) if depths else 0
        print(f"\n{nome}:")
        print(f"  Átomos: {len(atoms)}  |  data_dep edges: {n_deps}  |  max loop_depth: {max_d}")
        for e in result["data_dep_edges"][:4]:
            print(f"    [{e['source']}] → [{e['target']}]  var={e.get('var','?')}")
        if n_deps > 4:
            print(f"    ... (+{n_deps-4} mais)")
