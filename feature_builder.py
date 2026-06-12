"""
feature_builder.py — Construtor dinâmico de vetores de feature para a GNN.

Todas as dimensões são calculadas a partir do EdgeTypeRegistry e da configuração,
sem hardcode. Se um novo tipo de aresta é registrado, o vetor cresce automaticamente.
Também faz parsing de complexidades compostas como O(N*W).
"""
from __future__ import annotations
__version__ = "2.2"

import re
from dataclasses import dataclass, field
from typing import Optional

from edge_registry import EdgeTypeRegistry, get_registry
from schema import AtomNode, GraphEdge, MoleculeGraph


# Parser de complexidade composta

COMPLEXITY_LABEL_MAP = {
    "constant": 0, "logarithmic": 1, "log": 1,
    "linear": 2, "linearithmic": 3, "nlogn": 3,
    "quadratic": 4, "cubic": 5, "exponential": 6, "factorial": 7,
    "o(1)": 0, "o(logn)": 1, "o(log n)": 1, "o(log(n))": 1,
    "o(n)": 2, "o(nlogn)": 3, "o(n log n)": 3,
    "o(n*logn)": 3, "o(n*log n)": 3, "o(n*log(n))": 3,
    "o(nlog(n))": 3, "o(n log(n))": 3,
    "o(n^2)": 4, "o(n2)": 4, "o(n^3)": 5, "o(n3)": 5,
    "o(2^n)": 6, "o(n!)": 7,
    "o1": 0, "ologn": 1, "on": 2, "onlogn": 3,
    "on2": 4, "on3": 5, "o2n": 6, "onf": 7,
}

NUM_CLASSES = 8


@dataclass
class ComplexityComponents:
    """
    Resultado do parsing de uma complexidade, incluindo compostas.

    Exemplo: "O(N * W)" → primary_class=-1 (bilinear, excluído do treino),
    components=[("O(N)", 2), ("O(W)", 2)], relation="product", confidence=0.0.
    """
    primary_class: int           # classe int 0-7 para treino
    raw:           str           # string original
    is_composite:  bool = False
    components:    list = field(default_factory=list)  # list[(label, class)]
    relation:      str  = "single"   # single | product | sum | unknown
    confidence:    float = 1.0       # 1.0 = certeza, 0.5 = estimativa

    def label(self) -> str:
        names = {0:"O(1)", 1:"O(log n)", 2:"O(n)", 3:"O(n log n)",
                 4:"O(n²)", 5:"O(n³)", 6:"O(2ⁿ)", 7:"O(n!)"}
        return names.get(self.primary_class, "?")


def normalize_label(raw: str) -> int:
    """Normaliza rótulo simples para int 0-7. Retorna -1 se desconhecido."""
    if raw is None:
        return -1
    key = re.sub(r"\s+", "", raw.lower().strip())
    if key in COMPLEXITY_LABEL_MAP:
        return COMPLEXITY_LABEL_MAP[key]
    key2 = re.sub(r"[()\s]", "", key)
    if key2 in COMPLEXITY_LABEL_MAP:
        return COMPLEXITY_LABEL_MAP[key2]
    def _clean(s): return re.sub(r"[^a-z0-9!^*]", "", s)
    kc = _clean(key)
    for pattern, label in sorted(COMPLEXITY_LABEL_MAP.items(), key=lambda x: -len(x[0])):
        if _clean(pattern) == kc:
            return label
    return -1


def parse_complexity(raw: str) -> ComplexityComponents:
    """
    Parseia uma expressão de complexidade, incluindo compostas.

    Regra fundamental para produtos:
      O(n * n) = O(n²) → class 4 (mesma variável)
      O(n * w)          → class -1 (bilinear — variáveis distintas, excluído do treino)

    Produtos com variáveis distintas retornam primary_class=-1 propositalmente:
    o label único seria enganoso pois depende dos valores relativos de N e W.
    Os sub-moléculas (loop sobre N, loop sobre W) recebem votos individuais.
    """
    if not raw:
        return ComplexityComponents(primary_class=-1, raw=raw)

    # Tenta direto
    direct = normalize_label(raw)
    if direct >= 0:
        return ComplexityComponents(primary_class=direct, raw=raw)

    clean = re.sub(r"\s+", "", raw.lower())

    # Produto: O(A*B) ou O(A×B)
    prod_match = re.search(r"o\(([^*)]+)[*×]([^*)]+)\)", clean)
    if prod_match:
        a_raw = prod_match.group(1).strip()
        b_raw = prod_match.group(2).strip()
        a_str = "O(" + a_raw + ")"
        b_str = "O(" + b_raw + ")"
        ca = normalize_label(a_str)
        cb = normalize_label(b_str)
        if ca < 0: ca = 2   # variável desconhecida → assume linear
        if cb < 0: cb = 2

        # Verifica se são a mesma variável (ex: n*n → quadrático)
        a_var = re.sub(r"[^a-z]", "", a_raw.lower())
        b_var = re.sub(r"[^a-z]", "", b_raw.lower())
        same_var = (a_var == b_var and len(a_var) > 0)

        if same_var:
            primary = min(ca + cb, 5)
            confidence = 0.95
        else:
            # O(N*W): bilinear — não é O(n²), depende dos valores relativos.
            primary = -1
            confidence = 0.0

        return ComplexityComponents(
            primary_class=primary, raw=raw, is_composite=True,
            components=[(a_str, ca), (b_str, cb)], relation="product",
            confidence=confidence,
        )

    # Soma: O(A+B) ou O(A-B) — dominada pelo maior termo
    sum_match = re.search(r"o\(([^)+\-]+)[+\-]([^)]+)\)", clean)
    if sum_match:
        a_str = "O(" + sum_match.group(1).strip() + ")"
        b_str = "O(" + sum_match.group(2).strip() + ")"
        ca = normalize_label(a_str)
        cb = normalize_label(b_str)
        if ca < 0: ca = 2
        if cb < 0: cb = 2
        primary = max(ca, cb)
        return ComplexityComponents(
            primary_class=primary, raw=raw, is_composite=True,
            components=[(a_str, ca), (b_str, cb)], relation="sum",
            confidence=0.8,
        )

    # Fallback: * genérico sem match → composto desconhecido (-1).
    # Não presume quadrático pois pode ser bilinear (N*W) ou outra coisa.
    if "*" in clean or "×" in clean:
        return ComplexityComponents(primary_class=-1, raw=raw,
                                    is_composite=True, relation="product",
                                    confidence=0.0)
    if "+" in clean or "-" in clean:
        # Soma: conservador — linear é o caso mais seguro
        return ComplexityComponents(primary_class=2, raw=raw,
                                    is_composite=True, relation="sum",
                                    confidence=0.5)

    return ComplexityComponents(primary_class=-1, raw=raw)


# Categorias de átomos

ATOM_CATEGORIES = {
    "If":"CONTROL","For":"CONTROL","While":"CONTROL","AsyncFor":"CONTROL",
    "With":"CONTROL","AsyncWith":"CONTROL","Try":"CONTROL",
    "ExceptHandler":"CONTROL","Break":"CONTROL","Continue":"CONTROL",
    "Return":"CONTROL","Raise":"CONTROL","Assert":"CONTROL",
    "Match":"CONTROL","match_case":"CONTROL","IfExp":"CONTROL",
    "Module":"STRUCTURAL","FunctionDef":"STRUCTURAL",
    "AsyncFunctionDef":"STRUCTURAL","ClassDef":"STRUCTURAL",
    "Lambda":"STRUCTURAL","arguments":"STRUCTURAL","arg":"STRUCTURAL",
    "Assign":"DATA_FLOW","AugAssign":"DATA_FLOW","AnnAssign":"DATA_FLOW",
    "Delete":"DATA_FLOW","Global":"DATA_FLOW","Nonlocal":"DATA_FLOW",
    "Call":"OPERATION","BinOp":"OPERATION","UnaryOp":"OPERATION",
    "BoolOp":"OPERATION","Compare":"OPERATION",
    "List":"LITERAL","Tuple":"LITERAL","Dict":"LITERAL",
    "Set":"LITERAL","Constant":"LITERAL",
    "Name":"ACCESS","Attribute":"ACCESS","Subscript":"ACCESS","Slice":"ACCESS",
    "ListComp":"COMPREHENSION","SetComp":"COMPREHENSION",
    "DictComp":"COMPREHENSION","GeneratorExp":"COMPREHENSION",
    "comprehension":"COMPREHENSION",
    "Import":"IMPORT","ImportFrom":"IMPORT",
    "Expr":"STATEMENT","Pass":"STATEMENT",
    "Add":"OPERATOR","Sub":"OPERATOR","Mult":"OPERATOR","Div":"OPERATOR",
    "FloorDiv":"OPERATOR","Mod":"OPERATOR","Pow":"OPERATOR",
    "Eq":"COMPARATOR","NotEq":"COMPARATOR","Lt":"COMPARATOR",
    "LtE":"COMPARATOR","Gt":"COMPARATOR","GtE":"COMPARATOR",
    "And":"LOGICAL","Or":"LOGICAL",
    "Load":"CTX","Store":"CTX","Del":"CTX",
}

CATEGORY_LIST = [
    "ACCESS","COMPARATOR","COMPREHENSION","CONTROL","CTX","DATA_FLOW",
    "IMPORT","LITERAL","LOGICAL","OPERATION","OPERATOR","STATEMENT",
    "STRUCTURAL","UNKNOWN",
]
CATEGORY_INDEX = {cat: i for i, cat in enumerate(CATEGORY_LIST)}
NUM_CATEGORIES = len(CATEGORY_LIST)

LOOP_TYPES     = frozenset({"For","While","AsyncFor"})
BRANCH_TYPES   = frozenset({"If","Match","IfExp"})
FUNCTION_TYPES = frozenset({"FunctionDef","AsyncFunctionDef","Lambda"})
CALL_TYPES     = frozenset({"Call"})
COMPLEXITY_RELEVANT_CATEGORIES = frozenset({
    "CONTROL", "STRUCTURAL", "COMPREHENSION", "OPERATION"
})


def get_category(atom_type: str) -> str:
    return ATOM_CATEGORIES.get(atom_type, "UNKNOWN")


def is_complexity_relevant(atom_type: str) -> bool:
    return get_category(atom_type) in COMPLEXITY_RELEVANT_CATEGORIES


# Feature builder de nó

@dataclass
class NodeFeatureConfig:
    """Configura quais features incluir no vetor de nó. Defaults = modelo completo."""
    use_category:          bool = True   # one-hot categoria (14 dims)
    use_structural_flags:  bool = True   # is_loop, is_branch, is_func, is_call (4)
    use_lineno:            bool = True   # posição normalizada (1)
    use_complexity_rel:    bool = True   # complexity_relevant bool (1)
    use_soft_complexity:   bool = True   # distribuição empírica (8)
    use_loop_depth:        bool = True   # profundidade de loop (1)
    # future: adicionar qualquer flag aqui sem quebrar nada

    @property
    def dim(self) -> int:
        d = 0
        if self.use_category:         d += NUM_CATEGORIES  # 14
        if self.use_structural_flags: d += 4
        if self.use_lineno:           d += 1
        if self.use_complexity_rel:   d += 1
        if self.use_soft_complexity:  d += NUM_CLASSES     # 8
        if self.use_loop_depth:       d += 1
        return max(d, 1)


def build_node_features(atom: AtomNode, max_lineno: int,
                        config: NodeFeatureConfig = None) -> list:
    """Constrói vetor de feature para um nó. config=None usa NodeFeatureConfig() default."""
    if config is None:
        config = NodeFeatureConfig()

    atype  = atom.atom_type
    cat    = atom.category
    lineno = atom.properties.get("lineno") or 0
    feat: list = []

    if config.use_category:
        onehot = [0.0] * NUM_CATEGORIES
        onehot[CATEGORY_INDEX.get(cat, CATEGORY_INDEX["UNKNOWN"])] = 1.0
        feat.extend(onehot)

    if config.use_structural_flags:
        feat.extend([
            1.0 if atype in LOOP_TYPES     else 0.0,
            1.0 if atype in BRANCH_TYPES   else 0.0,
            1.0 if atype in FUNCTION_TYPES else 0.0,
            1.0 if atype in CALL_TYPES     else 0.0,
        ])

    if config.use_lineno:
        feat.append(float(lineno) / max(max_lineno, 1))

    if config.use_complexity_rel:
        feat.append(1.0 if atom.complexity_relevant else 0.0)

    if config.use_soft_complexity:
        soft = atom.soft_complexity
        if soft and len(soft) == NUM_CLASSES:
            feat.extend(soft)
        else:
            feat.extend([1.0 / NUM_CLASSES] * NUM_CLASSES)

    if config.use_loop_depth:
        feat.append(float(atom.loop_depth) / 6.0)

    return feat if feat else [0.0]


# Feature builder de aresta — lê do registry, sem hardcode

def build_edge_features(edge: GraphEdge,
                        registry: EdgeTypeRegistry = None,
                        include_layers: list = None) -> list:
    """Constrói vetor one-hot para uma aresta. Dimensão = registry.edge_dim(include_layers)."""
    if registry is None:
        registry = get_registry()
    return registry.edge_feature_vector(edge.edge_type, include_layers)


# Standalone

if __name__ == "__main__":
    print("=== Teste de parse_complexity ===")
    tests = [
        "O(n)", "O(N * W)", "O(n + z - 1)", "O(n * m)",
        "linear", "quadratic", "O(n log n)", "O(2^n)", "O(n!)",
        "O(N*W)", "O(V+E)", "unknown_label",
    ]
    for raw in tests:
        c = parse_complexity(raw)
        print(f"  {raw:<22} → class={c.primary_class} ({c.label()}) "
              f"composite={c.is_composite} rel={c.relation} conf={c.confidence:.1f}")

    print("\n=== NodeFeatureConfig ===")
    cfg_full = NodeFeatureConfig()
    cfg_min  = NodeFeatureConfig(use_soft_complexity=False, use_loop_depth=False,
                                  use_lineno=False, use_complexity_rel=False,
                                  use_structural_flags=False)
    print(f"  Full config dim: {cfg_full.dim}")
    print(f"  Min config dim:  {cfg_min.dim}")
