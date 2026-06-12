"""
edge_registry.py — Registro auto-construtivo de tipos de aresta e átomo.

Nenhum módulo importa listas hardcoded de tipos: todo tipo de aresta ou átomo
é registrado aqui na primeira vez que aparece, persistido em disco e recarregado
automaticamente. O conversor e a rede consultam o registro para saber dimensões
de features, sem nenhuma dimensão hardcoded.

Arquitetura:
  EdgeTypeRegistry
    ├── edge_types: {type_str → EdgeTypeMeta}
    ├── atom_types: {type_str → AtomTypeMeta}
    └── layer_types: {layer_str → LayerMeta}

  Cada meta contém:
    index        : posição no vetor one-hot (atribuída em ordem de descoberta)
    weight       : peso default para modularidade
    layer        : camada semântica
    description  : texto livre
    seen_count   : quantas vezes foi visto
"""
from __future__ import annotations
__version__ = "2.0"

import json
import os
from dataclasses import dataclass, field, asdict
from threading import Lock
from typing import Optional


@dataclass
class EdgeTypeMeta:
    name:        str
    index:       int            # posição no vetor one-hot
    layer:       str = "flow"   # structural | flow | pdg | transitive
    weight:      float = 0.5    # peso default para modularidade
    description: str = ""
    seen_count:  int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "EdgeTypeMeta":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


@dataclass
class AtomTypeMeta:
    name:        str
    index:       int            # posição no vetor one-hot de tipo (se usado)
    category:    str = "UNKNOWN"
    complexity_relevant: bool = False
    seen_count:  int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "AtomTypeMeta":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


# Pesos e camadas inferidos por prefixo de nome — heurística inicial até dados reais
_DEFAULT_WEIGHTS: dict = {
    "enlace":           1.0,
    "enlace_transitive":0.6,
    "sequencia":        0.3,
    "loop_entry":       1.0,
    "loop_back":        1.0,
    "loop_exit":        0.4,
    "func_entry":       0.9,
    "branch_true":      0.7,
    "branch_false":     0.7,
    "call":             0.8,
    "seq":              0.3,
    "exception":        0.5,
    "data_dep":         0.8,
}

_LAYER_BY_PREFIX: list = [
    ("enlace",    "structural"),
    ("sequencia", "structural"),
    ("loop",      "flow"),
    ("branch",    "flow"),
    ("func",      "flow"),
    ("call",      "flow"),
    ("seq",       "flow"),
    ("exception", "flow"),
    ("data",      "pdg"),
    ("dom",       "pdg"),       # dominância (future)
    ("post_dom",  "pdg"),       # pós-dominância (future)
]


def _infer_layer(name: str) -> str:
    for prefix, layer in _LAYER_BY_PREFIX:
        if name.startswith(prefix):
            return layer
    if "transitive" in name:
        return "transitive"
    return "flow"


class EdgeTypeRegistry:
    """
    Registro único e persistido de todos os tipos de aresta e átomo vistos.

    Novos tipos são registrados automaticamente na primeira ocorrência; o índice
    one-hot é atribuído em ordem de descoberta. Thread-safe via Lock interno.

    Exemplo:
        reg = EdgeTypeRegistry("gnn/bibliotecas/registry.json")
        idx = reg.get_edge_index("loop_entry")    # auto-registra se novo
        dim = reg.num_edge_types()
        w   = reg.edge_weight("enlace")
    """

    def __init__(self, path: Optional[str] = None):
        self._path   = path
        self._lock   = Lock()
        self._edge_types: dict = {}  # name → EdgeTypeMeta
        self._atom_types: dict = {}  # name → AtomTypeMeta
        self._dirty  = False
        self._load()

    def _load(self):
        if not self._path or not os.path.exists(self._path):
            return
        try:
            with open(self._path, "r", encoding="utf-8") as f:
                text = f.read().strip()
            if not text:
                return   # arquivo vazio — primeira execução
            raw = json.loads(text)
            for name, d in raw.get("edge_types", {}).items():
                self._edge_types[name] = EdgeTypeMeta.from_dict(d)
            for name, d in raw.get("atom_types", {}).items():
                self._atom_types[name] = AtomTypeMeta.from_dict(d)
        except (json.JSONDecodeError, OSError) as e:
            pass   # arquivo corrompido ou inexistente — começa do zero
        except Exception as e:
            print(f"[EdgeTypeRegistry] Aviso ao carregar {self._path}: {e}")

    def save(self, force: bool = False):
        if not self._path or (not self._dirty and not force):
            return
        os.makedirs(os.path.dirname(os.path.abspath(self._path)), exist_ok=True)
        with open(self._path, "w", encoding="utf-8") as f:
            json.dump({
                "edge_types": {n: m.to_dict() for n, m in self._edge_types.items()},
                "atom_types": {n: m.to_dict() for n, m in self._atom_types.items()},
            }, f, indent=2, ensure_ascii=False)
        self._dirty = False

    def register_edge_type(self, name: str, layer: str = None,
                           weight: float = None) -> EdgeTypeMeta:
        """
        Registra um tipo de aresta se ainda não existe. Thread-safe.
        Retorna o meta (existente ou recém-criado).
        """
        with self._lock:
            if name in self._edge_types:
                self._edge_types[name].seen_count += 1
                return self._edge_types[name]
            idx    = len(self._edge_types)
            layer  = layer  or _infer_layer(name)
            weight = weight or _DEFAULT_WEIGHTS.get(name, 0.5)
            meta   = EdgeTypeMeta(name=name, index=idx, layer=layer, weight=weight)
            self._edge_types[name] = meta
            self._dirty = True
            self.save()
            return meta

    def get_edge_meta(self, name: str) -> Optional[EdgeTypeMeta]:
        return self._edge_types.get(name)

    def get_edge_index(self, name: str) -> int:
        """Auto-registra se novo. Retorna índice no vetor one-hot."""
        return self.register_edge_type(name).index

    def edge_weight(self, name: str) -> float:
        meta = self._edge_types.get(name)
        return meta.weight if meta else 0.3

    def num_edge_types(self) -> int:
        return len(self._edge_types)

    def edge_one_hot(self, name: str) -> list:
        """Vetor one-hot para um tipo de aresta. Dimensão = num_edge_types."""
        n    = self.num_edge_types()
        feat = [0.0] * n
        idx  = self.get_edge_index(name)
        if 0 <= idx < n:
            feat[idx] = 1.0
        return feat

    def edge_types_ordered(self) -> list:
        """Lista de nomes ordenados por índice."""
        return [m.name for m in sorted(self._edge_types.values(), key=lambda m: m.index)]

    def edges_by_layer(self, layer: str) -> list:
        """Nomes de tipos pertencentes a uma camada."""
        return [n for n, m in self._edge_types.items() if m.layer == layer]

    def register_atom_type(self, name: str, category: str = "UNKNOWN",
                           complexity_relevant: bool = None) -> AtomTypeMeta:
        """Registra um tipo de átomo se ainda não existe."""
        with self._lock:
            if name in self._atom_types:
                self._atom_types[name].seen_count += 1
                return self._atom_types[name]
            idx = len(self._atom_types)
            # complexity_relevant heurístico: tipos de controle são relevantes
            if complexity_relevant is None:
                complexity_relevant = category in (
                    "CONTROL", "STRUCTURAL", "COMPREHENSION"
                )
            meta = AtomTypeMeta(name=name, index=idx, category=category,
                                complexity_relevant=complexity_relevant)
            self._atom_types[name] = meta
            self._dirty = True
            self.save()
            return meta

    def get_atom_meta(self, name: str) -> Optional[AtomTypeMeta]:
        return self._atom_types.get(name)

    def num_atom_types(self) -> int:
        return len(self._atom_types)

    def edge_feature_vector(self, edge_type: str,
                             include_layers: list = None) -> list:
        """
        Vetor de feature para uma aresta. Dimensão igual ao número de tipos
        registrados nas camadas selecionadas (None = todas as camadas).
        """
        if include_layers is None:
            types = self.edge_types_ordered()
        else:
            types = [n for n, m in sorted(self._edge_types.items(),
                                           key=lambda x: x[1].index)
                     if m.layer in include_layers]
        feat = [0.0] * len(types)
        if edge_type in types:
            feat[types.index(edge_type)] = 1.0
        return feat

    def edge_dim(self, include_layers: list = None) -> int:
        """Dimensão do vetor de feature de aresta."""
        if include_layers is None:
            return self.num_edge_types()
        return len([m for m in self._edge_types.values()
                    if m.layer in include_layers])

    def summary(self) -> str:
        lines = [f"EdgeTypeRegistry ({self.num_edge_types()} edge types, "
                 f"{self.num_atom_types()} atom types)"]
        lines.append("  Arestas:")
        for m in sorted(self._edge_types.values(), key=lambda m: m.index):
            lines.append(f"    [{m.index:3d}] {m.name:<24} layer={m.layer:<12} "
                         f"w={m.weight:.2f} seen={m.seen_count}")
        return "\n".join(lines)


# Singleton de processo
_global_registry: Optional[EdgeTypeRegistry] = None


def get_registry(path: str = None) -> EdgeTypeRegistry:
    """
    Retorna a instância global do registro. Se path for fornecido na primeira
    chamada, persiste em disco. Chamadas subsequentes ignoram path.
    """
    global _global_registry
    if _global_registry is None:
        _global_registry = EdgeTypeRegistry(path)
    return _global_registry


def init_registry(path: str) -> EdgeTypeRegistry:
    """Força inicialização com um path específico (chamar no início do pipeline)."""
    global _global_registry
    _global_registry = EdgeTypeRegistry(path)
    return _global_registry


if __name__ == "__main__":
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        path = f.name

    reg = EdgeTypeRegistry(path)

    # Auto-registro
    for et in ["enlace", "sequencia", "loop_entry", "loop_back", "loop_exit",
               "func_entry", "branch_true", "branch_false", "call", "seq",
               "exception", "data_dep", "enlace_transitive"]:
        reg.register_edge_type(et)

    print(reg.summary())
    print(f"\nDimensão edge vector (todas camadas): {reg.edge_dim()}")
    print(f"Dimensão edge vector (só flow): {reg.edge_dim(['flow'])}")
    print(f"Dimensão edge vector (structural+transitive): {reg.edge_dim(['structural','transitive'])}")

    # Adiciona tipo novo — zero impacto em outros módulos
    reg.register_edge_type("dominance", layer="pdg", weight=0.9)
    print(f"\nApós adicionar 'dominance': dim={reg.edge_dim()}")
    print(f"one-hot para 'dominance': {reg.edge_one_hot('dominance')[-3:]}")
