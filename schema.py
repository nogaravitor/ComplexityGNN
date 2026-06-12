"""
schema.py — Contratos de dados universais do projeto.

Fonte única da verdade para os formatos trocados entre módulos: leitores
produzem MoleculeGraph, conversores consomem MoleculeGraph e produzem
GraphTensor, a rede consome GraphTensor.

Adicionar campos opcionais com default é retrocompatível. Remover ou
renomear campos exige bump de SCHEMA_VERSION.
"""
from __future__ import annotations
__version__ = "2.3"

from dataclasses import dataclass, field
from typing import Any, Optional

SCHEMA_VERSION = "2.0"


@dataclass
class AtomNode:
    """
    Nó no grafo de código (ex: For, FunctionDef, Assign).

    atom_id       : identificador único dentro da molécula (int ≥ 1)
    atom_type     : tipo canônico, ex: "For", "FunctionDef"
    language      : linguagem de origem, ex: "python", "java"
    category      : categoria semântica, ex: "CONTROL", "STRUCTURAL"
    complexity_relevant: indica se o nó é relevante para complexidade
    properties    : metadados abertos do leitor (lineno, name, value, ...)
    soft_complexity: distribuição empírica 8-dim; None → conversor usa uniforme
    loop_depth    : profundidade de aninhamento de loops deste nó (≥ 0)
    extra         : extensão aberta para passes futuros sem quebrar compatibilidade
    """
    atom_id: int
    atom_type: str
    language: str
    category: str = "UNKNOWN"
    complexity_relevant: bool = False
    properties: dict = field(default_factory=dict)
    soft_complexity: Optional[list] = None   # list[float] len=8
    loop_depth: int = 0
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = {
            "id":                  self.atom_id,
            "type":                self.atom_type,
            "language":            self.language,
            "category":            self.category,
            "complexity_relevant": self.complexity_relevant,
            "properties":          self.properties,
            "loop_depth":          self.loop_depth,
        }
        if self.soft_complexity is not None:
            d["soft_complexity"] = self.soft_complexity
        if self.extra:
            d["extra"] = self.extra
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "AtomNode":
        return cls(
            atom_id             = d["id"],
            atom_type           = d["type"],
            language            = d["language"],
            category            = d.get("category", "UNKNOWN"),
            complexity_relevant = d.get("complexity_relevant", False),
            properties          = d.get("properties", {}),
            soft_complexity     = d.get("soft_complexity"),
            loop_depth          = d.get("loop_depth", 0),
            extra               = d.get("extra", {}),
        )


@dataclass
class GraphEdge:
    """
    Aresta tipada entre dois átomos.

    edge_type é auto-registrado pelo EdgeTypeRegistry; leitores podem
    criar novos tipos sem alterar outros módulos.
    layer discrimina a camada semântica: "structural", "flow", "pdg",
    "transitive" ou "dominance" — útil para filtrar sem conhecer todos os tipos.
    """
    source_id:  int
    target_id:  int
    edge_type:  str
    weight:     float = 1.0
    properties: dict  = field(default_factory=dict)
    layer:      str   = "flow"     # structural | flow | pdg | transitive

    def to_dict(self) -> dict:
        d = {
            "source": self.source_id,
            "target": self.target_id,
            "type":   self.edge_type,
            "layer":  self.layer,
        }
        if self.weight != 1.0:
            d["weight"] = self.weight
        if self.properties:
            d["properties"] = self.properties
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "GraphEdge":
        return cls(
            source_id  = d["source"],
            target_id  = d["target"],
            edge_type  = d["type"],
            weight     = d.get("weight", 1.0),
            properties = d.get("properties", {}),
            layer      = d.get("layer", "flow"),
        )


@dataclass
class MoleculeGraph:
    """
    Saída padrão de qualquer leitor e entrada padrão de qualquer conversor.

    Agrega todas as camadas de grafo (structural, flow, pdg, transitive,
    dominance) em uma lista única de edges discriminada pelo campo layer.
    Leitores nunca retornam dicts raw; conversores nunca recebem dicts raw.
    """
    atoms:              list = field(default_factory=list)   # list[AtomNode]
    edges:              list = field(default_factory=list)   # list[GraphEdge]
    metadata:           dict = field(default_factory=dict)
    molecule_id:        str  = ""
    signature:          str  = ""
    sub_molecule_ids:   list = field(default_factory=list)
    community_mol_ids:  list = field(default_factory=list)
    max_loop_depth:     int  = 0
    has_recursion:      bool = False
    complexity_hint:    Optional[str] = None
    schema_version:     str  = SCHEMA_VERSION
    extra:              dict = field(default_factory=dict)

    def edges_by_layer(self, layer: str) -> list:
        """Retorna arestas de uma camada específica."""
        return [e for e in self.edges if e.layer == layer]

    def edges_by_type(self, edge_type: str) -> list:
        """Retorna arestas de um tipo específico."""
        return [e for e in self.edges if e.edge_type == edge_type]

    def structural_edges(self) -> list:
        return self.edges_by_layer("structural")

    def flow_edges(self) -> list:
        return self.edges_by_layer("flow")

    def pdg_edges(self) -> list:
        return self.edges_by_layer("pdg")

    def dominance_edges(self) -> list:
        """Arestas de dominância forward (DominancePass)."""
        return self.edges_by_layer("dominance")

    def transitive_edges(self) -> list:
        return self.edges_by_layer("transitive")

    def complexity_label(self) -> Optional[str]:
        """Rótulo de complexidade nos metadados (ou None)."""
        return (
            self.metadata.get("complexity") or
            self.metadata.get("time_complexity") or
            self.complexity_hint
        )

    def to_dict(self) -> dict:
        # Filtra chaves privadas (prefixo _) de extra — podem conter objetos
        # não-serializáveis como ParseNode (_parse_tree do PDGReaderPass)
        safe_extra = {k: v for k, v in self.extra.items()
                      if not k.startswith("_") and isinstance(v, (str, int, float, bool, list, dict, type(None)))}
        return {
            "schema_version":   self.schema_version,
            "metadata":         self.metadata,
            "atoms":            [a.to_dict() for a in self.atoms],
            "edges":            [e.to_dict() for e in self.edges],
            "molecule_id":      self.molecule_id,
            "signature":        self.signature,
            "sub_molecule_ids": self.sub_molecule_ids,
            "community_mol_ids":self.community_mol_ids,
            "max_loop_depth":   self.max_loop_depth,
            "has_recursion":    self.has_recursion,
            "complexity_hint":  self.complexity_hint,
            "extra":            safe_extra,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MoleculeGraph":
        atoms = [AtomNode.from_dict(a) for a in d.get("atoms", [])]
        edges = [GraphEdge.from_dict(e) for e in d.get("edges", [])]
        return cls(
            atoms              = atoms,
            edges              = edges,
            metadata           = d.get("metadata", {}),
            molecule_id        = d.get("molecule_id", ""),
            signature          = d.get("signature", ""),
            sub_molecule_ids   = d.get("sub_molecule_ids", []),
            community_mol_ids  = d.get("community_mol_ids", []),
            max_loop_depth     = d.get("max_loop_depth", 0),
            has_recursion      = d.get("has_recursion", False),
            complexity_hint    = d.get("complexity_hint"),
            schema_version     = d.get("schema_version", SCHEMA_VERSION),
            extra              = d.get("extra", {}),
        )

    def to_legacy_dict(self) -> dict:
        """
        Serialização compacta para disco (.mol.json), formato v2.8+.

        edges[] é o único armazenamento de arestas — o campo layer discrimina
        as camadas. Os campos split legados (structural_edges, flow_edges, etc.)
        não são emitidos; eram duplicatas que causavam 3-5× o volume necessário.
        mol_to_data() lê edges[] filtrando por layer e usa split fields apenas
        se presentes em arquivos de versões anteriores.
        """
        d = self.to_dict()
        d["atoms"] = [a.to_dict() for a in self.atoms]
        # NÃO emitir campos split — edges[] já contém tudo com campo "layer".
        for legacy_key in ("structural_edges", "structural_edges_direct",
                           "transitive_edges", "flow_edges",
                           "data_dep_edges", "dominance_edges"):
            d.pop(legacy_key, None)
        return d

    @classmethod
    def from_legacy_dict(cls, d: dict) -> "MoleculeGraph":
        """
        Constrói MoleculeGraph a partir de mol.json gerado antes da v2.0.
        Permite carregar arquivos antigos sem reparsear.
        """
        atoms = [AtomNode.from_dict(a) for a in d.get("atoms", [])]

        edges = []
        for e in d.get("structural_edges_direct", d.get("structural_edges", [])):
            layer = "structural"
            if e.get("type") == "enlace_transitive":
                layer = "transitive"
            edges.append(GraphEdge(
                source_id = e["source"], target_id = e["target"],
                edge_type = e["type"],   layer = layer,
                weight    = e.get("weight", 1.0),
            ))
        for e in d.get("transitive_edges", []):
            edges.append(GraphEdge(
                source_id = e["source"], target_id = e["target"],
                edge_type = e.get("type", "enlace_transitive"),
                layer = "transitive", weight = e.get("weight", 1.0),
            ))
        for e in d.get("flow_edges", []):
            edges.append(GraphEdge(
                source_id = e["source"], target_id = e["target"],
                edge_type = e["type"],   layer = "flow",
            ))
        for e in d.get("data_dep_edges", []):
            edges.append(GraphEdge(
                source_id  = e["source"], target_id = e["target"],
                edge_type  = e.get("type", "data_dep"), layer = "pdg",
                properties = {"var": e.get("var", "")},
            ))
        for e in d.get("dominance_edges", []):
            edges.append(GraphEdge(
                source_id = e["source"], target_id = e["target"],
                edge_type = e.get("type", "dominance"), layer = "dominance",
                weight    = e.get("weight", 0.85),
            ))

        return cls(
            atoms              = atoms,
            edges              = edges,
            metadata           = d.get("metadata", {}),
            molecule_id        = d.get("molecule_id", ""),
            signature          = d.get("signature", ""),
            sub_molecule_ids   = d.get("sub_molecule_ids", []),
            community_mol_ids  = d.get("community_mol_ids", []),
            max_loop_depth     = d.get("max_loop_depth", 0),
            has_recursion      = d.get("has_recursion", False),
            complexity_hint    = d.get("complexity_hint"),
        )


@dataclass
class GraphTensor:
    """
    Representação tensorial de um grafo para a GNN.

    Serve como contrato entre o conversor e a rede. Na prática, to_pyg()
    entrega um torch_geometric.data.Data. Use from_molecule() como fábrica
    em vez de instanciar ConvsorGrafo diretamente.

    Exemplo:
        gt = GraphTensor.from_molecule(mol_dict)
        data = gt.to_pyg()
    """
    x: Any = None            # torch.Tensor ou list[list[float]]
    edge_index: Any = None   # torch.Tensor ou [list, list]
    edge_attr: Any = None    # torch.Tensor ou list[list[float]]
    y: int = -1
    num_nodes: int = 0
    node_types: list = field(default_factory=list)
    molecule_id: str = ""
    signature: str = ""
    sub_molecule_ids: list = field(default_factory=list)
    community_mol_ids: list = field(default_factory=list)
    max_loop_depth: int = 0
    has_recursion: bool = False
    language: str = ""
    source_file: str = ""

    @classmethod
    def from_molecule(cls, mol: dict,
                      source_file: str = "") -> "GraphTensor":
        """Converte mol.json em GraphTensor via ConvsorGrafo."""
        from conversor_grafo import ConvsorGrafo
        full, _ = ConvsorGrafo().from_molecule(mol, source_file=source_file)
        if full is None:
            return None
        gt       = cls()
        gt.x          = full.x
        gt.edge_index = full.edge_index
        gt.edge_attr  = full.edge_attr
        gt.y          = full.y
        gt.num_nodes  = full.num_nodes
        gt.node_types = full.node_types
        gt.molecule_id     = full.molecule_id
        gt.signature       = full.signature
        gt.sub_molecule_ids= full.sub_molecule_ids
        gt.max_loop_depth  = full.max_loop_depth
        gt.has_recursion   = full.has_recursion
        gt.language        = full.language
        gt.source_file     = full.source_file
        return gt

    def to_pyg(self):
        """Converte para torch_geometric.data.Data."""
        import torch
        from torch_geometric.data import Data
        x         = torch.tensor(self.x, dtype=torch.float)
        ei        = torch.tensor(self.edge_index, dtype=torch.long)
        try:
            from edge_registry import get_registry
            _edim = get_registry().edge_dim()
        except ImportError:
            _edim = 13
        ea        = torch.tensor(self.edge_attr, dtype=torch.float) if self.edge_attr \
                    else torch.zeros((0, _edim))
        y         = torch.tensor([max(self.y, 0)], dtype=torch.long)
        data      = Data(x=x, edge_index=ei, edge_attr=ea, y=y)
        data.num_nodes        = self.num_nodes
        data.node_types       = self.node_types
        data.molecule_id      = self.molecule_id
        data.signature        = self.signature
        data.sub_molecule_ids = self.sub_molecule_ids
        data.max_loop_depth   = self.max_loop_depth
        data.has_recursion    = self.has_recursion
        data.language         = self.language
        data.source_file      = self.source_file
        return data
