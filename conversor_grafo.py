"""
Conversor de Grafo: transforma arquivos .mol.json em objetos
torch_geometric.data.Data prontos para treinar a GNN.

Cada molécula vira um grafo onde nós são átomos (com features numéricas)
e arestas combinam structural_edges + flow_edges (tipo codificado como feature).
Rótulos de complexidade são mapeados para int 0-7 (-1 = desconhecido, excluído do treino).
"""
__version__ = "2.4"

import os
import json
import re
from pathlib import Path
from typing import Optional

# EdgeTypeRegistry: tipos de aresta auto-registrados, sem hardcode.
# feature_builder: parse_complexity lida com O(N*W), O(n+z), etc.
# NodeFeatureConfig: dimensões de nó calculadas dinamicamente.
try:
    from edge_registry import EdgeTypeRegistry, get_registry
    from feature_builder import (
        parse_complexity as _parse_complexity,
        build_node_features as _build_node_features,
        NodeFeatureConfig as _NodeFeatureConfig,
        CATEGORY_LIST, CATEGORY_INDEX, NUM_CATEGORIES,
        LOOP_TYPES, BRANCH_TYPES, FUNCTION_TYPES, CALL_TYPES,
        NUM_CLASSES,
    )
    _V2 = True
except ImportError:
    _V2 = False

# Tipos de aresta: inicializados no registry se v2.0 disponível,
# senão mantém lista estática para retrocompat.

FLOW_EDGE_TYPES = [
    "seq", "func_entry", "branch_true", "branch_false",
    "loop_entry", "loop_back", "loop_exit", "call", "exception",
    "data_dep",
]
STRUCT_EDGE_TYPES = ["enlace", "sequencia", "enlace_transitive"]
# Arestas de dominância (ProGraML) — registradas aqui para que NUM_EDGE_TYPES
# seja consistente independente da ordem de importação de leitor_dominancia.
DOM_EDGE_TYPES    = ["dominance", "post_dominance"]
ALL_EDGE_TYPES    = STRUCT_EDGE_TYPES + FLOW_EDGE_TYPES + DOM_EDGE_TYPES

if _V2:
    # Garante que todos os tipos conhecidos estejam no registry global
    _reg = get_registry()
    _layer_map = {
        "enlace": "structural", "sequencia": "structural",
        "enlace_transitive": "transitive",
        "data_dep": "pdg",
        "dominance": "dominance", "post_dominance": "dominance",
    }
    for _et in ALL_EDGE_TYPES:
        _reg.register_edge_type(_et, layer=_layer_map.get(_et, "flow"))
    # NUM_EDGE_TYPES acompanha o registry — cresce quando leitores registram novos tipos.
    def _get_num_edge_types() -> int:
        return _reg.edge_dim()
else:
    def _get_num_edge_types() -> int:
        return len(ALL_EDGE_TYPES)

EDGE_TYPE_INDEX = {t: i for i, t in enumerate(ALL_EDGE_TYPES)}  # retrocompat
NUM_EDGE_TYPES  = _get_num_edge_types()   # calculado; gnn_modelo.py importa isso

if not _V2:
    CATEGORY_LIST = [
        "ACCESS","COMPARATOR","COMPREHENSION","CONTROL","CTX","DATA_FLOW",
        "IMPORT","LITERAL","LOGICAL","OPERATION","OPERATOR","STATEMENT",
        "STRUCTURAL","UNKNOWN",
    ]
    CATEGORY_INDEX  = {cat: i for i, cat in enumerate(CATEGORY_LIST)}
    NUM_CATEGORIES  = len(CATEGORY_LIST)
    NUM_CLASSES     = 8
    LOOP_TYPES      = frozenset({"For","While","AsyncFor"})
    BRANCH_TYPES    = frozenset({"If","Match","IfExp"})
    FUNCTION_TYPES  = frozenset({"FunctionDef","AsyncFunctionDef","Lambda"})
    CALL_TYPES      = frozenset({"Call"})

SKELETON_TYPES = (
    LOOP_TYPES | BRANCH_TYPES | FUNCTION_TYPES | CALL_TYPES |
    frozenset({"ListComp","SetComp","DictComp","GeneratorExp","Try"})
)

NODE_FEATURE_DIM = (
    _NodeFeatureConfig().dim if _V2
    else NUM_CATEGORIES + 6 + 8 + 1   # 29
)


# label_map customizado carregado via coletar_labels.py (opcional)
_custom_label_map: dict = {}

def load_label_map(path: str):
    """Carrega label_map.json gerado por coletar_labels.py."""
    global _custom_label_map
    try:
        from coletar_labels import aplicar_label_map
        _custom_label_map = aplicar_label_map(path)
        print(f"[✓] label_map carregado: {len(_custom_label_map)} entradas ({path})")
    except Exception as e:
        print(f"[!] Erro ao carregar label_map: {e}")


def normalize_label(raw: str) -> int:
    """
    Normaliza rótulo de complexidade → int 0-7 (-1 se desconhecido).

    Prioridade: label_map.json customizado (para labels raros) →
    feature_builder.parse_complexity (automático) → fallback inline.
    """
    if raw is None:
        return -1
    if _custom_label_map:
        cls = _custom_label_map.get(raw.lower().strip())
        if cls is not None:
            return cls
    if _V2:
        result = _parse_complexity(raw)
        return result.primary_class
    # Fallback sem v2.0
    import re as _re
    _MAP = {
        "constant":0,"logarithmic":1,"log":1,"linear":2,"linearithmic":3,
        "nlogn":3,"quadratic":4,"cubic":5,"exponential":6,"factorial":7,
        "o(1)":0,"o(logn)":1,"o(log n)":1,"o(n)":2,"o(nlogn)":3,
        "o(n log n)":3,"o(n^2)":4,"o(n2)":4,"o(n^3)":5,"o(n3)":5,
        "o(2^n)":6,"o(n!)":7,"o1":0,"ologn":1,"on":2,"onlogn":3,
        "on2":4,"on3":5,"o2n":6,"onf":7,
        # O(n*w), O(n*m) etc. → bilinear → -1 (não mapeia para quadrático)
    }
    key = _re.sub(r"\s+","",raw.lower().strip())
    if key in _MAP: return _MAP[key]
    key2 = _re.sub(r"[()\s]","",key)
    if key2 in _MAP: return _MAP[key2]
    return -1


# Extração de features

def _atom_features(atom: dict, max_lineno: int,
                   soft_vec: list = None) -> list:
    """
    Converte um átomo em vetor de features. Delega para feature_builder quando
    v2.0 disponível; fallback inline para retrocompat.

    Dimensões (modelo completo, NodeFeatureConfig default):
      [0..13]  one-hot categoria semântica (14)
      [14]     complexity_relevant
      [15..18] is_loop, is_branch, is_function, is_call
      [19]     lineno normalizada
      [20..27] soft complexity distribution (8)
      [28]     loop_depth / 6
    """
    if _V2:
        from schema import AtomNode
        a = AtomNode(
            atom_id             = atom.get("id", 0),
            atom_type           = atom.get("type", ""),
            language            = atom.get("language", ""),
            category            = atom.get("category", "UNKNOWN"),
            complexity_relevant = bool(atom.get("complexity_relevant")),
            properties          = atom.get("properties", {}),
            soft_complexity     = soft_vec or atom.get("soft_complexity"),
            loop_depth          = atom.get("loop_depth", 0),
        )
        return _build_node_features(a, max_lineno)

    # Fallback — idêntico ao original
    cat       = atom.get("category", "UNKNOWN")
    atype     = atom.get("type", "")
    lineno    = atom.get("properties", {}).get("lineno") or 0
    loop_depth= atom.get("loop_depth", 0)
    cat_onehot= [0.0] * NUM_CATEGORIES
    cat_onehot[CATEGORY_INDEX.get(cat, CATEGORY_INDEX["UNKNOWN"])] = 1.0
    if soft_vec is None or len(soft_vec) != 8:
        soft_vec = [1.0 / 8] * 8
    return cat_onehot + [
        1.0 if atom.get("complexity_relevant") else 0.0,
        1.0 if atype in LOOP_TYPES     else 0.0,
        1.0 if atype in BRANCH_TYPES   else 0.0,
        1.0 if atype in FUNCTION_TYPES else 0.0,
        1.0 if atype in CALL_TYPES     else 0.0,
        float(lineno) / max(max_lineno, 1),
    ] + soft_vec + [float(loop_depth) / 6.0]


def _edge_features(edge_type: str) -> list:
    """Vetor one-hot para tipo de aresta. Dimensão = NUM_EDGE_TYPES (cresce com o registry)."""
    if _V2:
        return _reg.edge_one_hot(edge_type)
    n    = len(ALL_EDGE_TYPES)
    feat = [0.0] * n
    idx  = EDGE_TYPE_INDEX.get(edge_type, -1)
    if idx >= 0:
        feat[idx] = 1.0
    return feat


# Conversão de molécula → representação de grafo (sem PyTorch)

class GraphData:
    """
    Representação intermediária de um grafo sem dependência de PyTorch.
    Pode ser serializada em JSON ou convertida para torch_geometric.data.Data.

    Campos principais (mesma nomenclatura do PyG):
      x          : lista de vetores de features dos nós  [N, node_dim]
      edge_index : lista de [src, dst] para cada aresta  [2, E]
      edge_attr  : lista de vetores de features de aresta [E, edge_dim]
      y          : rótulo de complexidade (int 0-7, ou -1)
      num_nodes  : int

    Campos extras (para rastreabilidade):
      node_types, molecule_id, signature, sub_molecule_ids,
      max_loop_depth, has_recursion, language, source_file
    """

    def __init__(self):
        self.x: list = []
        self.edge_index: list = [[], []]   # [src_list, dst_list]
        self.edge_attr: list = []
        self.y: int = -1
        self.num_nodes: int = 0
        self.node_types: list = []
        self.molecule_id: str = ""
        self.signature: str = ""
        self.sub_molecule_ids: list = []
        self.community_mol_ids: list = []   # moléculas isoladas por comunidade
        self.max_loop_depth: int = 0
        self.has_recursion: bool = False
        self.language: str = ""
        self.source_file: str = ""

    def to_dict(self) -> dict:
        """Serializa para JSON (sem tensores)."""
        return {
            "x": self.x,
            "edge_index": self.edge_index,
            "edge_attr": self.edge_attr,
            "y": self.y,
            "num_nodes": self.num_nodes,
            "node_types": self.node_types,
            "molecule_id": self.molecule_id,
            "signature": self.signature,
            "sub_molecule_ids": self.sub_molecule_ids,
            "community_mol_ids": self.community_mol_ids,
            "max_loop_depth": self.max_loop_depth,
            "has_recursion": self.has_recursion,
            "language": self.language,
            "source_file": self.source_file,
        }

    def to_pyg(self):
        """
        Converte para torch_geometric.data.Data. A dimensão de edge_attr é lida
        do EdgeTypeRegistry no momento da conversão — não no import do módulo —
        garantindo que tipos novos registrados durante o parsing sejam refletidos.
        """
        import torch
        from torch_geometric.data import Data

        x          = torch.tensor(self.x, dtype=torch.float)
        src        = torch.tensor(self.edge_index[0], dtype=torch.long)
        dst        = torch.tensor(self.edge_index[1], dtype=torch.long)
        edge_index = torch.stack([src, dst], dim=0)

        # Dimensão dinâmica: lida do registry atual, nunca de variável estática
        try:
            from edge_registry import get_registry
            _edim = get_registry().edge_dim()
        except ImportError:
            _edim = len(ALL_EDGE_TYPES)   # fallback sem registry

        edge_attr  = torch.tensor(self.edge_attr, dtype=torch.float) \
                     if self.edge_attr else torch.zeros((0, _edim))
        y          = torch.tensor([self.y], dtype=torch.long)

        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)
        data.num_nodes       = self.num_nodes
        data.node_types      = self.node_types
        data.molecule_id     = self.molecule_id
        data.signature       = self.signature
        data.sub_molecule_ids= self.sub_molecule_ids
        data.max_loop_depth  = self.max_loop_depth
        data.has_recursion   = self.has_recursion
        data.language        = self.language
        data.source_file     = self.source_file
        return data


class SkeletonGraphData(GraphData):
    """
    Variante compacta: usa apenas os átomos de controle de fluxo relevantes
    (CONTROL, STRUCTURAL, COMPREHENSION) e apenas as arestas de fluxo.
    Filtra ruído de nós como Load, Store, Constant que não afetam complexidade.
    """
    pass


# Conversor principal

class ConvsorGrafo:
    """
    Converte um arquivo .mol.json (ou dicionário de molécula) em um ou dois
    GraphData: grafo completo e grafo esqueleto (apenas controle de fluxo).

    Uso:
        conversor = ConvsorGrafo()
        full, skel = conversor.from_file("path/to/code.py.mol.json")
        pyg_data = full.to_pyg()   # requer torch_geometric
    """

    def from_molecule(self, mol: dict,
                      source_file: str = "") -> tuple:
        """
        Converte um dicionário de molécula em (GraphData, SkeletonGraphData).
        Retorna (None, None) se o rótulo de complexidade for desconhecido.
        """
        atoms  = mol.get("atoms", [])
        s_edges= mol.get("structural_edges", [])
        f_edges= mol.get("flow_edges", [])
        d_edges= mol.get("data_dep_edges", [])
        meta   = mol.get("metadata", {})

        raw_label = (
            meta.get("complexity") or
            meta.get("time_complexity") or
            mol.get("complexity_hint")
        )
        y = normalize_label(raw_label)

        max_lineno = max(
            (a.get("properties", {}).get("lineno") or 0 for a in atoms),
            default=1,
        )
        language   = meta.get("language", "unknown")
        mol_id     = mol.get("molecule_id", "")
        signature  = mol.get("signature", "")
        sub_ids    = mol.get("sub_molecule_ids", [])
        comm_ids   = mol.get("community_mol_ids", [])
        depth      = mol.get("max_loop_depth", 0)
        rec        = mol.get("has_recursion", False)

        # Grafo completo
        full = GraphData()
        full.y              = y
        full.language       = language
        full.molecule_id    = mol_id
        full.signature      = signature
        full.sub_molecule_ids = sub_ids
        full.community_mol_ids = comm_ids
        full.max_loop_depth = depth
        full.has_recursion  = rec
        full.source_file    = source_file

        # IDs dos átomos são 1-indexed no mol.json → mapeia para 0-indexed
        id_to_idx = {}
        for atom in atoms:
            idx = len(full.x)
            id_to_idx[atom["id"]] = idx
            soft_vec = atom.get("soft_complexity", None)
            full.x.append(_atom_features(atom, max_lineno, soft_vec))
            full.node_types.append(atom.get("type", "?"))

        full.num_nodes = len(full.x)

        dom_edges = mol.get("dominance_edges", [])
        for edge in s_edges + f_edges + d_edges + dom_edges:
            src_id = edge.get("source")
            dst_id = edge.get("target")
            if src_id not in id_to_idx or dst_id not in id_to_idx:
                continue
            full.edge_index[0].append(id_to_idx[src_id])
            full.edge_index[1].append(id_to_idx[dst_id])
            full.edge_attr.append(_edge_features(edge.get("type", "")))

        # Grafo esqueleto (apenas nós de controle/estrutura)
        skel = SkeletonGraphData()
        skel.y              = y
        skel.language       = language
        skel.molecule_id    = mol_id
        skel.signature      = signature
        skel.sub_molecule_ids = sub_ids
        skel.community_mol_ids = comm_ids
        skel.max_loop_depth = depth
        skel.has_recursion  = rec
        skel.source_file    = source_file

        skel_id_to_idx = {}
        for atom in atoms:
            if atom.get("complexity_relevant") or atom.get("type") in SKELETON_TYPES:
                idx = len(skel.x)
                skel_id_to_idx[atom["id"]] = idx
                soft_vec = atom.get("soft_complexity", None)
                skel.x.append(_atom_features(atom, max_lineno, soft_vec))
                skel.node_types.append(atom.get("type", "?"))

        skel.num_nodes = len(skel.x)

        for edge in f_edges + d_edges:
            src_id = edge.get("source")
            dst_id = edge.get("target")
            if src_id not in skel_id_to_idx or dst_id not in skel_id_to_idx:
                continue
            skel.edge_index[0].append(skel_id_to_idx[src_id])
            skel.edge_index[1].append(skel_id_to_idx[dst_id])
            skel.edge_attr.append(_edge_features(edge.get("type", "")))

        return full, skel

    def from_file(self, mol_json_path: str) -> tuple:
        """Lê um .mol.json e retorna (GraphData, SkeletonGraphData)."""
        try:
            with open(mol_json_path, "r", encoding="utf-8") as f:
                mol = json.load(f)
            return self.from_molecule(mol, source_file=mol_json_path)
        except (OSError, json.JSONDecodeError) as e:
            print(f"[!] Erro ao ler {mol_json_path}: {e}")
            return None, None


# Dataset builder

class DatasetBuilder:
    """
    Varre uma pasta de arquivos .mol.json e constrói o dataset completo.

    Pode salvar como lista de .graph.json (sem PyTorch), arquivo .pt
    (PyTorch Geometric) ou ambos.

    Uso:
        builder = DatasetBuilder("gnn/database_mapeada")
        stats = builder.build(
            output_dir="gnn/dataset",
            save_json=True,
            save_pt=True,
            skip_unknown=True,
        )
    """

    def __init__(self, mol_dir: str):
        self.mol_dir = mol_dir
        self.conversor = ConvsorGrafo()

    def build(self,
              output_dir: str,
              save_json: bool = True,
              save_pt: bool = False,
              skip_unknown: bool = True,
              ) -> dict:
        """
        Percorre mol_dir, converte cada .mol.json e salva os grafos.

        Estrutura de saída:
            output_dir/
              full/                  ← grafos completos
              skeleton/              ← grafos esqueleto (só controle de fluxo)
              dataset_full.pt        ← todos os grafos completos (PyG)
              dataset_skeleton.pt    ← todos os grafos esqueleto (PyG)
              dataset_info.json      ← estatísticas e configurações

        Returns: {"total": N, "labeled": N, "skipped": N, "by_class": {...}}
        """
        os.makedirs(output_dir, exist_ok=True)
        full_dir = os.path.join(output_dir, "full")
        skel_dir = os.path.join(output_dir, "skeleton")
        os.makedirs(full_dir, exist_ok=True)
        os.makedirs(skel_dir, exist_ok=True)

        stats = {
            "total": 0, "labeled": 0, "skipped_unknown": 0,
            "errors": 0, "by_class": {str(i): 0 for i in range(NUM_CLASSES)},
            "by_language": {},
        }
        full_graphs = []
        skel_graphs = []

        for root, _dirs, files in os.walk(self.mol_dir):
            for filename in sorted(files):
                if not filename.endswith(".mol.json"):
                    continue

                mol_path = os.path.join(root, filename)
                stats["total"] += 1
                rel = os.path.relpath(root, self.mol_dir)

                try:
                    with open(mol_path, "r", encoding="utf-8") as fh:
                        mol_raw = json.load(fh)
                except Exception:
                    stats["errors"] += 1
                    continue

                # Usa function_graphs se disponível (FunctionSplitterPass)
                function_graphs = (mol_raw.get("extra", {}).get("function_graphs")
                                   or mol_raw.get("function_graphs") or [mol_raw])

                for fi, fg in enumerate(function_graphs):
                    full, skel = self.conversor.from_molecule(fg)
                    if full is None:
                        stats["errors"] += 1
                        continue

                    if skip_unknown and full.y < 0:
                        stats["skipped_unknown"] += 1
                        continue

                    stats["labeled"] += 1
                    if full.y >= 0:
                        stats["by_class"][str(full.y)] = \
                            stats["by_class"].get(str(full.y), 0) + 1
                    lang = full.language
                    stats["by_language"][lang] = \
                        stats["by_language"].get(lang, 0) + 1

                    suffix = f"_f{fi}" if len(function_graphs) > 1 else ""
                    base_name = filename[:-len(".mol.json")] + suffix + ".graph.json"

                    if save_json:
                        dest_full = os.path.join(full_dir, rel)
                        os.makedirs(dest_full, exist_ok=True)
                        with open(os.path.join(dest_full, base_name), "w") as fh:
                            json.dump(full.to_dict(), fh, indent=2)
                        dest_skel = os.path.join(skel_dir, rel)
                        os.makedirs(dest_skel, exist_ok=True)
                        with open(os.path.join(dest_skel, base_name), "w") as fh:
                            json.dump(skel.to_dict(), fh, indent=2)

                    full_graphs.append(full)
                    skel_graphs.append(skel)

                    func_name = fg.get("metadata", {}).get("func_name", "")
                    label_str = f"func={func_name}" if func_name else ""
                    print(
                        f"[+] {rel}/{filename[:-9]}{suffix}"
                        f" | y={full.y} | nodes={full.num_nodes}"
                        f" | depth={full.max_loop_depth}"
                        + (f" | {label_str}" if label_str else "")
                    )

        if save_pt and full_graphs:
            self._save_pt(full_graphs, os.path.join(output_dir, "dataset_full.pt"))
            self._save_pt(skel_graphs, os.path.join(output_dir, "dataset_skeleton.pt"))

        info = {
            "stats": stats,
            "config": {
                "node_feature_dim": NODE_FEATURE_DIM,
                "edge_feature_dim": NUM_EDGE_TYPES,
                "num_classes": NUM_CLASSES,
                "categories": CATEGORY_LIST,
                "edge_types": (get_registry().edge_types_ordered() if _V2 else ALL_EDGE_TYPES),
                "label_map": {
                    "0": "constant",   "1": "logarithmic", "2": "linear",
                    "3": "linearithmic","4": "quadratic",  "5": "cubic",
                    "6": "exponential","7": "factorial",
                },
                "class_names": {
                    "0": "O(1)", "1": "O(log n)", "2": "O(n)",
                    "3": "O(n log n)", "4": "O(n^2)", "5": "O(n^3)",
                    "6": "O(2^n)", "7": "O(n!)",
                },
            },
        }
        with open(os.path.join(output_dir, "dataset_info.json"), "w") as f:
            json.dump(info, f, indent=2)

        print(f"\n[✓] Total: {stats['total']} | Rotulados: {stats['labeled']}"
              f" | Pulados: {stats['skipped_unknown']} | Erros: {stats['errors']}")
        print(f"    Distribuição: {stats['by_class']}")
        print(f"    Linguagens:   {stats['by_language']}")
        return stats

    @staticmethod
    def _save_pt(graphs: list, path: str):
        """Salva lista de GraphData como lista de PyG Data objects."""
        try:
            import torch
            data_list = [g.to_pyg() for g in graphs]
            torch.save(data_list, path)
            print(f"[✓] Salvo: {path} ({len(data_list)} grafos)")
        except ImportError:
            print("[!] torch não disponível — arquivo .pt não gerado.")
        except Exception as e:
            print(f"[!] Erro ao salvar .pt: {e}")

    # Carregamento

    @staticmethod
    def load_pt(path: str) -> list:
        """Carrega um arquivo .pt gerado por build(). Retorna lista de PyG Data."""
        import torch
        return torch.load(path)

    @staticmethod
    def load_json_dataset(graph_dir: str) -> list:
        """Carrega todos os .graph.json de um diretório. Não requer torch."""
        graphs = []
        for root, _dirs, files in os.walk(graph_dir):
            for filename in sorted(files):
                if not filename.endswith(".graph.json"):
                    continue
                path = os.path.join(root, filename)
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        d = json.load(f)
                    g = GraphData()
                    g.__dict__.update(d)
                    graphs.append(g)
                except Exception as e:
                    print(f"[!] {path}: {e}")
        return graphs


# Pipeline completo

class PipelineCompleto:
    """
    Executa o pipeline de ponta a ponta: parsing (LeitorMolecular → .mol.json)
    seguido de conversão (DatasetBuilder → grafos para a GNN).

    Uso:
        pipeline = PipelineCompleto(
            biblioteca_dir = "gnn/bibliotecas",
            mol_dir        = "gnn/database_mapeada",
            dataset_dir    = "gnn/dataset",
        )
        pipeline.run(
            source_dirs = ["gnn/biblioteca_codecomplex"],
            save_pt     = True,
        )
    """

    def __init__(self, biblioteca_dir: str, mol_dir: str, dataset_dir: str):
        self.biblioteca_dir = biblioteca_dir
        self.mol_dir        = mol_dir
        self.dataset_dir    = dataset_dir

    def run(self, source_dirs: list,
            save_json: bool = True,
            save_pt: bool = False,
            skip_unknown: bool = True,
            force_reparse: bool = False,
            ) -> dict:
        """
        Executa parsing + conversão.
        force_reparse=False pula arquivos .mol.json que já existem
        (permite retomar uma execução interrompida).
        """
        import sys
        sys.path.insert(0, os.path.dirname(__file__))
        from leitor_molecular import LeitorMolecular

        leitor = LeitorMolecular(self.biblioteca_dir)
        for src_dir in source_dirs:
            if not os.path.isdir(src_dir):
                print(f"[!] Diretório não encontrado: {src_dir}")
                continue
            print(f"\n── Parseando: {src_dir}")
            leitor.process_directory(src_dir, self.mol_dir)

        print(f"\n── Convertendo moléculas para grafos")
        builder = DatasetBuilder(self.mol_dir)
        stats = builder.build(
            output_dir   = self.dataset_dir,
            save_json    = save_json,
            save_pt      = save_pt,
            skip_unknown = skip_unknown,
        )
        return stats


# Standalone: demonstração

if __name__ == "__main__":
    import sys, tempfile
    sys.path.insert(0, os.path.dirname(__file__))
    from leitor_molecular import LeitorMolecular

    print("=" * 65)
    print("Demonstração do Conversor de Grafo")
    print("=" * 65)

    exemplos = [
        ("constant",    "python", "def f():\n    return 1"),
        ("linear",      "python", "def f(n):\n    for i in range(n): pass"),
        ("quadratic",   "python",
         "def f(n):\n    for i in range(n):\n        for j in range(n): pass"),
        ("exponential", "python",
         "def power_set(nums):\n    result=[]\n"
         "    def bt(i,p):\n        if i==len(nums): result.append(p[:]);return\n"
         "        bt(i+1,p); bt(i+1,p)\n    bt(0,[]); return result"),
        ("quadratic",   "java",
         "public void sort(int[] a) {\n"
         "    for(int i=0;i<a.length;i++)\n"
         "        for(int j=0;j<a.length-1;j++)\n"
         "            if(a[j]>a[j+1]){int t=a[j];a[j]=a[j+1];a[j+1]=t;}\n}"),
    ]

    conversor = ConvsorGrafo()

    with tempfile.TemporaryDirectory() as d:
        leitor = LeitorMolecular(d)

        print(f"\n{'Label':<14} {'Lang':<12} {'y':>3} {'Nodes':>6} "
              f"{'Edges':>6} {'SkelN':>6} {'SkelE':>6} {'depth':>5}")
        print("-" * 65)

        for label, lang, code in exemplos:
            mol = leitor.parse_code(code, lang, {"complexity": label})
            full, skel = conversor.from_molecule(mol)

            print(f"{label:<14} {lang:<12} {full.y:>3} "
                  f"{full.num_nodes:>6} {len(full.edge_attr):>6} "
                  f"{skel.num_nodes:>6} {len(skel.edge_attr):>6} "
                  f"{full.max_loop_depth:>5}")

        print()
        print(f"NODE_FEATURE_DIM = {NODE_FEATURE_DIM}")
        print(f"EDGE_FEATURE_DIM = {NUM_EDGE_TYPES}")
        print(f"NUM_CLASSES      = {NUM_CLASSES}")

        print("\n── Normalização de rótulos ───────")
