"""
Configuração modular da GNN para estimativa de complexidade Big-O.

Permite trocar qualquer componente sem reescrever código:

    cfg = GNNConfig(
        layer_type   = LayerType.GIN,
        pooling      = [PoolingType.MEAN, PoolingType.MAX],
        feature_sets = [FeatureSet.CATEGORY, FeatureSet.SOFT_COMPLEXITY],
        use_jumping_knowledge = True,
    )
    model = build_model(cfg)
"""
__version__ = "3.0"

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import List


# Enums

class LayerType(Enum):
    """Tipo de camada de mensagens na GNN."""
    GIN     = auto()   # Graph Isomorphism Network (mais expressivo, padrão)
    GCN     = auto()   # Graph Convolutional Network (mais simples)
    GAT     = auto()   # Graph Attention Network (atenção sobre vizinhos)
    SAGE    = auto()   # GraphSAGE (amostrador de vizinhança)


class PoolingType(Enum):
    """Operação de agregação global (nós → grafo)."""
    MEAN = auto()   # global_mean_pool — suave, robusto
    MAX  = auto()   # global_max_pool  — captura sinal máximo
    SUM  = auto()   # global_add_pool  — sensível ao tamanho do grafo
    ATT  = auto()   # Global Attention Pooling — aprende quais nós importam


class FeatureSet(Enum):
    """Quais features incluir no vetor de nó."""
    CATEGORY         = auto()   # one-hot categoria semântica (14 dims)
    STRUCTURAL_FLAGS = auto()   # is_loop, is_branch, is_function, is_call (4 dims)
    LINENO           = auto()   # posição normalizada no código (1 dim)
    COMPLEXITY_REL   = auto()   # complexity_relevant bool (1 dim)
    SOFT_COMPLEXITY  = auto()   # distribuição empírica de complexidade (8 dims)
    LOOP_DEPTH       = auto()   # profundidade de aninhamento de loops deste nó (1 dim)
    # Histograma de tipos de vizinhos k=1,2 via enlace
    # (inspirado em GraphQL neighborhood sig.) — dim: NUM_ATOM_TYPES × 2
    NEIGHBORHOOD_SIG = auto()
    # Scores discriminativos de sub-moléculas da biblioteca:
    # confidence, separation, entropy por slot — dim: max_sub_mols × 3
    DISC_CONTEXT     = auto()


class EdgeFeatureSet(Enum):
    """Quais features de aresta incluir. Dimensões calculadas via EdgeTypeRegistry.

    GROUPED usa encoding de 4 dims [is_structural, is_flow, is_pdg, is_dominance]
    em vez de one-hot completo, resolvendo o desequilíbrio onde enlace_transitive
    domina 62% das arestas.
    """
    STRUCTURAL  = auto()   # enlace, sequencia, enlace_transitive
    FLOW        = auto()   # seq, func_entry, branch_*, loop_*, call, exception, data_dep, dominance
    BOTH        = auto()   # todas as camadas (padrão)
    NO_DATA_DEP = auto()   # todas menos data_dep (sem PDG)
    GROUPED     = auto()   # 4-dim: [is_structural, is_flow, is_pdg, is_dominance]


class GraphMode(Enum):
    """Qual representação de grafo usar para treino."""
    FULL     = auto()   # todos os átomos + arestas estruturais + fluxo
    SKELETON = auto()   # apenas nós CONTROL+STRUCTURAL + arestas de fluxo (padrão)


# Configuração principal

@dataclass
class GNNConfig:
    """
    Configuração completa de um experimento GNN. Todos os parâmetros têm defaults
    que representam o modelo completo; para ablations, troque apenas os de interesse.
    """

    # Arquitetura de camadas
    layer_type:   LayerType = LayerType.GIN
    num_layers:   int = 4
    hidden_dim:   int = 64
    dropout:      float = 0.3

    # Jumping Knowledge
    use_jumping_knowledge: bool = True   # False → usa apenas a última camada

    # Pooling
    pooling: List[PoolingType] = field(
        default_factory=lambda: [PoolingType.MEAN, PoolingType.MAX, PoolingType.SUM]
    )

    # Features de nó
    feature_sets: List[FeatureSet] = field(
        default_factory=lambda: [
            FeatureSet.CATEGORY,
            FeatureSet.STRUCTURAL_FLAGS,
            FeatureSet.LINENO,
            FeatureSet.COMPLEXITY_REL,
            FeatureSet.SOFT_COMPLEXITY,
            FeatureSet.LOOP_DEPTH,
        ]
    )

    # Features de aresta
    edge_feature_set: EdgeFeatureSet = EdgeFeatureSet.BOTH

    # Grafo
    graph_mode: GraphMode = GraphMode.FULL

    # Contexto de sub-moléculas
    use_sub_mol_context: bool = True
    sub_mol_context_dim: int = 32
    max_sub_mols: int = 8

    # Features escalares extras
    use_loop_depth:   bool = True    # max_loop_depth como feature escalar
    use_recursion:    bool = True    # has_recursion como feature escalar
    use_path_patterns: bool = False  # padrões de caminhos de controle (Proj. 6)
    path_pattern_dim:  int = 64      # dimensão do vetor de path patterns
    disc_context_dim:  int = 3       # scores por nó: confidence, separation, entropy

    # Sentinela -1 = não forçado; quando >= 0, sobrescreve edge_feature_dim calculado.
    # Usar para compatibilidade com checkpoints de registries antigos.
    _forced_edge_dim: int = -1

    # Quando False, edge_feature_dim retorna 0 e o modelo ignora edge_attr.
    # Útil como baseline ablativo para isolar o delta real das arestas.
    use_edge_features: bool = True

    # Treinamento
    lr:            float = 1e-3
    weight_decay:  float = 1e-4
    epochs:        int = 100
    batch_size:    int = 16
    patience:      int = 15

    # Label Smoothing — distribui `smoothing` para classes vizinhas ordinais.
    # A fronteira O(n)/O(n²) é genuinamente ambígua, então suavização ajuda.
    # smoothing=0.0 → CE puro; smoothing=0.1 → 10% distribuído entre vizinhos.
    use_label_smoothing: bool  = False
    label_smoothing:     float = 0.1

    # Ordinal Loss — penaliza erros proporcionalmente à distância ordinal.
    # O(1) errado como O(n!) é muito pior que O(1) errado como O(log n).
    # ordinal_weight=0 → só CE; ordinal_weight=1 → só penalidade ordinal.
    use_ordinal_loss:  bool  = False
    ordinal_weight:    float = 0.3

    # Contrastive Pre-training — ativa proj_head e pré-treino NT-Xent
    # via TreinadorContrastivo antes do treino supervisionado.
    # Após convergência, proj_head é descartada.
    use_contrastive_pretrain: bool  = False
    contrastive_proj_dim:     int   = 128   # dimensão do espaço de projeção NT-Xent
    contrastive_epochs:       int   = 30
    contrastive_temperature:  float = 0.07  # temperatura SimCLR padrão
    contrastive_lr:           float = 1e-3
    freeze_after_pretrain:    bool  = True  # congela pesos GIN após pré-treino

    # Function Splitter — controla se cada função vira um exemplo separado.
    #
    # use_function_splitter=True : cada função = 1 exemplo (legado).
    # use_function_splitter=False: usa o grafo do arquivo inteiro como 1 exemplo.
    #
    # include_secondary_functions (só quando splitter=True):
    #   True  → inclui todas as funções (legado).
    #   False → inclui apenas a "primária" (maior max_loop_depth; em empate,
    #           a com mais átomos). Reduz ruído de label em helpers/wrappers.
    use_function_splitter:       bool = True
    include_secondary_functions: bool = True

    # Identificação do experimento
    name: str = "default"

    def __post_init__(self):
        if not self.name or self.name == "default":
            self.name = self._auto_name()

    def _auto_name(self) -> str:
        parts = [self.layer_type.name]
        parts.append("JK" if self.use_jumping_knowledge else "noJK")
        pool_str = "+".join(p.name for p in self.pooling)
        parts.append(pool_str)
        feat_str = "+".join(f.name[:4] for f in self.feature_sets)
        parts.append(feat_str)
        if not self.use_sub_mol_context:
            parts.append("noSUBMOL")
        return "_".join(parts)

    # Estimativa conservadora; cresce quando novos tipos de átomo aparecem.
    _NUM_ATOM_TYPES: int = 20

    @property
    def node_feature_dim(self) -> int:
        """Dimensão do vetor de features de nó, calculada dinamicamente."""
        dim = 0
        if FeatureSet.CATEGORY in self.feature_sets:
            dim += 14     # NUM_CATEGORIES
        if FeatureSet.STRUCTURAL_FLAGS in self.feature_sets:
            dim += 4      # is_loop, is_branch, is_function, is_call
        if FeatureSet.LINENO in self.feature_sets:
            dim += 1
        if FeatureSet.COMPLEXITY_REL in self.feature_sets:
            dim += 1
        if FeatureSet.SOFT_COMPLEXITY in self.feature_sets:
            dim += 8
        if FeatureSet.LOOP_DEPTH in self.feature_sets:
            dim += 1
        if FeatureSet.NEIGHBORHOOD_SIG in self.feature_sets:
            # histograma de vizinhos k=1 e k=2 (cada raio = NUM_ATOM_TYPES bins)
            dim += self._NUM_ATOM_TYPES * 2
        if FeatureSet.DISC_CONTEXT in self.feature_sets:
            dim += self.disc_context_dim
        return dim if dim > 0 else 1

    @property
    def edge_feature_dim(self) -> int:
        """Dimensão do vetor de features de aresta, lida do EdgeTypeRegistry.
        Cresce automaticamente quando novos tipos de aresta são registrados."""
        if not self.use_edge_features:
            return 0
        if self.edge_feature_set == EdgeFeatureSet.GROUPED:
            return 4   # fixo: [is_structural, is_flow, is_pdg, is_dominance]
        if self._forced_edge_dim >= 0:   # sentinela: -1 = não forçado
            return self._forced_edge_dim
        try:
            from edge_registry import get_registry
            reg = get_registry()
            if self.edge_feature_set == EdgeFeatureSet.STRUCTURAL:
                return reg.edge_dim(["structural", "transitive"])
            elif self.edge_feature_set == EdgeFeatureSet.FLOW:
                # inclui dominance junto com flow e pdg
                return reg.edge_dim(["flow", "pdg", "dominance"])
            elif self.edge_feature_set == EdgeFeatureSet.NO_DATA_DEP:
                return reg.edge_dim(["structural", "transitive", "flow", "dominance"])
            else:   # BOTH — todas as camadas
                return reg.edge_dim()
        except ImportError:
            try:
                from conversor_grafo import STRUCT_EDGE_TYPES, FLOW_EDGE_TYPES, NUM_EDGE_TYPES
                if self.edge_feature_set == EdgeFeatureSet.STRUCTURAL:
                    return len(STRUCT_EDGE_TYPES)
                elif self.edge_feature_set == EdgeFeatureSet.FLOW:
                    return len(FLOW_EDGE_TYPES)
                else:
                    return NUM_EDGE_TYPES
            except ImportError:
                # Fallback hardcoded: structural=3, flow+pdg=11, no_data_dep=12, both=13
                return {"STRUCTURAL": 3, "FLOW": 11, "NO_DATA_DEP": 12}.get(
                    self.edge_feature_set.name, 13
                )

    @property
    def pooled_dim(self) -> int:
        """Dimensão após pooling (hidden_dim * num_poolings)."""
        return self.hidden_dim * len(self.pooling)

    @property
    def classifier_input_dim(self) -> int:
        """Dimensão de entrada do MLP classificador."""
        dim = self.pooled_dim
        if self.use_sub_mol_context:
            dim += self.sub_mol_context_dim
        if self.use_loop_depth:
            dim += 1
        if self.use_recursion:
            dim += 1
        if self.use_path_patterns:
            dim += self.path_pattern_dim
        return dim

    def to_dict(self) -> dict:
        """Serializa config para dict (para gravar no checkpoint). Enums viram strings."""
        from dataclasses import fields
        from enum import Enum
        d = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, Enum):
                d[f.name] = v.name
            elif isinstance(v, list) and v and isinstance(v[0], Enum):
                d[f.name] = [x.name for x in v]
            else:
                d[f.name] = v
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "GNNConfig":
        """Reconstrói GNNConfig a partir de dict salvo via to_dict().
        Ignora chaves desconhecidas e preenche defaults para campos faltantes."""
        from dataclasses import fields
        enum_classes = {
            "layer_type":          LayerType,
            "edge_feature_set":    EdgeFeatureSet,
            "graph_mode":          GraphMode,
        }
        list_enum_classes = {
            "pooling":             PoolingType,
            "feature_sets":        FeatureSet,
        }
        valid_fields = {f.name for f in fields(cls)}
        kwargs = {}
        for k, v in data.items():
            if k not in valid_fields:
                continue
            if k in enum_classes and isinstance(v, str):
                try:
                    kwargs[k] = enum_classes[k][v]
                except KeyError:
                    pass
            elif k in list_enum_classes and isinstance(v, list):
                cls_e = list_enum_classes[k]
                kwargs[k] = []
                for s in v:
                    try:
                        kwargs[k].append(cls_e[s] if isinstance(s, str) else s)
                    except KeyError:
                        pass
            else:
                kwargs[k] = v
        # Migração: checkpoints antigos gravaram _forced_edge_dim=0 com o
        # significado de "não forçado". Converte 0 → -1 para não forçar edge_dim=0.
        if "_forced_edge_dim" in kwargs and kwargs["_forced_edge_dim"] == 0:
            if not kwargs.get("use_edge_features", True) is False:
                kwargs["_forced_edge_dim"] = -1
        return cls(**kwargs)

    def summary(self) -> str:
        """Resumo legível da configuração."""
        lines = [
            f"Config: {self.name}",
            f"  Layer:      {self.layer_type.name} x{self.num_layers} (H={self.hidden_dim})",
            f"  JK:         {self.use_jumping_knowledge}",
            f"  Pooling:    {[p.name for p in self.pooling]}",
            f"  Features:   {[f.name for f in self.feature_sets]}",
            f"  Node dim:   {self.node_feature_dim}",
            f"  Edge dim:   {self.edge_feature_dim}",
            f"  SubMol:     {self.use_sub_mol_context}",
            f"  Graph mode: {self.graph_mode.name}",
            f"  Classifier: {self.classifier_input_dim} → 8",
        ]
        return "\n".join(lines)


# Extração de features

_CATEGORY_LIST = [
    "ACCESS","COMPARATOR","COMPREHENSION","CONTROL","CTX","DATA_FLOW",
    "IMPORT","LITERAL","LOGICAL","OPERATION","OPERATOR","STATEMENT",
    "STRUCTURAL","UNKNOWN",
]
_CATEGORY_INDEX = {cat: i for i, cat in enumerate(_CATEGORY_LIST)}
_LOOP_TYPES     = frozenset({"For","While","AsyncFor"})
_BRANCH_TYPES   = frozenset({"If","Match","IfExp"})
_FUNCTION_TYPES = frozenset({"FunctionDef","AsyncFunctionDef","Lambda"})
_CALL_TYPES     = frozenset({"Call"})


def atom_to_features(atom: dict, max_lineno: int,
                     config: GNNConfig,
                     neigh_sigs: dict = None,
                     atom_vocab: list = None) -> list:
    """
    Converte um átomo em vetor de features conforme a GNNConfig.

    Args:
        atom       : dicionário de átomo (do mol.json)
        max_lineno : maior lineno no código (para normalização)
        config     : GNNConfig determinando quais features incluir
        neigh_sigs : dict {atom_id: {"k1": ..., "k2": ...}}; None → NEIGHBORHOOD_SIG retorna zeros
        atom_vocab : lista ordenada de tipos de átomo para NEIGHBORHOOD_SIG

    Returns:
        Lista de floats com dimensão = config.node_feature_dim
    """
    cat   = atom.get("category", "UNKNOWN")
    atype = atom.get("type", "")
    lineno = atom.get("properties", {}).get("lineno") or 0
    feat: list = []

    if FeatureSet.CATEGORY in config.feature_sets:
        onehot = [0.0] * 14
        onehot[_CATEGORY_INDEX.get(cat, _CATEGORY_INDEX["UNKNOWN"])] = 1.0
        feat.extend(onehot)

    if FeatureSet.STRUCTURAL_FLAGS in config.feature_sets:
        feat.extend([
            1.0 if atype in _LOOP_TYPES     else 0.0,
            1.0 if atype in _BRANCH_TYPES   else 0.0,
            1.0 if atype in _FUNCTION_TYPES else 0.0,
            1.0 if atype in _CALL_TYPES     else 0.0,
        ])

    if FeatureSet.LINENO in config.feature_sets:
        feat.append(float(lineno) / max(max_lineno, 1))

    if FeatureSet.COMPLEXITY_REL in config.feature_sets:
        feat.append(1.0 if atom.get("complexity_relevant") else 0.0)

    if FeatureSet.SOFT_COMPLEXITY in config.feature_sets:
        soft = atom.get("soft_complexity")
        if soft and len(soft) == 8:
            feat.extend(soft)
        else:
            feat.extend([1.0 / 8] * 8)

    if FeatureSet.LOOP_DEPTH in config.feature_sets:
        feat.append(float(atom.get("loop_depth", 0)) / 6.0)

    # Neighborhood Signatures: histograma de vizinhos k=1 e k=2
    if FeatureSet.NEIGHBORHOOD_SIG in config.feature_sets:
        target_dim = config._NUM_ATOM_TYPES * 2
        if neigh_sigs is not None and atom_vocab:
            try:
                from leitor_vizinhanca import neighborhood_sig_to_vector
                vec = neighborhood_sig_to_vector(
                    atom["id"], neigh_sigs, atom_vocab
                )
                # Pad/truncate até target_dim
                if len(vec) < target_dim:
                    vec = vec + [0.0] * (target_dim - len(vec))
                elif len(vec) > target_dim:
                    vec = vec[:target_dim]
                feat.extend(vec)
            except ImportError:
                feat.extend([0.0] * target_dim)
        else:
            # Sem dados de vizinhança — zeros para manter invariância de dimensão
            feat.extend([0.0] * target_dim)

    # Discriminative Context: lê scores da BibliotecaMolecular injetados em mol_to_data.
    # atom["disc_context"] (se presente) é dict com confidence, separation, entropy.
    if FeatureSet.DISC_CONTEXT in config.feature_sets:
        target_dim = config.disc_context_dim
        disc = atom.get("disc_context")
        if isinstance(disc, dict):
            feat.append(float(disc.get("confidence", 0.0)))
            feat.append(float(disc.get("separation", 0.0)))
            # entropy invertida: 0=puro, 1=incerto → inverte para valor alto = mais informativo
            feat.append(1.0 - float(disc.get("entropy", 1.0)))
        else:
            feat.extend([0.0] * target_dim)

    return feat if feat else [0.0]


def edge_to_features(edge_type: str, config: GNNConfig) -> list:
    """
    Converte tipo de aresta em vetor de features conforme a GNNConfig.
    Usa EdgeTypeRegistry quando disponível; dimensão cresce automaticamente.

    GROUPED retorna vetor de 4 dims [is_structural, is_flow, is_pdg, is_dominance],
    resolvendo o desequilíbrio de frequência do one-hot (enlace_transitive = 62%).
    """
    # GROUPED: 4-dim baseado na camada semântica da aresta
    if config.edge_feature_set == EdgeFeatureSet.GROUPED:
        layer = None
        try:
            from edge_registry import get_registry
            meta = get_registry().get_edge_meta(edge_type)
            if meta is not None:
                layer = meta.layer
        except ImportError:
            pass
        if layer is None:
            try:
                from edge_registry import _infer_layer
                layer = _infer_layer(edge_type)
            except (ImportError, Exception):
                # Heurística inline sem dependências externas
                if "transitive" in edge_type:
                    layer = "transitive"
                elif edge_type.startswith(("enlace", "sequencia")):
                    layer = "structural"
                elif edge_type.startswith("data"):
                    layer = "pdg"
                elif edge_type.startswith(("dom", "post_dom")):
                    layer = "dominance"
                else:
                    layer = "flow"
        return [
            1.0 if layer in ("structural", "transitive") else 0.0,  # is_structural
            1.0 if layer == "flow"                        else 0.0,  # is_flow
            1.0 if layer == "pdg"                         else 0.0,  # is_pdg
            1.0 if layer == "dominance"                   else 0.0,  # is_dominance
        ]

    try:
        from edge_registry import get_registry
        reg = get_registry()
        if config.edge_feature_set == EdgeFeatureSet.STRUCTURAL:
            layers = ["structural", "transitive"]
        elif config.edge_feature_set == EdgeFeatureSet.FLOW:
            layers = ["flow", "pdg", "dominance"]
        elif config.edge_feature_set == EdgeFeatureSet.NO_DATA_DEP:
            layers = ["structural", "transitive", "flow", "dominance"]
        else:
            layers = None   # todas as camadas
        return reg.edge_feature_vector(edge_type, layers)
    except ImportError:
        pass

    # Fallback sem edge_registry
    try:
        from conversor_grafo import STRUCT_EDGE_TYPES as _STRUCT_TYPES
        from conversor_grafo import FLOW_EDGE_TYPES   as _FLOW_TYPES
        from conversor_grafo import ALL_EDGE_TYPES    as _ALL_TYPES
    except ImportError:
        _STRUCT_TYPES = ["enlace", "sequencia", "enlace_transitive"]
        _FLOW_TYPES   = ["seq","func_entry","branch_true","branch_false",
                         "loop_entry","loop_back","loop_exit","call","exception","data_dep"]
        _ALL_TYPES    = _STRUCT_TYPES + _FLOW_TYPES

    if config.edge_feature_set == EdgeFeatureSet.STRUCTURAL:
        types = _STRUCT_TYPES
    elif config.edge_feature_set == EdgeFeatureSet.FLOW:
        types = _FLOW_TYPES
    else:
        types = _ALL_TYPES

    feat = [0.0] * len(types)
    if edge_type in types:
        feat[types.index(edge_type)] = 1.0
    return feat


# Factory

def build_model(config: GNNConfig):
    """Constrói ComplexityGNNModular a partir da GNNConfig fornecida."""
    import torch.nn as nn

    # Import dinâmico para não quebrar em ambientes sem torch
    from gnn_model_modular import ComplexityGNNModular
    return ComplexityGNNModular(config)


# Experimentos pré-definidos

def _all_features() -> list:
    """Features completas (referência para ablações)."""
    return [
        FeatureSet.CATEGORY, FeatureSet.STRUCTURAL_FLAGS,
        FeatureSet.LINENO, FeatureSet.COMPLEXITY_REL,
        FeatureSet.SOFT_COMPLEXITY, FeatureSet.LOOP_DEPTH,
    ]


def experimentos_ablacao() -> dict:
    """
    Retorna dicionário de GNNConfig para estudo ablativo exaustivo.

    Cada configuração varia exatamente um componente em relação ao modelo
    completo, isolando a contribuição individual de cada decisão. Grupos:
      A) Features de nó
      B) Pooling
      C) Arquitetura (tipo de camada, JK, MLP)
      D) Arestas
      E) Features extras (loop_depth, recursion, sub_mol)
      F) Novos projetos (neighborhood_sig, path_patterns, contrastive)

    Para rodar apenas um grupo:
      python treino.py --ablacao --ablacao-exp pool_mean pool_max pool_att
    """
    F = _all_features()

    return {
        # REFERÊNCIA
        "full": GNNConfig(name="full"),

        # A) Features de nó
        "feat_only_category": GNNConfig(
            feature_sets=[FeatureSet.CATEGORY],
            name="feat_only_category"
        ),
        "feat_no_soft_complexity": GNNConfig(
            feature_sets=[FeatureSet.CATEGORY, FeatureSet.STRUCTURAL_FLAGS,
                          FeatureSet.LINENO, FeatureSet.COMPLEXITY_REL,
                          FeatureSet.LOOP_DEPTH],
            name="feat_no_soft_complexity"
        ),
        "feat_no_structural_flags": GNNConfig(
            feature_sets=[FeatureSet.CATEGORY, FeatureSet.LINENO,
                          FeatureSet.COMPLEXITY_REL, FeatureSet.SOFT_COMPLEXITY,
                          FeatureSet.LOOP_DEPTH],
            name="feat_no_structural_flags"
        ),
        "feat_no_lineno": GNNConfig(
            feature_sets=[FeatureSet.CATEGORY, FeatureSet.STRUCTURAL_FLAGS,
                          FeatureSet.COMPLEXITY_REL, FeatureSet.SOFT_COMPLEXITY,
                          FeatureSet.LOOP_DEPTH],
            name="feat_no_lineno"
        ),
        "feat_no_loop_depth": GNNConfig(
            feature_sets=[FeatureSet.CATEGORY, FeatureSet.STRUCTURAL_FLAGS,
                          FeatureSet.LINENO, FeatureSet.COMPLEXITY_REL,
                          FeatureSet.SOFT_COMPLEXITY],
            name="feat_no_loop_depth"
        ),
        # Proj. 2: Neighborhood Signatures
        "feat_neighborhood_sig": GNNConfig(
            feature_sets=F + [FeatureSet.NEIGHBORHOOD_SIG],
            name="feat_neighborhood_sig"
        ),
        "feat_neigh_only": GNNConfig(
            feature_sets=[FeatureSet.CATEGORY, FeatureSet.NEIGHBORHOOD_SIG],
            name="feat_neigh_only"
        ),

        # B) Pooling
        "pool_mean": GNNConfig(
            pooling=[PoolingType.MEAN],
            name="pool_mean"
        ),
        "pool_max": GNNConfig(
            pooling=[PoolingType.MAX],
            name="pool_max"
        ),
        "pool_sum": GNNConfig(
            pooling=[PoolingType.SUM],
            name="pool_sum"
        ),
        "pool_att": GNNConfig(
            pooling=[PoolingType.ATT],
            name="pool_att"
        ),
        "pool_mean_max": GNNConfig(
            pooling=[PoolingType.MEAN, PoolingType.MAX],
            name="pool_mean_max"
        ),
        "pool_mean_sum": GNNConfig(
            pooling=[PoolingType.MEAN, PoolingType.SUM],
            name="pool_mean_sum"
        ),
        "pool_mean_att": GNNConfig(
            pooling=[PoolingType.MEAN, PoolingType.ATT],
            name="pool_mean_att"
        ),
        "pool_mean_max_att": GNNConfig(
            pooling=[PoolingType.MEAN, PoolingType.MAX, PoolingType.ATT],
            name="pool_mean_max_att"
        ),

        # C) Arquitetura
        "arch_gcn": GNNConfig(layer_type=LayerType.GCN, name="arch_gcn"),
        "arch_gat": GNNConfig(layer_type=LayerType.GAT, name="arch_gat"),
        "arch_sage": GNNConfig(layer_type=LayerType.SAGE, name="arch_sage"),
        "arch_no_jk": GNNConfig(
            use_jumping_knowledge=False, name="arch_no_jk"
        ),
        "arch_2layers": GNNConfig(num_layers=2, name="arch_2layers"),
        "arch_6layers": GNNConfig(num_layers=6, name="arch_6layers"),
        "arch_hidden32": GNNConfig(hidden_dim=32,  name="arch_hidden32"),
        "arch_hidden128": GNNConfig(hidden_dim=128, name="arch_hidden128"),
        # GAT sem JK — combinação comum em benchmarks
        "arch_gat_no_jk": GNNConfig(
            layer_type=LayerType.GAT,
            use_jumping_knowledge=False,
            name="arch_gat_no_jk"
        ),

        # D) Arestas
        "edge_struct_only": GNNConfig(
            edge_feature_set=EdgeFeatureSet.STRUCTURAL,
            name="edge_struct_only"
        ),
        "edge_flow_only": GNNConfig(
            edge_feature_set=EdgeFeatureSet.FLOW,
            name="edge_flow_only"
        ),
        "edge_no_data_dep": GNNConfig(
            edge_feature_set=EdgeFeatureSet.NO_DATA_DEP,
            name="edge_no_data_dep"
        ),
        "graph_full_mode": GNNConfig(
            graph_mode=GraphMode.FULL,
            name="graph_full_mode"
        ),

        # E) Contexto e escalares
        "ctx_no_sub_mol": GNNConfig(
            use_sub_mol_context=False,
            name="ctx_no_sub_mol"
        ),
        "ctx_no_recursion": GNNConfig(
            use_recursion=False,
            name="ctx_no_recursion"
        ),
        "ctx_no_scalars": GNNConfig(
            use_loop_depth=False, use_recursion=False,
            name="ctx_no_scalars"
        ),
        "ctx_no_extras": GNNConfig(
            use_sub_mol_context=False,
            use_loop_depth=False,
            use_recursion=False,
            name="ctx_no_extras"
        ),

        # F) Novos projetos
        "proj_path_patterns": GNNConfig(
            use_path_patterns=True,
            name="proj_path_patterns"
        ),
        "proj_path_patterns_neigh": GNNConfig(
            feature_sets=F + [FeatureSet.NEIGHBORHOOD_SIG],
            use_path_patterns=True,
            name="proj_path_patterns_neigh"
        ),
        # Proj. 1: Contrastive Pre-training
        "proj_contrastive": GNNConfig(
            use_contrastive_pretrain=True,
            contrastive_epochs=30,
            freeze_after_pretrain=True,
            name="proj_contrastive"
        ),
        "proj_contrastive_no_freeze": GNNConfig(
            use_contrastive_pretrain=True,
            contrastive_epochs=30,
            freeze_after_pretrain=False,
            name="proj_contrastive_no_freeze"
        ),
        # Todos os novos projetos + melhor pooling
        "proj_all_new": GNNConfig(
            feature_sets=F + [FeatureSet.NEIGHBORHOOD_SIG],
            pooling=[PoolingType.MEAN, PoolingType.MAX, PoolingType.ATT],
            use_path_patterns=True,
            use_contrastive_pretrain=True,
            contrastive_epochs=30,
            name="proj_all_new"
        ),

        # G) Config ótima — baseada em resultados: max_pool + flow_edges + full_graph + no_JK
        "optimal": GNNConfig(
            pooling=[PoolingType.MAX],
            edge_feature_set=EdgeFeatureSet.FLOW,
            graph_mode=GraphMode.FULL,
            use_jumping_knowledge=False,
            name="optimal"
        ),
        "opt_no_max_pool": GNNConfig(
            pooling=[PoolingType.MEAN, PoolingType.SUM],
            edge_feature_set=EdgeFeatureSet.FLOW,
            graph_mode=GraphMode.FULL,
            use_jumping_knowledge=False,
            name="opt_no_max_pool"
        ),
        "opt_att_pool": GNNConfig(
            pooling=[PoolingType.ATT],
            edge_feature_set=EdgeFeatureSet.FLOW,
            graph_mode=GraphMode.FULL,
            use_jumping_knowledge=False,
            name="opt_att_pool"
        ),
        "opt_att_max_pool": GNNConfig(
            pooling=[PoolingType.ATT, PoolingType.MAX],
            edge_feature_set=EdgeFeatureSet.FLOW,
            graph_mode=GraphMode.FULL,
            use_jumping_knowledge=False,
            name="opt_att_max_pool"
        ),
        "opt_no_full_graph": GNNConfig(
            pooling=[PoolingType.MAX],
            edge_feature_set=EdgeFeatureSet.FLOW,
            graph_mode=GraphMode.SKELETON,
            use_jumping_knowledge=False,
            name="opt_no_full_graph"
        ),
        "opt_with_jk": GNNConfig(
            pooling=[PoolingType.MAX],
            edge_feature_set=EdgeFeatureSet.FLOW,
            graph_mode=GraphMode.FULL,
            use_jumping_knowledge=True,
            name="opt_with_jk"
        ),
        "opt_no_sub_mol": GNNConfig(
            pooling=[PoolingType.MAX],
            edge_feature_set=EdgeFeatureSet.FLOW,
            graph_mode=GraphMode.FULL,
            use_jumping_knowledge=False,
            use_sub_mol_context=False,
            name="opt_no_sub_mol"
        ),

        # H) Label Smoothing
        "smooth_01": GNNConfig(
            pooling=[PoolingType.MAX],
            edge_feature_set=EdgeFeatureSet.FLOW,
            graph_mode=GraphMode.FULL,
            use_jumping_knowledge=False,
            use_label_smoothing=True,
            label_smoothing=0.1,
            name="smooth_01"
        ),
        "smooth_005": GNNConfig(
            pooling=[PoolingType.MAX],
            edge_feature_set=EdgeFeatureSet.FLOW,
            graph_mode=GraphMode.FULL,
            use_jumping_knowledge=False,
            use_label_smoothing=True,
            label_smoothing=0.05,
            name="smooth_005"
        ),
        "smooth_02": GNNConfig(
            pooling=[PoolingType.MAX],
            edge_feature_set=EdgeFeatureSet.FLOW,
            graph_mode=GraphMode.FULL,
            use_jumping_knowledge=False,
            use_label_smoothing=True,
            label_smoothing=0.2,
            name="smooth_02"
        ),

        # I) Ordinal Loss
        "ordinal_w02": GNNConfig(
            pooling=[PoolingType.MAX],
            edge_feature_set=EdgeFeatureSet.FLOW,
            graph_mode=GraphMode.FULL,
            use_jumping_knowledge=False,
            use_ordinal_loss=True,
            ordinal_weight=0.2,
            name="ordinal_w02"
        ),
        "ordinal_w03": GNNConfig(
            pooling=[PoolingType.MAX],
            edge_feature_set=EdgeFeatureSet.FLOW,
            graph_mode=GraphMode.FULL,
            use_jumping_knowledge=False,
            use_ordinal_loss=True,
            ordinal_weight=0.3,
            name="ordinal_w03"
        ),
        "ordinal_w04": GNNConfig(
            pooling=[PoolingType.MAX],
            edge_feature_set=EdgeFeatureSet.FLOW,
            graph_mode=GraphMode.FULL,
            use_jumping_knowledge=False,
            use_ordinal_loss=True,
            ordinal_weight=0.4,
            name="ordinal_w04"
        ),

        # J) Combinações
        "smooth_ordinal": GNNConfig(
            pooling=[PoolingType.MAX],
            edge_feature_set=EdgeFeatureSet.FLOW,
            graph_mode=GraphMode.FULL,
            use_jumping_knowledge=False,
            use_label_smoothing=True,
            label_smoothing=0.1,
            use_ordinal_loss=True,
            ordinal_weight=0.3,
            name="smooth_ordinal"
        ),
        "opt_full_combo": GNNConfig(
            pooling=[PoolingType.ATT, PoolingType.MAX],
            edge_feature_set=EdgeFeatureSet.FLOW,
            graph_mode=GraphMode.FULL,
            use_jumping_knowledge=False,
            use_label_smoothing=True,
            label_smoothing=0.1,
            use_ordinal_loss=True,
            ordinal_weight=0.3,
            name="opt_full_combo"
        ),

        # K) optimal_v2 — combinação dos melhores achados da 2a ablação.
        # Baseado em: opt_with_jk (0.7243) + no_sub_mol (+0.5%) + ordinal_w03
        # (+0.5%) + smooth_005 (+0.3%). JK=True, sub_mol=False, smooth=0.05 + ordinal=0.3.
        "optimal_v2": GNNConfig(
            pooling=[PoolingType.MAX],
            edge_feature_set=EdgeFeatureSet.FLOW,
            graph_mode=GraphMode.FULL,
            use_jumping_knowledge=True,
            use_sub_mol_context=False,
            use_ordinal_loss=True,
            ordinal_weight=0.3,
            use_label_smoothing=True,
            label_smoothing=0.05,
            name="optimal_v2"
        ),
        "optimal_v2_att": GNNConfig(
            pooling=[PoolingType.ATT, PoolingType.MAX],
            edge_feature_set=EdgeFeatureSet.FLOW,
            graph_mode=GraphMode.FULL,
            use_jumping_knowledge=True,
            use_sub_mol_context=False,
            use_ordinal_loss=True,
            ordinal_weight=0.3,
            use_label_smoothing=True,
            label_smoothing=0.05,
            name="optimal_v2_att"
        ),
        "optimal_v2_no_ordinal": GNNConfig(
            pooling=[PoolingType.MAX],
            edge_feature_set=EdgeFeatureSet.FLOW,
            graph_mode=GraphMode.FULL,
            use_jumping_knowledge=True,
            use_sub_mol_context=False,
            use_label_smoothing=True,
            label_smoothing=0.05,
            name="optimal_v2_no_ordinal"
        ),
        "optimal_v2_no_smooth": GNNConfig(
            pooling=[PoolingType.MAX],
            edge_feature_set=EdgeFeatureSet.FLOW,
            graph_mode=GraphMode.FULL,
            use_jumping_knowledge=True,
            use_sub_mol_context=False,
            use_ordinal_loss=True,
            ordinal_weight=0.3,
            name="optimal_v2_no_smooth"
        ),

        # M) Discriminative Context (Proj. 3) e diagnóstico de redundância

        # Sem SOFT_COMPLEXITY mas COM sub_mol — testa redundância.
        # Hipótese: se performar ~0.70, confirma que sub_mol e SOFT_COMPLEXITY são redundantes.
        "opt_no_soft_with_submol": GNNConfig(
            feature_sets=[FeatureSet.CATEGORY, FeatureSet.STRUCTURAL_FLAGS,
                          FeatureSet.LINENO, FeatureSet.COMPLEXITY_REL,
                          FeatureSet.LOOP_DEPTH],
            pooling=[PoolingType.MAX],
            edge_feature_set=EdgeFeatureSet.FLOW,
            graph_mode=GraphMode.FULL,
            use_jumping_knowledge=False,
            use_sub_mol_context=True,
            name="opt_no_soft_with_submol"
        ),
        # Testa se scores discriminativos da BibliotecaMolecular agregam sinal além de SOFT_COMPLEXITY.
        "feat_disc_context": GNNConfig(
            feature_sets=F + [FeatureSet.DISC_CONTEXT],
            pooling=[PoolingType.MAX],
            edge_feature_set=EdgeFeatureSet.FLOW,
            graph_mode=GraphMode.FULL,
            use_jumping_knowledge=False,
            name="feat_disc_context"
        ),
        # Testa se disc scores podem substituir SOFT_COMPLEXITY.
        "feat_disc_no_soft": GNNConfig(
            feature_sets=[FeatureSet.CATEGORY, FeatureSet.STRUCTURAL_FLAGS,
                          FeatureSet.LINENO, FeatureSet.COMPLEXITY_REL,
                          FeatureSet.LOOP_DEPTH, FeatureSet.DISC_CONTEXT],
            pooling=[PoolingType.MAX],
            edge_feature_set=EdgeFeatureSet.FLOW,
            graph_mode=GraphMode.FULL,
            use_jumping_knowledge=False,
            name="feat_disc_no_soft"
        ),

        # N) optimal_v3 — baseado em opt_att_max_pool (0.7135) e ordinal_w04 (0.7133),
        # com sub_mol_context desativado por não ajudar.
        "optimal_v3": GNNConfig(
            pooling=[PoolingType.ATT, PoolingType.MAX],
            edge_feature_set=EdgeFeatureSet.FLOW,
            graph_mode=GraphMode.FULL,
            use_jumping_knowledge=False,
            use_sub_mol_context=False,
            use_ordinal_loss=True,
            ordinal_weight=0.4,
            use_label_smoothing=True,
            label_smoothing=0.05,
            name="optimal_v3"
        ),

        # L) optimal_v2 com sub_mol_context ativado.
        # Na ablação anterior sub_mol_context prejudicou (seen_count=0, votos vazios).
        # Após repropagate_evidence, as sub-moléculas têm distribuições reais.
        # IMPORTANTE: rode `python treino.py repropagate` antes de testar.
        "optimal_v2_with_sub_mol": GNNConfig(
            pooling=[PoolingType.MAX],
            edge_feature_set=EdgeFeatureSet.FLOW,
            graph_mode=GraphMode.FULL,
            use_jumping_knowledge=True,
            use_sub_mol_context=True,
            use_ordinal_loss=True,
            ordinal_weight=0.3,
            use_label_smoothing=True,
            label_smoothing=0.05,
            name="optimal_v2_with_sub_mol"
        ),
        "edge_none": GNNConfig(
            use_edge_features=False,
            name="edge_none"
        ),
        "edge_flow_pdg": GNNConfig(
            edge_feature_set=EdgeFeatureSet.FLOW,
            name="edge_flow_pdg"
        ),

        # D2) GROUPED — 4-dim por grupo semântico em vez de one-hot completo.
        # Resolve desequilíbrio: enlace_transitive ocupa 62% das arestas no one-hot.
        "edge_grouped": GNNConfig(
            edge_feature_set=EdgeFeatureSet.GROUPED,
            name="edge_grouped"
        ),
        "edge_grouped_full": GNNConfig(
            edge_feature_set=EdgeFeatureSet.GROUPED,
            graph_mode=GraphMode.FULL,
            name="edge_grouped_full"
        ),
        # GROUPED na config ótima — mede se encoding compacto supera one-hot em cenário otimizado.
        "edge_grouped_optimal": GNNConfig(
            pooling=[PoolingType.MAX],
            edge_feature_set=EdgeFeatureSet.GROUPED,
            graph_mode=GraphMode.FULL,
            use_jumping_knowledge=False,
            name="edge_grouped_optimal"
        ),
    }


def grupos_ablacao() -> dict:
    """
    Agrupa os experimentos por tema para execução seletiva.

    Uso:
      grupos = grupos_ablacao()
      exps = {k: experimentos_ablacao()[k] for k in grupos["pooling"]}
    """
    return {
        "features":     ["full", "feat_only_category", "feat_no_soft_complexity",
                         "feat_no_structural_flags", "feat_no_lineno",
                         "feat_no_loop_depth", "feat_neighborhood_sig",
                         "feat_neigh_only"],
        "pooling":      ["full", "pool_mean", "pool_max", "pool_sum", "pool_att",
                         "pool_mean_max", "pool_mean_sum", "pool_mean_att",
                         "pool_mean_max_att"],
        "arquitetura":  ["full", "arch_gcn", "arch_gat", "arch_sage",
                         "arch_no_jk", "arch_2layers", "arch_6layers",
                         "arch_hidden32", "arch_hidden128", "arch_gat_no_jk"],
        "arestas":      ["full", "edge_struct_only", "edge_flow_only",
                         "edge_no_data_dep", "graph_full_mode",
                         "edge_none", "edge_flow_pdg",
                         "edge_grouped", "edge_grouped_full", "edge_grouped_optimal"],
        "contexto":     ["full", "ctx_no_sub_mol", "ctx_no_recursion",
                         "ctx_no_scalars", "ctx_no_extras"],
        "projetos":     ["full", "proj_path_patterns", "proj_path_patterns_neigh",
                         "proj_contrastive", "proj_contrastive_no_freeze",
                         "proj_all_new"],
        "otimo":        ["optimal", "opt_no_max_pool", "opt_att_pool",
                         "opt_att_max_pool", "opt_no_full_graph", "opt_with_jk",
                         "opt_no_sub_mol"],
        "smoothing":    ["optimal", "smooth_005", "smooth_01", "smooth_02"],
        "ordinal":      ["optimal", "ordinal_w02", "ordinal_w03", "ordinal_w04"],
        "combinacoes":  ["optimal", "smooth_ordinal", "opt_full_combo"],
        "v2":           ["optimal", "opt_with_jk", "opt_no_sub_mol",
                         "optimal_v2", "optimal_v2_att",
                         "optimal_v2_no_ordinal", "optimal_v2_no_smooth",
                         "optimal_v2_with_sub_mol"],
        "diagnostico":  ["optimal", "opt_no_soft_with_submol",
                         "feat_disc_context", "feat_disc_no_soft",
                         "optimal_v3"],
        "teste":        ["opt_att_pool"]
    }


if __name__ == "__main__":
    print("=== Configurações disponíveis para estudo ablativo ===\n")
    exps = experimentos_ablacao()
    for name, cfg in exps.items():
        print(cfg.summary())
        print()
