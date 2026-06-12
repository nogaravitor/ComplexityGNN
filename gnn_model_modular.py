"""
GNN Modular: arquitetura de complexidade computacional configurável via GNNConfig.

Todos os componentes são trocáveis sem reescrever código:
  - Tipo de camada: GIN, GCN, GAT, SAGE
  - Pooling: MEAN, MAX, SUM, ATT (qualquer combinação)
  - Features: categoria, flags estruturais, lineno, soft complexity
  - Jumping Knowledge, Sub-molecule context, loop depth, recursão

Para estudo científico, use gnn_config.experimentos_ablacao().
"""
__version__ = "3.0"

import os
import json
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
try:
    from torch_geometric.loader import DataLoader
except ImportError:
    from torch_geometric.data import DataLoader

from torch_geometric.nn import (
    GINEConv, GCNConv, GATConv, SAGEConv,
    global_mean_pool, global_max_pool, global_add_pool,
    GlobalAttention, BatchNorm,
)

from gnn_config import (
    GNNConfig, LayerType, PoolingType, FeatureSet, GraphMode,
    atom_to_features, edge_to_features,
)


def _torch_save_atomic(obj: dict, path: str) -> None:
    """
    Salva checkpoint de forma atômica: escreve em arquivo temporário e renomeia.

    Necessário porque OneDrive (e outros sync em tempo real) tenta ler o arquivo
    enquanto o PyTorch ainda escreve o ZIP interno, causando:
      RuntimeError: [enforce fail at inline_container.cc:603] unexpected pos

    os.replace() é atômico no Windows para o mesmo volume, impedindo
    que o sync veja o arquivo até a escrita estar 100% completa.
    """
    import tempfile
    dir_  = os.path.dirname(os.path.abspath(path))
    os.makedirs(dir_, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(suffix=".pt.tmp", dir=dir_)
    os.close(fd)
    try:
        torch.save(obj, tmp_path)
        os.replace(tmp_path, path)   # atômico — OneDrive não interfere
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
NUM_CLASSES = 8   # O(1)..O(n!)

# Label Smoothing ordinal

class OrdinalLabelSmoothingLoss(nn.Module):
    """
    Cross-Entropy com suavização ordinal de labels.

    Em vez de one-hot duro, distribui uma fração `smoothing` do peso para as
    classes vizinhas na escala ordinal (O(1) < O(log n) < ... < O(n!)).
    Útil porque a fronteira entre classes adjacentes é genuinamente ambígua.

    Exemplo com smoothing=0.1, classe O(n²) (idx=4):
      P_alvo = [0, 0, 0, 0.05, 0.90, 0.05, 0, 0]

    class_weights: tensor opcional de pesos por classe (para desbalanceamento).
    """

    def __init__(self, num_classes: int = NUM_CLASSES,
                 smoothing: float = 0.1,
                 class_weights: torch.Tensor = None):
        super().__init__()
        self.num_classes    = num_classes
        self.smoothing      = smoothing
        self.class_weights  = class_weights

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """logits: (B, num_classes); targets: (B,) — índices inteiros das classes."""
        B   = logits.size(0)
        eps = self.smoothing / 2.0   # metade para cada vizinho

        with torch.no_grad():
            soft = torch.zeros_like(logits)
            soft.scatter_(1, targets.view(-1, 1), 1.0)

            mask_lo = targets > 0
            if mask_lo.any():
                lo_idx = (targets - 1).clamp(min=0)
                soft[mask_lo, lo_idx[mask_lo]] += eps
                soft[mask_lo, targets[mask_lo]] -= eps

            mask_hi = targets < (self.num_classes - 1)
            if mask_hi.any():
                hi_idx = (targets + 1).clamp(max=self.num_classes - 1)
                soft[mask_hi, hi_idx[mask_hi]] += eps
                soft[mask_hi, targets[mask_hi]] -= eps

        log_probs = F.log_softmax(logits, dim=-1)

        if self.class_weights is not None:
            w = self.class_weights[targets]
            loss_per = -(soft * log_probs).sum(dim=-1) * w
            return loss_per.sum() / max(w.sum().item(), 1e-8)
        else:
            return -(soft * log_probs).sum(dim=-1).mean()


# Ordinal Loss

class OrdinalLoss(nn.Module):
    """
    Combina Cross-Entropy com penalidade ordinal proporcional ao erro de distância.

    Loss = (1 - w) * CE(logits, targets) + w * mean(|pred_rank - true_rank|)

    Confundir O(n) com O(n²) é ruim; confundir O(1) com O(n!) é muito pior.
    O penalizador usa probabilidades suavizadas (não argmax) para ser diferenciável.

    ordinal_weight: 0.0 → CE puro; 1.0 → só penalidade ordinal (use 0.2-0.4).
    """

    def __init__(self, num_classes: int = NUM_CLASSES,
                 ordinal_weight: float = 0.3,
                 class_weights: torch.Tensor = None):
        super().__init__()
        self.num_classes   = num_classes
        self.ordinal_weight = ordinal_weight
        self.ce = nn.CrossEntropyLoss(weight=class_weights, reduction="mean")

        # Escala de ranks normalizada para [0, 1]
        ranks = torch.arange(num_classes, dtype=torch.float) / max(num_classes - 1, 1)
        self.register_buffer("ranks", ranks)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = self.ce(logits, targets)

        # Rank esperado segundo a distribuição prevista (expectativa diferenciável)
        probs       = F.softmax(logits, dim=-1)
        pred_rank   = (probs * self.ranks).sum(dim=-1)
        true_rank   = self.ranks[targets]
        ordinal_loss = (pred_rank - true_rank).abs().mean()

        return (1 - self.ordinal_weight) * ce_loss + self.ordinal_weight * ordinal_loss


def build_criterion(config, class_weights: torch.Tensor = None):
    """
    Constrói o critério de loss a partir da GNNConfig.

    Prioridade:
      1. use_ordinal_loss=True → OrdinalLoss (inclui CE internamente)
      2. use_label_smoothing=True → OrdinalLabelSmoothingLoss
      3. Fallback → CrossEntropyLoss com class_weights

    Se ambos forem True, usa OrdinalLabelSmoothingLoss como CE interna do OrdinalLoss.
    """
    has_smoothing = getattr(config, "use_label_smoothing", False)
    has_ordinal   = getattr(config, "use_ordinal_loss",   False)

    if has_ordinal:
        if has_smoothing:
            inner = OrdinalLabelSmoothingLoss(
                smoothing=getattr(config, "label_smoothing", 0.1),
                class_weights=class_weights,
            )
            class _CombinedLoss(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.inner = inner
                    ow = getattr(config, "ordinal_weight", 0.3)
                    self.ow    = ow
                    nc = NUM_CLASSES
                    ranks = torch.arange(nc, dtype=torch.float) / max(nc - 1, 1)
                    self.register_buffer("ranks", ranks)
                def forward(self, logits, targets):
                    ce_loss  = self.inner(logits, targets)
                    probs    = F.softmax(logits, dim=-1)
                    pred_r   = (probs * self.ranks).sum(dim=-1)
                    true_r   = self.ranks[targets]
                    ord_loss = (pred_r - true_r).abs().mean()
                    return (1 - self.ow) * ce_loss + self.ow * ord_loss
            return _CombinedLoss()
        return OrdinalLoss(
            ordinal_weight=getattr(config, "ordinal_weight", 0.3),
            class_weights=class_weights,
        )
    if has_smoothing:
        return OrdinalLabelSmoothingLoss(
            smoothing=getattr(config, "label_smoothing", 0.1),
            class_weights=class_weights,
        )
    return nn.CrossEntropyLoss(
        weight=class_weights,
        reduction="mean",
    )

try:
    from gnn_improvements import (
        drop_edge, CamadaGINResidual, MLPClassifierStable,
        CabecaMultiTask, FocalLoss, build_focal_loss, melhor_criterio,
    )
    HAS_IMPROVEMENTS = True
except ImportError:
    HAS_IMPROVEMENTS = False

CLASS_NAMES = {
    0: "O(1)", 1: "O(log n)", 2: "O(n)", 3: "O(n log n)",
    4: "O(n²)", 5: "O(n³)", 6: "O(2ⁿ)", 7: "O(n!)",
}


# Blocos de camada configuráveis

class CamadaGIN(nn.Module):
    """
    GIN com residual connection e BatchNorm.

    Residual connections são críticos em GNNs profundas para evitar
    over-smoothing (todos os nós convergem para o mesmo embedding após
    muitas camadas). Referência: Li et al. 2019, 'DeepGCNs'.
    """
    def __init__(self, in_dim, out_dim, edge_dim):
        super().__init__()
        mlp = nn.Sequential(
            nn.Linear(in_dim, out_dim * 2), nn.BatchNorm1d(out_dim * 2), nn.ReLU(),
            nn.Linear(out_dim * 2, out_dim),
        )
        self.conv = GINEConv(mlp, train_eps=True, edge_dim=edge_dim)
        self.bn   = BatchNorm(out_dim)
        # Projeção residual: necessária se in_dim != out_dim
        self.res_proj = nn.Linear(in_dim, out_dim) if in_dim != out_dim else None

    def forward(self, x, edge_index, edge_attr):
        out = F.relu(self.bn(self.conv(x, edge_index, edge_attr)))
        if self.res_proj is not None:
            x_res = self.res_proj(x)
        else:
            x_res = x
        return out + x_res


class CamadaGCN(nn.Module):
    def __init__(self, in_dim, out_dim, edge_dim):
        super().__init__()
        self.conv = GCNConv(in_dim, out_dim)
        self.bn   = BatchNorm(out_dim)
        self.res_proj = nn.Linear(in_dim, out_dim) if in_dim != out_dim else None
        if edge_dim > 0:
            import warnings
            warnings.warn(
                f"CamadaGCN: edge_dim={edge_dim} foi fornecido, mas GCNConv não suporta "
                f"features de aresta — edge_attr será ignorado. "
                f"Use CamadaGIN ou CamadaGAT para aproveitar informação de aresta.",
                stacklevel=2,
            )

    def forward(self, x, edge_index, edge_attr):
        out = F.relu(self.bn(self.conv(x, edge_index)))
        x_res = self.res_proj(x) if self.res_proj is not None else x
        return out + x_res


class CamadaGAT(nn.Module):
    def __init__(self, in_dim, out_dim, edge_dim):
        super().__init__()
        heads = 4
        self.conv = GATConv(in_dim, out_dim // heads, heads=heads,
                            edge_dim=edge_dim, dropout=0.1)
        self.bn   = BatchNorm(out_dim)
        self.res_proj = nn.Linear(in_dim, out_dim) if in_dim != out_dim else None

    def forward(self, x, edge_index, edge_attr):
        out = F.relu(self.bn(self.conv(x, edge_index, edge_attr=edge_attr)))
        x_res = self.res_proj(x) if self.res_proj is not None else x
        return out + x_res


class CamadaSAGE(nn.Module):
    def __init__(self, in_dim, out_dim, edge_dim):
        super().__init__()
        self.conv = SAGEConv(in_dim, out_dim)
        self.bn   = BatchNorm(out_dim)
        self.res_proj = nn.Linear(in_dim, out_dim) if in_dim != out_dim else None
        if edge_dim > 0:
            import warnings
            warnings.warn(
                f"CamadaSAGE: edge_dim={edge_dim} foi fornecido, mas SAGEConv não suporta "
                f"features de aresta — edge_attr será ignorado. "
                f"Use CamadaGIN ou CamadaGAT para aproveitar informação de aresta.",
                stacklevel=2,
            )

    def forward(self, x, edge_index, edge_attr):
        out = F.relu(self.bn(self.conv(x, edge_index)))
        x_res = self.res_proj(x) if self.res_proj is not None else x
        return out + x_res


def _get_layer_cls(ltype: LayerType):
    """Returns the layer class, using improved residual GIN when available."""
    if ltype == LayerType.GIN and HAS_IMPROVEMENTS:
        return CamadaGINResidual   # residual + LayerNorm + DropEdge
    return {
        LayerType.GIN:  CamadaGIN,
        LayerType.GCN:  CamadaGCN,
        LayerType.GAT:  CamadaGAT,
        LayerType.SAGE: CamadaSAGE,
    }[ltype]


# Sub-molecule context

class SubMolContextEncoder(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, max_sub_mols=8, context_dim=32):
        super().__init__()
        self.context_dim = context_dim
        self.vote_embed  = nn.Linear(num_classes, context_dim)
        self.attn        = nn.Linear(context_dim, 1)

    def forward(self, sub_mol_votes):
        dev = next(self.parameters()).device
        if sub_mol_votes is None or sub_mol_votes.numel() == 0:
            return torch.zeros(1, self.context_dim, device=dev)
        embeds = F.relu(self.vote_embed(sub_mol_votes))
        mask = (sub_mol_votes.sum(-1, keepdim=True) == 0)  # [B, S, 1]
        # Se TODAS as sub-mols estão mascaradas → retorna zeros para evitar
        # softmax sobre tudo -inf → NaN no grafo computacional
        all_masked = mask.squeeze(-1).all(dim=-1, keepdim=True)  # [B, 1]
        if all_masked.all():
            return torch.zeros(sub_mol_votes.size(0), self.context_dim, device=dev)
        scores = self.attn(embeds)
        scores = scores.masked_fill(mask, float("-inf"))
        scores = scores.masked_fill(all_masked.unsqueeze(-1), 0.0)
        weights = torch.softmax(scores, dim=1)
        return (weights * embeds).sum(dim=1)


# Modelo principal configurável

class ComplexityGNNModular(nn.Module):
    """
    GNN para estimativa de complexidade, totalmente configurável via GNNConfig.

    Exemplo:
        cfg = GNNConfig(layer_type=LayerType.GAT, pooling=[PoolingType.MEAN, PoolingType.MAX])
        model = ComplexityGNNModular(cfg)
    """

    def __init__(self, config: GNNConfig):
        super().__init__()
        self.config     = config
        H               = config.hidden_dim
        edge_dim        = config.edge_feature_dim
        node_dim        = config.node_feature_dim
        self.num_layers = config.num_layers

        # Projeções iniciais
        self.node_proj = nn.Sequential(
            nn.Linear(node_dim, H), nn.LayerNorm(H), nn.ReLU()
        )
        # edge_proj: None quando edge_dim=0 (baseline sem features de aresta)
        self.edge_proj = nn.Linear(edge_dim, H) if edge_dim > 0 else None

        # Camadas de mensagem
        layer_cls = _get_layer_cls(config.layer_type)
        self.layers = nn.ModuleList([
            layer_cls(H, H, H) for _ in range(config.num_layers)
        ])

        # Jumping Knowledge
        if config.use_jumping_knowledge:
            jk_dim = H * (config.num_layers + 1)
            self.jk_proj = nn.Sequential(
                nn.Linear(jk_dim, H), nn.LayerNorm(H), nn.ReLU()
            )
        else:
            self.jk_proj = None

        # Pooling
        self.pool_types = config.pooling
        if PoolingType.ATT in self.pool_types:
            self.att_gate = nn.Sequential(
                nn.Linear(H, H // 2), nn.Tanh(), nn.Linear(H // 2, 1)
            )
            self.att_pool = GlobalAttention(gate_nn=self.att_gate)

        # Sub-molecule context
        if config.use_sub_mol_context:
            self.sub_mol_encoder = SubMolContextEncoder(
                num_classes=NUM_CLASSES, context_dim=config.sub_mol_context_dim
            )

        # MLP classificador com LayerNorm (estável em batch_size=1)
        clf_in = config.classifier_input_dim
        if HAS_IMPROVEMENTS:
            self.classifier = MLPClassifierStable(clf_in, H, NUM_CLASSES,
                                                  config.dropout)
        else:
            self.classifier = nn.Sequential(
                nn.Linear(clf_in, H * 2), nn.LayerNorm(H * 2), nn.ReLU(),
                nn.Dropout(config.dropout),
                nn.Linear(H * 2, H), nn.LayerNorm(H), nn.ReLU(),
                nn.Dropout(config.dropout / 2),
                nn.Linear(H, NUM_CLASSES),
            )

    def forward(self, data: Data) -> torch.Tensor:
        x          = data.x
        edge_index = data.edge_index
        edge_attr  = data.edge_attr
        batch      = data.batch

        x = self.node_proj(x)
        # Usa edge features apenas se edge_proj foi criado (edge_dim > 0)
        if self.edge_proj is not None and edge_attr is not None and edge_attr.numel() > 0:
            edge_emb = self.edge_proj(edge_attr)
        else:
            edge_emb = torch.zeros(edge_index.size(1), self.config.hidden_dim, device=x.device)

        H = self.config.hidden_dim
        layer_outs = [x]
        h = x
        for layer in self.layers:
            h = layer(h, edge_index, edge_emb)
            layer_outs.append(h)

        if self.jk_proj is not None:
            h = self.jk_proj(torch.cat(layer_outs, dim=-1))

        pool_results = []
        for ptype in self.pool_types:
            if ptype == PoolingType.MEAN:
                pool_results.append(global_mean_pool(h, batch))
            elif ptype == PoolingType.MAX:
                pool_results.append(global_max_pool(h, batch))
            elif ptype == PoolingType.SUM:
                pool_results.append(global_add_pool(h, batch))
            elif ptype == PoolingType.ATT:
                pool_results.append(self.att_pool(h, batch))
        g = torch.cat(pool_results, dim=-1)

        if self.config.use_sub_mol_context:
            votes = getattr(data, "sub_mol_votes", None)
            B = g.size(0)
            context = self.sub_mol_encoder(votes) if votes is not None \
                      else torch.zeros(B, self.config.sub_mol_context_dim, device=g.device)
            g = torch.cat([g, context], dim=-1)

        B = g.size(0)
        if self.config.use_loop_depth:
            depth = getattr(data, "max_loop_depth", None)
            depth = depth.float().view(B, 1) / 10.0 if depth is not None \
                    else torch.zeros(B, 1, device=g.device)
            g = torch.cat([g, depth], dim=-1)
        if self.config.use_recursion:
            rec = getattr(data, "has_recursion", None)
            rec = rec.float().view(B, 1) if rec is not None \
                  else torch.zeros(B, 1, device=g.device)
            g = torch.cat([g, rec], dim=-1)

        return self.classifier(g)


# Preparação de dados com config

def mol_to_data(mol: dict, config: GNNConfig,
                lib_molecular=None) -> Optional[Data]:
    """Converte um dicionário de molécula em Data PyG usando as features da GNNConfig."""
    from conversor_grafo import normalize_label

    atoms   = mol.get("atoms", [])
    meta    = mol.get("metadata", {})
    sub_ids = mol.get("sub_molecule_ids", [])

    # Suporte a formato v2.8+ (edges[] com campo "layer") e legado (split fields).
    # Tenta split fields primeiro para retrocompat; senão filtra edges[] por layer.
    all_edges = mol.get("edges", [])
    def _by_layer(*layers):
        return [e for e in all_edges if e.get("layer") in layers]

    s_edges   = (mol.get("structural_edges")
                 or _by_layer("structural", "transitive"))
    f_edges   = (mol.get("flow_edges")
                 or _by_layer("flow"))
    d_edges   = (mol.get("data_dep_edges")
                 or [e for e in all_edges if e.get("type") == "data_dep"])
    dom_edges = (mol.get("dominance_edges")
                 or _by_layer("dominance"))

    from gnn_config import EdgeFeatureSet
    if config.edge_feature_set == EdgeFeatureSet.STRUCTURAL:
        edges = s_edges
    elif config.edge_feature_set == EdgeFeatureSet.FLOW:
        edges = f_edges + d_edges + dom_edges
    elif config.edge_feature_set == EdgeFeatureSet.NO_DATA_DEP:
        edges = s_edges + f_edges + dom_edges
    else:   # BOTH ou GROUPED — inclui tudo; GROUPED usa encoding 4-dim por camada
        edges = s_edges + f_edges + d_edges + dom_edges

    raw_label = (meta.get("complexity") or meta.get("time_complexity")
                 or mol.get("complexity_hint"))
    y_val = normalize_label(raw_label)
    # y_val=-1 significa label desconhecido.
    # Quem chama decide o que fazer: carregar_dataset_com_config filtra y=-1,
    # inferir_codigo usa y=0 como dummy.

    from gnn_config import GraphMode
    _SKELETON_CATS = frozenset({"CONTROL", "STRUCTURAL", "COMPREHENSION"})
    if config.graph_mode == GraphMode.SKELETON:
        atoms_use = [a for a in atoms
                     if a.get("category") in _SKELETON_CATS
                     or a.get("complexity_relevant")]
    else:
        atoms_use = atoms

    if not atoms_use:
        return None

    max_lineno = max((a.get("properties", {}).get("lineno") or 0
                      for a in atoms_use), default=1)

    # Extrai neighborhood_sigs do mol.extra (Proj. 2)
    extra        = mol.get("extra", {})
    neigh_sigs   = extra.get("neighborhood_sigs")
    atom_vocab   = extra.get("neighborhood_atom_types")
    if not atom_vocab:
        try:
            from leitor_vizinhanca import DEFAULT_ATOM_VOCAB
            atom_vocab = DEFAULT_ATOM_VOCAB
        except ImportError:
            atom_vocab = []

    # Disc context (Proj. 3): busca scores discriminativos na biblioteca para
    # a molécula inteira. Todos os nós compartilham o mesmo disc_context —
    # é uma feature de contexto global, não nó-específica.
    if (FeatureSet.DISC_CONTEXT in config.feature_sets
            and lib_molecular is not None):
        mol_sig = mol.get("signature", "")
        if mol_sig:
            try:
                from biblioteca_molecular import _signature_hash
                mol_id = _signature_hash(mol_sig)
                disc = lib_molecular.get_discriminative_hint(mol_id)
                for atom in atoms_use:
                    atom["disc_context"] = disc
            except Exception:
                pass

    id_to_idx: dict = {}
    x_list = []
    for atom in atoms_use:
        idx = len(x_list)
        id_to_idx[atom["id"]] = idx
        x_list.append(atom_to_features(
            atom, max_lineno, config,
            neigh_sigs=neigh_sigs,
            atom_vocab=atom_vocab,
        ))

    src_list, dst_list, ea_list = [], [], []
    for edge in edges:
        s, t = edge.get("source"), edge.get("target")
        if s in id_to_idx and t in id_to_idx:
            src_list.append(id_to_idx[s])
            dst_list.append(id_to_idx[t])
            ea_list.append(edge_to_features(edge.get("type", ""), config))

    x          = torch.tensor(x_list, dtype=torch.float)
    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long) \
                 if src_list else torch.zeros((2, 0), dtype=torch.long)
    _edim      = config.edge_feature_dim
    edge_attr  = torch.tensor(ea_list, dtype=torch.float) \
                 if ea_list else torch.zeros((0, _edim))
    y          = torch.tensor([y_val], dtype=torch.long)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)
    data.max_loop_depth = torch.tensor([mol.get("max_loop_depth", 0)], dtype=torch.float)
    data.has_recursion  = torch.tensor([1.0 if mol.get("has_recursion") else 0.0])

    # Path Patterns (Proj. 6): cria tensor com tamanho config.path_pattern_dim
    # sempre — invariância dimensional mesmo quando a feature está desativada.
    pdim = config.path_pattern_dim
    if config.use_path_patterns:
        pat_dict  = mol.get("extra", {}).get("path_patterns", {})
        pat_vocab = mol.get("extra", {}).get("path_vocab", [])
        if pat_dict and pat_vocab:
            try:
                from leitor_caminhos import path_patterns_to_vector
                vec = path_patterns_to_vector(pat_dict, pat_vocab, normalize=True)
                if len(vec) < pdim:
                    vec = vec + [0.0] * (pdim - len(vec))
                elif len(vec) > pdim:
                    vec = vec[:pdim]
            except ImportError:
                vec = [0.0] * pdim
        else:
            vec = [0.0] * pdim
        data.path_patterns = torch.tensor([vec], dtype=torch.float)
    else:
        data.path_patterns = torch.zeros((1, pdim), dtype=torch.float)

    # Sub-molecule votes — árvore + comunidades
    comm_ids = mol.get("community_mol_ids", [])
    all_mol_ids = list(sub_ids) + [c for c in comm_ids if c not in sub_ids]
    votes = torch.zeros(config.max_sub_mols, NUM_CLASSES)
    if lib_molecular and all_mol_ids:
        for i, mol_id in enumerate(all_mol_ids[:config.max_sub_mols]):
            rec = lib_molecular.get_molecule(mol_id)
            if rec and rec.get("complexity_votes"):
                for label, count in rec["complexity_votes"].items():
                    idx = normalize_label(label)
                    if 0 <= idx < NUM_CLASSES:
                        votes[i, idx] = count
    data.sub_mol_votes = votes.unsqueeze(0)

    return data



def mol_to_data_list(mol: dict, config: GNNConfig,
                     lib_molecular=None) -> list:
    """
    Converte um mol.json em lista de Data PyG — um por função.

    Comportamento controlado por GNNConfig:
      use_function_splitter=False: usa o mol inteiro como 1 exemplo.
      use_function_splitter=True, include_secondary_functions=True: cada função = 1 exemplo.
      use_function_splitter=True, include_secondary_functions=False: apenas a função
        primária (maior max_loop_depth; em empate, maior n_atoms).

    Todos os exemplos recebem data.is_secondary para rastreabilidade.
    """
    extra = mol.get("extra", {})

    # Modo sem splitter
    if not getattr(config, "use_function_splitter", True):
        d = mol_to_data(mol, config, lib_molecular)
        if d is not None:
            d.is_secondary = False
        return [d] if d is not None else []

    # Obtém índice de funções (v2.8+ compacto ou legado completo)
    function_index = extra.get("function_index")
    function_graphs_legacy = (extra.get("function_graphs")
                               or mol.get("function_graphs"))

    if not function_index and not function_graphs_legacy:
        d = mol_to_data(mol, config, lib_molecular)
        if d is not None:
            d.is_secondary = False
        return [d] if d is not None else []

    include_secondary = getattr(config, "include_secondary_functions", True)

    # Caminho legado: function_graphs com sub-grafos completos
    if function_graphs_legacy and not function_index:
        fgs = (function_graphs_legacy
               if include_secondary
               else [fg for fg in function_graphs_legacy
                     if not fg.get("is_secondary", False)])
        if not fgs:
            fgs = function_graphs_legacy[:1]
        results = []
        for fg in fgs:
            d = mol_to_data(fg, config, lib_molecular)
            if d is not None:
                d.is_secondary = bool(fg.get("is_secondary", False))
                results.append(d)
        return results if results else []

    # Caminho v2.8+: reconstrói sub-grafos a partir do índice compacto.
    # Filtra antes de reconstruir para evitar custo de filtrar atoms/edges
    # para funções que seriam descartadas de qualquer forma.
    fis = (function_index
           if include_secondary
           else [fi for fi in function_index
                 if not fi.get("is_secondary", False)])
    if not fis:
        fis = function_index[:1]

    atom_id_set_all = {a["id"] for a in mol.get("atoms", [])}
    all_edges_parent = mol.get("edges", [])

    results = []
    for fi in fis:
        atom_ids = set(fi.get("atom_ids", []))
        if not atom_ids:
            continue

        sub_atoms = [a for a in mol.get("atoms", []) if a["id"] in atom_ids]
        sub_edges = [e for e in all_edges_parent
                     if e.get("source") in atom_ids
                     and e.get("target") in atom_ids]

        sub_mol = {
            "metadata":         {**mol.get("metadata", {}),
                                 "func_name": fi.get("func_name", "")},
            "atoms":            sub_atoms,
            "edges":            sub_edges,
            "molecule_id":      fi.get("molecule_id", ""),
            "signature":        fi.get("signature", ""),
            "sub_molecule_ids": fi.get("sub_molecule_ids", []),
            "community_mol_ids":[],
            "max_loop_depth":   fi.get("max_loop_depth", 0),
            "has_recursion":    fi.get("has_recursion", False),
            "complexity_hint":  fi.get("complexity_hint"),
            "extra":            {},
        }

        d = mol_to_data(sub_mol, config, lib_molecular)
        if d is not None:
            d.is_secondary = bool(fi.get("is_secondary", False))
            results.append(d)

    return results if results else []


def carregar_dataset_com_config(mol_dir: str, config: GNNConfig,
                                lib_molecular=None,
                                max_workers: int = None) -> list:
    """
    Carrega .mol.json de um diretório e converte com a config fornecida.

    max_workers: None ou 1 → sequencial; > 1 → paralelo via ThreadPoolExecutor.
    Paralelismo acelera I/O em SSDs mas não reduz tempo de CPU (GIL).
    """
    import os
    import json as _json
    from concurrent.futures import ThreadPoolExecutor, as_completed

    mol_paths = []
    for root, _, files in os.walk(mol_dir):
        for fn in sorted(files):
            if fn.endswith(".mol.json"):
                mol_paths.append(os.path.join(root, fn))

    if not mol_paths:
        print("[!] Nenhum .mol.json encontrado em:", mol_dir)
        return []

    def _processar(path: str):
        """Carrega e converte um .mol.json. Retorna (valid_list, skipped_count)."""
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                mol = _json.load(f)
            examples = mol_to_data_list(mol, config, lib_molecular)
            valid = [d for d in examples if d.y.item() >= 0]
            invalidos = len(examples) - len(valid)
            return valid, invalidos
        except Exception as e:
            print(f"[!] {os.path.basename(path)}: {e}")
            return [], 1

    data_list = []
    skipped   = 0

    def _acumular(valid: list, n_skip: int) -> None:
        nonlocal skipped
        if valid:
            data_list.extend(valid)
            skipped += n_skip
        else:
            skipped += 1

    use_parallel = (max_workers is not None and max_workers > 1)

    if use_parallel:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(_processar, p): p for p in mol_paths}
            for future in as_completed(futures):
                _acumular(*future.result())
    else:
        for path in mol_paths:
            _acumular(*_processar(path))

    funcs = len(data_list)
    print(f"[+] {funcs} exemplos de treino carregados ({skipped} arquivos/exemplos pulados)")
    return data_list


# Treinador configurável

class TreinadorModular:
    """
    Versão configurável do Treinador que aceita GNNConfig.

    Uso:
        cfg = GNNConfig(layer_type=LayerType.GAT, pooling=[PoolingType.MEAN])
        model = ComplexityGNNModular(cfg)
        trainer = TreinadorModular(model, cfg, data_list, "ckpts/gat_mean")
        trainer.treinar()
        trainer.avaliar_teste()
    """

    def __init__(self, model: ComplexityGNNModular, config: GNNConfig,
                 data_list: list, checkpoint_dir: str = "checkpoints",
                 device: str = "auto",
                 train_loader=None, val_loader=None, test_loader=None):
        """
        train_loader/val_loader/test_loader: injeção externa para DDP.
        Quando fornecidos, data_list é ignorado para criação de loaders —
        o DistributedTrainer usa este mecanismo para particionar os dados por GPU.
        """
        self.model          = model
        self.config         = config
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.model = self.model.to(self.device)
        print(f"[{config.name}] Dispositivo: {self.device}")

        if train_loader is not None and val_loader is not None and test_loader is not None:
            self.train_data   = []
            self.val_data     = []
            self.test_data    = []
            self.train_loader = train_loader
            self.val_loader   = val_loader
            self.test_loader  = test_loader
            print(f"[{config.name}] Loaders injetados externamente (DDP/custom)")
        else:
            import random
            random.seed(42)
            data = data_list[:]
            random.shuffle(data)
            n  = len(data)
            nv = max(1, int(n * 0.15)); nt = max(1, int(n * 0.15))
            self.train_data = data[:n-nv-nt]
            self.val_data   = data[n-nv-nt:n-nt]
            self.test_data  = data[n-nt:]
            print(f"[{config.name}] Treino={len(self.train_data)} "
                  f"Val={len(self.val_data)} Teste={len(self.test_data)}")
            self.train_loader = DataLoader(self.train_data, config.batch_size, shuffle=True)
            self.val_loader   = DataLoader(self.val_data,   config.batch_size)
            self.test_loader  = DataLoader(self.test_data,  config.batch_size)

        w = self._class_weights() if self.train_data else None
        w_dev = w.to(self.device) if w is not None else None

        self.criterion = build_criterion(config, class_weights=w_dev).to(self.device)
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="max", patience=5, factor=0.5, min_lr=1e-5)

        self.history: dict = {"train_loss":[],"val_loss":[],"train_acc":[],"val_acc":[]}
        self._best_val = 0.0; self._patience = 0

    def _class_weights(self):
        """Pesos inversamente proporcionais à frequência de classe.
        Retorna None quando train_data está vazio (ex: DDP com loaders injetados)."""
        from collections import Counter
        if not self.train_data:
            return None
        counts = Counter(int(d.y.item()) for d in self.train_data)
        counts = {k: v for k, v in counts.items() if k >= 0}  # filtra y=-1
        if not counts:
            return None
        total = sum(counts.values())
        w = torch.ones(NUM_CLASSES)
        for cls, cnt in counts.items():
            w[cls] = total / (NUM_CLASSES * max(cnt, 1))
        return w

    def _epoch(self, loader, train):
        self.model.train() if train else self.model.eval()
        total_loss = correct = total = 0
        ctx = torch.enable_grad() if train else torch.no_grad()
        with ctx:
            for batch in loader:
                batch = batch.to(self.device)
                out   = self.model(batch)
                loss  = self.criterion(out, batch.y.squeeze())
                if train:
                    self.optimizer.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()
                total_loss += loss.item() * batch.num_graphs
                correct    += (out.argmax(1) == batch.y.squeeze()).sum().item()
                total      += batch.num_graphs
        return total_loss / max(total, 1), correct / max(total, 1)

    def treinar(self):
        import time as _time
        self._train_time_s     = 0.0
        self._n_epochs_rodados = 0
        _t_inicio = _time.perf_counter()
        print(f"\n{'═'*55}\n{self.config.name}\n{'═'*55}")
        for epoch in range(1, self.config.epochs + 1):
            tl, ta = self._epoch(self.train_loader, train=True)
            vl, va = self._epoch(self.val_loader,   train=False)
            # DDP: sincroniza val_acc entre GPUs antes do scheduler
            try:
                import torch.distributed as dist
                if dist.is_initialized():
                    va_t = torch.tensor([va], device=self.device)
                    dist.all_reduce(va_t, op=dist.ReduceOp.AVG)
                    va = va_t.item()
            except Exception:
                pass
            self.scheduler.step(va)
            self.history["train_loss"].append(tl)
            self.history["val_loss"].append(vl)
            self.history["train_acc"].append(ta)
            self.history["val_acc"].append(va)
            if epoch % 10 == 0 or epoch == 1:
                print(f"E{epoch:3d} loss={tl:.4f}/{vl:.4f} acc={ta:.3f}/{va:.3f} "
                      f"lr={self.optimizer.param_groups[0]['lr']:.2e}")
            if va > self._best_val:
                self._best_val = va; self._patience = 0
                _torch_save_atomic({
                    "model":            self.model.state_dict(),
                    "val_acc":          va,
                    "config":           self.config.name,
                    # Serializa config_dict completo para reconstruir o mesmo modelo
                    # exatamente na inferência (evita shape mismatch em checkpoint antigo)
                    "config_dict":      self.config.to_dict(),
                    "node_feature_dim": self.config.node_feature_dim,
                    "edge_feature_dim": self.config.edge_feature_dim,
                    "num_classes":      NUM_CLASSES,
                }, os.path.join(self.checkpoint_dir, "best.pt"))
            else:
                self._patience += 1
                if self._patience >= self.config.patience:
                    print(f"[!] Early stop E{epoch} best={self._best_val:.3f}")
                    break
        _t_fim = _time.perf_counter()
        self._train_time_s     = _t_fim - _t_inicio
        self._n_epochs_rodados = epoch
        print(f"[✓] Melhor val_acc={self._best_val:.3f} "
              f"| Treino: {self._train_time_s:.1f}s "
              f"({self._train_time_s / max(epoch, 1) * 1000:.0f}ms/época)")
        with open(os.path.join(self.checkpoint_dir, "history.json"), "w") as f:
            json.dump(self.history, f, indent=2)
        return self.history

    def avaliar_teste(self, load_best=True):
        if load_best:
            ckpt_path = os.path.join(self.checkpoint_dir, "best.pt")
            if os.path.exists(ckpt_path):
                ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
                self.model.load_state_dict(ckpt["model"])
        self.model.eval()
        preds, labels, probs_all = [], [], []
        try:
            from metricas_avancadas import Cronometro
            crono = Cronometro()
        except ImportError:
            crono = None
        import time as _time
        with torch.no_grad():
            for batch in self.test_loader:
                t0 = _time.perf_counter()
                batch = batch.to(self.device)
                logits = self.model(batch)
                batch_probs = torch.softmax(logits, dim=-1)
                t1 = _time.perf_counter()
                if crono:
                    crono._totais["inferencia_batch"] =                         crono._totais.get("inferencia_batch", 0.0) + (t1 - t0)
                    crono._contagens["inferencia_batch"] =                         crono._contagens.get("inferencia_batch", 0) + 1
                preds.extend(logits.argmax(1).cpu().tolist())
                labels.extend(batch.y.squeeze().cpu().tolist())
                probs_all.extend(batch_probs.cpu().tolist())

        correct = sum(p == l for p, l in zip(preds, labels))
        acc = correct / max(len(labels), 1)
        print(f"\n[{self.config.name}] Teste: {acc:.4f} ({correct}/{len(labels)})")

        from collections import defaultdict
        tp=defaultdict(int); fp=defaultdict(int); fn=defaultdict(int); sup=defaultdict(int)
        for p, l in zip(preds, labels):
            sup[l] += 1
            if p == l: tp[p] += 1
            else: fp[p] += 1; fn[l] += 1
        print(f"{'Classe':<14}{'Sup':>6}{'Prec':>8}{'Rec':>8}{'F1':>8}")
        print("-"*45)
        for cls in range(NUM_CLASSES):
            if not sup[cls]: continue
            pr = tp[cls] / max(tp[cls]+fp[cls], 1)
            re = tp[cls] / max(tp[cls]+fn[cls], 1)
            f1 = 2*pr*re / max(pr+re, 1e-8)
            print(f"{CLASS_NAMES[cls]:<14}{sup[cls]:>6}{pr:>8.3f}{re:>8.3f}{f1:>8.3f}")

        try:
            from metricas_avancadas import calcular_todas, imprimir_relatorio, Cronometro
            if crono is None:
                crono = Cronometro()
            if hasattr(self, "_train_time_s") and self._train_time_s > 0:
                crono._totais["treino_total"]    = self._train_time_s
                crono._contagens["treino_total"] = 1
            if hasattr(self, "_n_epochs_rodados") and self._n_epochs_rodados > 0:
                crono._totais["treino_por_epoca"]    = (
                    self._train_time_s / self._n_epochs_rodados)
                crono._contagens["treino_por_epoca"] = self._n_epochs_rodados

            metricas = calcular_todas(
                y_true=labels, y_pred=preds,
                y_probs=probs_all or None,
                cronometro=crono,
            )
            imprimir_relatorio(metricas,
                               titulo=f"MÉTRICAS AVANÇADAS — {self.config.name}")
            m_path = os.path.join(self.checkpoint_dir, "metricas.json")
            with open(m_path, "w", encoding="utf-8") as _f:
                import json as _json
                _json.dump(metricas, _f, indent=2, ensure_ascii=False)
        except ImportError:
            pass

        return {"accuracy": acc, "config": self.config.name}


# Estudo ablativo completo

def rodar_ablacao(mol_dir: str, checkpoint_base: str = "checkpoints",
                  biblioteca_dir: str = None,
                  experimentos: dict = None) -> dict:
    """
    Roda todos os experimentos ablativos e compara resultados.

    Args:
        mol_dir        : pasta com .mol.json
        checkpoint_base: pasta base para checkpoints de cada experimento
        biblioteca_dir : pasta com biblioteca_molecular.json
        experimentos   : dict {nome: GNNConfig}; default = todos de ablacao()

    Retorna dict {nome: {"accuracy": float, "val_acc": float}}
    """
    from gnn_config import experimentos_ablacao

    if experimentos is None:
        experimentos = experimentos_ablacao()

    lib_molecular = None
    if biblioteca_dir:
        from biblioteca_molecular import BibliotecaMolecular
        lib_path = os.path.join(biblioteca_dir, "biblioteca_molecular.json")
        if os.path.exists(lib_path):
            lib_molecular = BibliotecaMolecular(lib_path)
            lib_molecular.relink_all()

    resultados = {}
    for nome, cfg in experimentos.items():
        print(f"\n{'═'*60}")
        print(f"Experimento: {nome}")
        print(cfg.summary())
        print('═'*60)

        ckpt_dir = os.path.join(checkpoint_base, nome)
        data_list = carregar_dataset_com_config(mol_dir, cfg, lib_molecular)
        if not data_list:
            print(f"[!] Sem dados para {nome}")
            continue

        model   = ComplexityGNNModular(cfg)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[+] Parâmetros: {n_params:,}")

        trainer = TreinadorModular(model, cfg, data_list, ckpt_dir)
        hist    = trainer.treinar()
        metrics = trainer.avaliar_teste()
        resultados[nome] = {
            "accuracy": metrics["accuracy"],
            "best_val_acc": trainer._best_val,
            "num_params": n_params,
        }

    print(f"\n{'═'*60}")
    print("SUMÁRIO COMPARATIVO")
    print('═'*60)
    print(f"{'Experimento':<40} {'Val':>7} {'Teste':>7} {'Params':>10}")
    print("-"*60)
    for nome, r in sorted(resultados.items(),
                          key=lambda x: x[1]["accuracy"], reverse=True):
        print(f"{nome:<40} {r['best_val_acc']:>7.4f} {r['accuracy']:>7.4f} "
              f"{r['num_params']:>10,}")

    return resultados


# Standalone

if __name__ == "__main__":
    import sys, tempfile
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    print("="*60)
    print("Teste do modelo modular com dados sintéticos")
    print("="*60)

    from leitor_molecular import LeitorMolecular
    from gnn_config import experimentos_ablacao

    codigos = {
        0: ["def f(): return 1", "def g(a,b): return a+b"],
        2: ["def f(n):\n    for i in range(n): pass",
            "def s(a):\n    s=0\n    for x in a: s+=x\n    return s"],
        4: ["def f(n):\n    for i in range(n):\n        for j in range(n): pass",
            "def b(a):\n    for i in range(len(a)):\n        for j in range(len(a)-1):\n            if a[j]>a[j+1]: a[j],a[j+1]=a[j+1],a[j]"],
        6: ["def bt(n):\n    if n==0: return\n    bt(n-1); bt(n-1)"],
    }
    labels = {0:"O(1)",2:"O(n)",4:"O(n^2)",6:"O(2^n)"}

    with tempfile.TemporaryDirectory() as d:
        leitor = LeitorMolecular(d)
        mols   = []
        for cls, clist in codigos.items():
            for code in clist:
                mol = leitor.parse_code(code, "python",
                                        {"complexity": labels[cls]})
                mols.append(mol)

        cfgs = {
            "full":     GNNConfig(name="full"),
            "min":      GNNConfig(feature_sets=[__import__('gnn_config').FeatureSet.CATEGORY],
                                  pooling=[__import__('gnn_config').PoolingType.MEAN],
                                  name="min"),
        }
        for name, cfg in cfgs.items():
            data_list = [mol_to_data(m, cfg, leitor.lib_molecular)
                         for m in mols]
            data_list = [d for d in data_list if d is not None]
            model = ComplexityGNNModular(cfg)
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            loader = DataLoader(data_list, batch_size=4)
            batch  = next(iter(loader))
            with torch.no_grad():
                out = model(batch)
            print(f"\n[{name}] params={n_params:,} "
                  f"node_dim={cfg.node_feature_dim} "
                  f"output={out.shape}")
            print(f"  Config: {cfg.summary().splitlines()[1]}")
