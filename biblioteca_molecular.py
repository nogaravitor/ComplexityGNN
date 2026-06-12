"""
Biblioteca persistente de moléculas de código: assinaturas hierárquicas,
padrões de pares de arestas e votos de complexidade Big-O.
"""
__version__ = "3.0"

import re
import json
import os
import hashlib
from collections import defaultdict


def _norm_label(raw: str):
    """Normaliza label para forma canônica. Retorna None para labels bilineares ou desconhecidos."""
    if not raw:
        return None
    try:
        from feature_builder import parse_complexity
        c = parse_complexity(raw)
        if c.primary_class >= 0:
            return c.label()
        else:
            return None
    except ImportError:
        return raw


def _sub_labels_for_composite(raw: str, sub_sigs: list) -> list:
    """
    Para labels compostos como O(N * W), retorna pares (sub_sig, label_parcial)
    indicando qual label cada sub-molécula deve receber.

    O(N * W) é produto de dois termos lineares independentes — cada loop isolado
    corresponde a O(n). Retorna apenas sub-sigs elegíveis (um loop isolado por componente).
    """
    try:
        from feature_builder import parse_complexity
        c = parse_complexity(raw)
    except ImportError:
        return []

    if not c.is_composite or c.primary_class >= 0:
        return []

    if c.relation != "product":
        return []

    n_components = len(c.components)
    if n_components < 2:
        return []

    component_labels = []
    for sig_str, cls in c.components:
        try:
            from feature_builder import parse_complexity as pc, normalize_label
            cl = parse_complexity(sig_str)
            if cl.primary_class >= 0:
                component_labels.append(cl.label())
            else:
                component_labels.append("O(n)")
        except Exception:
            component_labels.append("O(n)")

    _LOOP_MARKERS = ("For", "While", "AsyncFor", "ListComp", "SetComp",
                     "DictComp", "GeneratorExp")
    result = []
    for sub_sig in sub_sigs:
        import re as _re
        loop_count = sum(len(_re.findall(rf'\b{lm}\b', sub_sig)) for lm in _LOOP_MARKERS)
        if loop_count == 1 and n_components >= 2:
            # Um loop isolado corresponde a um dos fatores O(n) do produto
            result.append((sub_sig, "O(n)"))
    return result


# Call excluído intencionalmente — recursão é capturada via has_recursion no LeitorMolecular.
_COMPLEXITY_SKELETON_TYPES = frozenset({
    "Module",
    "FunctionDef", "AsyncFunctionDef", "ClassDef", "Lambda",
    "For", "While", "If", "Match",
    "ListComp", "SetComp", "DictComp", "GeneratorExp",
    "Try",
})

_EDGE_WEIGHTS = {
    "enlace":       1.0,
    "sequencia":    0.3,
    "loop_entry":   1.0,
    "loop_back":    1.0,
    "func_entry":   0.8,
    "branch_true":  0.7,
    "branch_false": 0.7,
    "call":         0.9,
    "seq":          0.3,
    "exception":    0.5,
    "loop_exit":    0.5,
}


def _signature_hash(signature: str) -> str:
    return hashlib.sha256(signature.encode("utf-8")).hexdigest()[:16]


def _split_children(s: str) -> list:
    """Divide string por vírgula respeitando parênteses aninhados."""
    parts, depth, current = [], 0, []
    for ch in s:
        if ch == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            current.append(ch)
    if current:
        parts.append("".join(current).strip())
    return [p for p in parts if p]


def _root_type(sig: str) -> str:
    """Retorna apenas o tipo raiz de uma assinatura (sem filhos)."""
    p = sig.find("(")
    if p == -1:
        return sig
    base = re.sub(r"\[.*?\]$", "", sig[:p]).strip()
    return base if base else sig[:p]


def calcular_modularidade(nodes: list, edges: list) -> dict:
    """
    Calcula a modularidade Q do grafo via fórmula de Newman-Girvan.
    Comunidades são definidas pela categoria semântica do nó.
    Retorna dict com q_total, communities e node_community.
    """
    if not nodes or not edges:
        return {"q_total": 0.0, "communities": {}, "node_community": {}}

    adj = defaultdict(lambda: defaultdict(float))
    strength = defaultdict(float)
    m = 0.0

    for edge in edges:
        src = edge.get("source")
        tgt = edge.get("target")
        etype = edge.get("type", "seq")
        w = _EDGE_WEIGHTS.get(etype, 0.3)
        adj[src][tgt] += w
        adj[tgt][src] += w
        strength[src] += w
        strength[tgt] += w
        m += w

    if m == 0:
        return {"q_total": 0.0, "communities": {}, "node_community": {}}

    node_community = {}
    for node in nodes:
        nid  = node.get("id")
        cat  = node.get("category", "UNKNOWN")
        node_community[nid] = cat

    communities: dict = defaultdict(list)
    for nid, cat in node_community.items():
        communities[cat].append(nid)

    q = 0.0
    two_m = 2 * m
    for node_i in nodes:
        i = node_i.get("id")
        for node_j in nodes:
            j = node_j.get("id")
            if node_community.get(i) != node_community.get(j):
                continue
            a_ij = adj[i].get(j, 0.0)
            expected = (strength[i] * strength[j]) / two_m
            q += (a_ij - expected)

    q /= two_m

    return {
        "q_total": round(q, 6),
        "communities": {k: v for k, v in communities.items()},
        "node_community": node_community,
    }


def detectar_comunidades_forte(nodes: list, edges: list,
                                limiar_enlace: float = 0.6) -> list:
    """
    Identifica sub-estruturas fortemente conectadas via Union-Find.
    Agrupa nós conectados por arestas com peso >= limiar_enlace.
    Retorna lista de comunidades (cada uma é uma lista de node_ids).
    """
    parent = {n.get("id"): n.get("id") for n in nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        px, py = find(x), find(y)
        if px != py:
            parent[px] = py

    for edge in edges:
        etype = edge.get("type", "seq")
        w = _EDGE_WEIGHTS.get(etype, 0.3)
        if w >= limiar_enlace:
            src = edge.get("source")
            tgt = edge.get("target")
            if src in parent and tgt in parent:
                union(src, tgt)

    communities: dict = defaultdict(list)
    for nid in parent:
        communities[find(nid)].append(nid)

    return [sorted(c) for c in communities.values() if len(c) >= 1]


def compute_transitive_enlace(atoms: list, struct_edges: list,
                               max_depth: int = 4) -> list:
    """
    Calcula o fecho transitivo das arestas de enlace via BFS.

    Se A enlace B e B enlace C, adiciona A --enlace_transitive--> C com peso 1/profundidade.
    Torna explícita a contenção transitiva: FunctionDef contém For contém If
    implica que FunctionDef também contém If.
    """
    from collections import defaultdict, deque

    enlace_out: dict = defaultdict(set)
    for e in struct_edges:
        if e["type"] == "enlace":
            enlace_out[e["source"]].add(e["target"])

    atom_ids = {a["id"] for a in atoms}
    transitive: list = []
    seen_pairs: set  = set()

    direct_pairs = {(e["source"], e["target"])
                    for e in struct_edges if e["type"] == "enlace"}

    for start_id in atom_ids:
        visited: dict = {start_id: 0}
        q = deque([(start_id, 0)])
        while q:
            node, depth = q.popleft()
            if depth >= max_depth:
                continue
            for nb in enlace_out.get(node, set()):
                if nb not in visited:
                    visited[nb] = depth + 1
                    q.append((nb, depth + 1))

        for target_id, depth in visited.items():
            if depth < 2:
                continue
            pair = (start_id, target_id)
            if pair in direct_pairs or pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            transitive.append({
                "source": start_id,
                "target": target_id,
                "type":   "enlace_transitive",
                "depth":  depth,
                "weight": round(1.0 / depth, 3),
            })

    return transitive


def _community_signature(atom_ids: list, id_to_type: dict) -> str:
    """
    Cria assinatura canônica de uma comunidade no formato {type:count,...} ordenado alfabeticamente.
    Exemplo: {Assign:3,BinOp:1,For:1,Load:4,Name:5}
    """
    counts: dict = {}
    for nid in atom_ids:
        t = id_to_type.get(nid, "?")
        counts[t] = counts.get(t, 0) + 1
    parts = [f"{t}:{c}" for t, c in sorted(counts.items())]
    return "{" + ",".join(parts) + "}"


def build_community_molecules(atoms: list,
                               struct_edges: list,
                               flow_edges: list,
                               language: str,
                               complexity_label: str = None) -> list:
    """
    Detecta comunidades via Louvain e registra cada uma como molécula isolada.
    Retorna lista de dicts com signature, community_id, atom_ids, atom_histogram e complexity_label.
    """
    try:
        import networkx as nx
        from networkx.algorithms import community as nx_comm
    except ImportError:
        return []

    if not atoms:
        return []

    _EDGE_W = {
        "enlace": 1.0, "enlace_transitive": 0.6,
        "sequencia": 0.3,
        "loop_entry": 1.0, "loop_back": 1.0,
        "func_entry": 0.8, "call": 0.9,
        "branch_true": 0.7, "branch_false": 0.7,
        "seq": 0.3, "exception": 0.5, "loop_exit": 0.4,
    }

    id_to_type = {a["id"]: a["type"] for a in atoms}

    G = nx.Graph()
    for a in atoms:
        G.add_node(a["id"])

    all_edges = struct_edges + flow_edges
    for e in all_edges:
        s, t = e.get("source"), e.get("target")
        if not (G.has_node(s) and G.has_node(t)):
            continue
        w = _EDGE_W.get(e.get("type", ""), 0.3)
        if G.has_edge(s, t):
            G[s][t]["weight"] = max(G[s][t]["weight"], w)
        else:
            G.add_edge(s, t, weight=w)

    try:
        partition = nx_comm.louvain_communities(G, weight="weight", seed=42)
    except Exception:
        try:
            partition = nx_comm.greedy_modularity_communities(G, weight="weight")
        except Exception:
            partition = [set(G.nodes())]

    results = []
    for i, comm_set in enumerate(partition):
        comm_ids = sorted(list(comm_set))
        sig = _community_signature(comm_ids, id_to_type)

        histogram: dict = {}
        for nid in comm_ids:
            t = id_to_type.get(nid, "?")
            histogram[t] = histogram.get(t, 0) + 1

        results.append({
            "signature":       sig,
            "community_id":    f"C{i}",
            "atom_ids":        comm_ids,
            "atom_histogram":  histogram,
            "language":        language,
            "complexity_label": complexity_label,
        })

    return results


class BibliotecaMolecular:
    """
    Biblioteca persistente de moléculas de código.

    Identifica cada molécula pelo hash SHA-256 curto da sua assinatura.
    Armazena também padrões de pares de arestas para análise granular.
    """

    def __init__(self, library_path: str = None):
        self.library_path = library_path
        self.molecules: dict = {}
        self.edge_pairs: dict = {}
        # RLock reentrante porque save() pode ser chamado de dentro de register_molecule.
        import threading
        self._lock  = threading.RLock()
        self._dirty = False
        self._load()

    def _load(self):
        if not self.library_path or not os.path.exists(self.library_path):
            return
        try:
            with open(self.library_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            for mol_id, record in raw.get("molecules", {}).items():
                self.molecules[mol_id] = record
            for k, v in raw.get("edge_pairs", {}).items():
                self.edge_pairs[k] = v
        except (json.JSONDecodeError, OSError) as e:
            print(f"[!] BibliotecaMolecular: falha ao carregar: {e}")

    def save(self):
        if not self.library_path:
            return
        with self._lock:
            os.makedirs(os.path.dirname(os.path.abspath(self.library_path)),
                        exist_ok=True)
            with open(self.library_path, "w", encoding="utf-8") as f:
                json.dump(
                    {"molecules": dict(self.molecules),
                     "edge_pairs": dict(self.edge_pairs)},
                    f, indent=2, ensure_ascii=False,
                )

    def flush(self) -> None:
        """Alias semântico para save(). Garante persistência ao final de processamento em batch."""
        self.save()

    @staticmethod
    def build_signature(root_node, has_recursion: bool = False) -> str:
        """
        Constrói a assinatura canônica do esqueleto de controle de fluxo.

        Module é tratado como transparente (container). Filhos repetidos são deduplicados
        e ordenados para forma canônica. [rec] é adicionado a funções com recursão detectada.
        """
        def _sig(node) -> str | None:
            ctype = node.canonical_type
            is_skel = ctype in _COMPLEXITY_SKELETON_TYPES

            child_sigs_raw = []
            for child in node.children:
                cs = _sig(child)
                if cs:
                    child_sigs_raw.append(cs)

            child_sigs = sorted(set(child_sigs_raw))

            if ctype == "Module":
                if not child_sigs:
                    return None
                if len(child_sigs) == 1:
                    return child_sigs[0]
                return ",".join(child_sigs)

            if is_skel:
                suffix = ""
                if ctype in ("FunctionDef", "AsyncFunctionDef",
                             "Lambda") and has_recursion:
                    suffix = "[rec]"
                if child_sigs:
                    return f"{ctype}{suffix}({','.join(child_sigs)})"
                return f"{ctype}{suffix}"
            else:
                if len(child_sigs) == 1:
                    return child_sigs[0]
                if len(child_sigs) > 1:
                    return ",".join(child_sigs)
                return None

        sig = _sig(root_node) or "Script"
        if sig.startswith("Module(") and sig.endswith(")"):
            sig = sig[7:-1]
        elif sig == "Module":
            sig = "Script"
        return sig

    @staticmethod
    def _split_children(s: str) -> list:
        parts, d, cur = [], 0, []
        for ch in s:
            if ch == ',' and d == 0:
                parts.append(''.join(cur).strip()); cur = []
            else:
                if ch == '(': d += 1
                elif ch == ')': d -= 1
                cur.append(ch)
        if cur: parts.append(''.join(cur).strip())
        return [p for p in parts if p]

    @staticmethod
    def _root_type(sig: str) -> str:
        p = sig.find('(')
        if p == -1: return sig
        return re.sub(r'\[.*?\]$', '', sig[:p]).strip() or sig[:p]

    @classmethod
    def extract_sub_signatures(cls, signature: str) -> list:
        """
        Extrai sub-assinaturas em dois formatos:

        Hierárquico (parênteses): DFS na árvore, gera sub-nós como For(For), For, If etc.
        Comunidade (chaves): cada tipo de átomo vira uma sub-assinatura.
        """
        all_sigs: set = set()

        if signature.startswith("{") and signature.endswith("}"):
            inner = signature[1:-1]
            for part in inner.split(","):
                part = part.strip()
                if ":" in part:
                    atom_type = part.split(":", 1)[0].strip()
                    if atom_type:
                        all_sigs.add(atom_type)
            all_sigs.discard(signature)
            return sorted(s for s in all_sigs if len(s) > 1)

        def _gather(sig: str):
            all_sigs.add(sig)
            p = sig.find('(')
            if p == -1:
                return
            all_sigs.add(sig[:p])
            for child in set(cls._split_children(sig[p+1:-1])):
                _gather(child)

        _gather(signature)
        all_sigs.discard(signature)
        return sorted(s for s in all_sigs if len(s) > 1)

    def register_edge_pairs(self, language: str,
                            atoms: list, edges: list) -> None:
        """
        Registra padrões de pares de arestas (A --[edge]--> B) da molécula.

        Chave sem prefixo de linguagem por design — For→loop_entry→Assign é a
        mesma estrutura em Python ou Java, permitindo transferência cross-language.
        """
        id_to_type = {a["id"]: a["type"] for a in atoms}
        with self._lock:
            learned = False
            for edge in edges:
                src_type = id_to_type.get(edge.get("source"), "?")
                tgt_type = id_to_type.get(edge.get("target"), "?")
                etype    = edge.get("type", "seq")
                k = f"{src_type}-->{etype}-->{tgt_type}"
                is_new = k not in self.edge_pairs
                self.edge_pairs[k] = self.edge_pairs.get(k, 0) + 1
                if is_new:
                    learned = True
            if learned:
                self.save()

    def get_edge_pair_counts(self, language: str = None) -> dict:
        """
        Retorna {pattern: count}.
        O parâmetro language é ignorado — edge_pairs são cross-language.
        Mantido por compatibilidade de assinatura.
        """
        return dict(self.edge_pairs)

    def _make_record(self, signature: str, language: str,
                     atom_histogram: dict = None,
                     community_id: str = None) -> dict:
        """Cria registro base de uma molécula."""
        return {
            "signature":      signature,
            "language":       language,
            "sub_molecule_ids": [],
            "seen_count":     0,
            "complexity_votes": {},
            "atom_histogram": atom_histogram or {},
            "community_id":   community_id,
            "is_community_mol": community_id is not None,
        }

    def _relink(self, mol_id: str) -> None:
        """Atualiza sub_molecule_ids de uma molécula."""
        record = self.molecules.get(mol_id)
        if not record:
            return
        sig = record["signature"]
        sub_sigs = self.extract_sub_signatures(sig)
        sub_ids = sorted({
            _signature_hash(s)
            for s in sub_sigs
            if s != sig and _signature_hash(s) in self.molecules
        })
        record["sub_molecule_ids"] = sub_ids

    def relink_all(self) -> None:
        """Recalcula sub_molecule_ids de todas as moléculas."""
        for mol_id in list(self.molecules.keys()):
            self._relink(mol_id)
        self.save()

    def register_molecule(self, signature: str, language: str,
                          complexity_label: str = None,
                          atoms: list = None,
                          edges: list = None) -> str:
        """
        Registra uma molécula pela assinatura em três fases: registra sub-assinaturas,
        cria o registro principal com sub_molecule_ids resolvidos e atualiza moléculas
        maiores que possam conter esta.

        Propaga seen_count e votos para sub-moléculas para que primitivas como "For"
        acumulem distribuição empírica geral.
        """
        mol_id   = _signature_hash(signature)
        sub_sigs = self.extract_sub_signatures(signature)

        with self._lock:
            for sub_sig in sub_sigs:
                if sub_sig == signature:
                    continue
                sub_id = _signature_hash(sub_sig)
                if sub_id not in self.molecules:
                    self.molecules[sub_id] = self._make_record(sub_sig, language)

            if mol_id not in self.molecules:
                self.molecules[mol_id] = self._make_record(signature, language)
                self._relink(mol_id)
                for other_id in list(self.molecules.keys()):
                    if other_id == mol_id:
                        continue
                    other_sigs = self.extract_sub_signatures(
                        self.molecules[other_id]["signature"]
                    )
                    if signature in other_sigs:
                        self._relink(other_id)

        norm = _norm_label(complexity_label) if complexity_label else None
        sub_labels_composite = []
        if complexity_label and not norm:
            sub_labels_composite = _sub_labels_for_composite(complexity_label, sub_sigs)

        with self._lock:
            ids_a_atualizar = [mol_id]
            for sub_sig in sub_sigs:
                if sub_sig == signature:
                    continue
                sub_id = _signature_hash(sub_sig)
                if sub_id in self.molecules:
                    ids_a_atualizar.append(sub_id)

            for tid in ids_a_atualizar:
                self.molecules[tid]["seen_count"] += 1

            if norm:
                for tid in ids_a_atualizar:
                    votes = self.molecules[tid]["complexity_votes"]
                    votes[norm] = votes.get(norm, 0) + 1
                    self.molecules[tid]["discriminative_scores"] = \
                        self._compute_disc_scores(votes)
            elif sub_labels_composite:
                # Label composto (ex: O(N*W)) — propaga apenas para sub-moléculas elegíveis
                for sub_sig, sub_label in sub_labels_composite:
                    sub_id = _signature_hash(sub_sig)
                    if sub_id in self.molecules:
                        sv = self.molecules[sub_id]["complexity_votes"]
                        sv[sub_label] = sv.get(sub_label, 0) + 1
                        self.molecules[sub_id]["discriminative_scores"] = \
                            self._compute_disc_scores(sv)

            if atoms and edges:
                self.register_edge_pairs(language, atoms, edges)

            self.save()
        return mol_id

    def register_community_molecules(self,
                                     community_data: list,
                                     complexity_label: str = None) -> list:
        """
        Registra todas as comunidades detectadas como moléculas isoladas.
        Retorna lista de mol_ids registrados.
        """
        mol_ids = []
        with self._lock:
            for comm in community_data:
                sig  = comm["signature"]
                lang = comm.get("language", "unknown")
                hist = comm.get("atom_histogram", {})
                cid  = comm.get("community_id", "?")
                label = complexity_label or comm.get("complexity_label")

                mol_id = _signature_hash(sig)
                if mol_id not in self.molecules:
                    self.molecules[mol_id] = self._make_record(sig, lang, hist, cid)

                self.molecules[mol_id]["seen_count"] += 1
                if hist:
                    for t, c in hist.items():
                        self.molecules[mol_id]["atom_histogram"][t] = (
                            self.molecules[mol_id]["atom_histogram"].get(t, 0) + c
                        )
                if label:
                    norm_l = _norm_label(label)
                    if norm_l:
                        votes = self.molecules[mol_id]["complexity_votes"]
                        votes[norm_l] = votes.get(norm_l, 0) + 1

                mol_ids.append(mol_id)

            if mol_ids:
                self.save()
        return mol_ids

    def get_community_molecules(self,
                                 filter_type: str = None) -> list:
        """
        Retorna todas as moléculas do tipo comunidade.
        Se filter_type for fornecido, retorna apenas as que contêm este tipo de átomo.
        """
        result = []
        for mol_id, rec in self.molecules.items():
            if not rec.get("is_community_mol"):
                continue
            if filter_type and filter_type not in rec.get("atom_histogram", {}):
                continue
            result.append(rec)
        return result

    def get_complexity_hint_for_atom(self, atom_type: str) -> str | None:
        """
        Retorna o rótulo de complexidade mais frequente em comunidades que contêm
        este tipo de átomo, agregando votos de todas as linguagens.
        """
        aggregated: dict = {}
        for rec in self.get_community_molecules(filter_type=atom_type):
            for label, count in rec.get("complexity_votes", {}).items():
                aggregated[label] = aggregated.get(label, 0) + count
        if not aggregated:
            return None
        return max(aggregated, key=aggregated.get)

    def get_molecule(self, mol_id: str) -> dict | None:
        return self.molecules.get(mol_id)

    def get_by_signature(self, signature: str) -> dict | None:
        return self.molecules.get(_signature_hash(signature))

    def get_sub_molecules(self, mol_id: str) -> list:
        record = self.molecules.get(mol_id)
        if not record:
            return []
        return [
            self.molecules[sub_id]
            for sub_id in record.get("sub_molecule_ids", [])
            if sub_id in self.molecules
        ]

    def get_complexity_hint(self, mol_id: str) -> str | None:
        record = self.molecules.get(mol_id)
        if not record:
            return None
        votes = record.get("complexity_votes", {})
        if not votes:
            return None
        return max(votes, key=votes.get)

    def get_complexity_distribution(self, mol_id: str) -> dict:
        """Retorna distribuição normalizada de votos de complexidade. Útil como feature de entrada para a GNN."""
        record = self.molecules.get(mol_id)
        if not record:
            return {}
        votes = record.get("complexity_votes", {})
        total = sum(votes.values())
        if total == 0:
            return {}
        return {k: v / total for k, v in votes.items()}

    def _compute_disc_scores(self, votes: dict) -> dict:
        """
        Calcula scores discriminativos a partir de complexity_votes.

        Retorna best_class, confidence (P(best)), separation (P(best) - P(second)),
        entropia normalizada e class_probs. A separação mede o quanto a molécula
        distingue entre classes, não apenas qual é a mais frequente.
        """
        import math
        if not votes:
            return {"best_class": None, "confidence": 0.0,
                    "separation": 0.0, "entropy": 1.0, "class_probs": {}}
        total = sum(votes.values())
        if total == 0:
            return {"best_class": None, "confidence": 0.0,
                    "separation": 0.0, "entropy": 1.0, "class_probs": {}}
        probs    = {k: v / total for k, v in votes.items()}
        sorted_p = sorted(probs.values(), reverse=True)
        best_cls = max(probs, key=probs.get)
        conf     = sorted_p[0]
        sep      = conf - (sorted_p[1] if len(sorted_p) > 1 else 0.0)
        n   = max(len(probs), 2)
        ent = -sum(p * math.log2(p) for p in sorted_p if p > 0) / math.log2(n)
        return {
            "best_class":  best_cls,
            "confidence":  round(conf, 4),
            "separation":  round(sep,  4),
            "entropy":     round(ent,  4),
            "class_probs": {k: round(v, 4) for k, v in probs.items()},
        }

    def compute_all_discriminative_scores(self) -> int:
        """
        Recalcula discriminative_scores de todas as moleculas.
        Chame após grandes lotes de inserção para manter scores atualizados.
        Retorna número de moléculas atualizadas.
        """
        updated = 0
        with self._lock:
            for mol_id, rec in self.molecules.items():
                scores = self._compute_disc_scores(rec.get("complexity_votes", {}))
                if rec.get("discriminative_scores") != scores:
                    rec["discriminative_scores"] = scores
                    updated += 1
            if updated:
                self._dirty = True
        if updated:
            self.save()
        return updated

    def get_discriminative_hint(self, mol_id: str) -> dict:
        """
        Retorna hint de complexidade com informação discriminativa:
        label, confidence [0,1], separation [0,1], entropy [0,1] e
        reliable (True quando conf>0.6 e sep>0.2).
        """
        rec = self.molecules.get(mol_id)
        if not rec:
            return {"label": None, "confidence": 0., "separation": 0.,
                    "entropy": 1., "reliable": False}
        scores = rec.get("discriminative_scores") or                  self._compute_disc_scores(rec.get("complexity_votes", {}))
        return {
            "label":      scores.get("best_class"),
            "confidence": scores.get("confidence", 0.),
            "separation": scores.get("separation", 0.),
            "entropy":    scores.get("entropy", 1.),
            "reliable":   (scores.get("confidence", 0.) > 0.6 and
                           scores.get("separation",  0.) > 0.2),
        }

    def repropagate_evidence(self, mol_dir: str = None,
                              dry_run: bool = False) -> dict:
        """
        Corrige retroativamente sub-moléculas com seen_count=0 e complexity_votes={},
        resultado de um bug de propagação anterior.

        Para cada molécula com evidência confiável, propaga votos e seen_count para
        sub-moléculas zeradas. Não reparseia o dataset — usa o estado atual da biblioteca.
        Idempotente quando dry_run=True.

        mol_dir é ignorado (mantido para compatibilidade futura).
        """
        if dry_run:
            print("[!] DRY RUN — biblioteca não será modificada")

        with self._lock:
            principais = [
                (mid, rec) for mid, rec in self.molecules.items()
                if rec.get("seen_count", 0) > 0 and rec.get("complexity_votes")
            ]
            print(f"[Repropagate] {len(principais)} moléculas com evidência")

            ganhos: dict = {}
            seen_inc: dict = {}

            for mid, rec in principais:
                sig = rec["signature"]
                seen = rec["seen_count"]
                votes = rec["complexity_votes"]

                sub_sigs_lista = self.extract_sub_signatures(sig)
                for sub_sig in sub_sigs_lista:
                    if sub_sig == sig:
                        continue
                    sub_id = _signature_hash(sub_sig)
                    if sub_id not in self.molecules:
                        continue
                    # Não retroativa sub-moléculas que já tinham votos próprios
                    # (evita contar 2x quando o sub-mol foi parseado direto)
                    rec_sub = self.molecules[sub_id]
                    if rec_sub.get("seen_count", 0) > 0:
                        continue

                    seen_inc[sub_id] = seen_inc.get(sub_id, 0) + seen
                    ganhos.setdefault(sub_id, {})
                    for label, count in votes.items():
                        ganhos[sub_id][label] = ganhos[sub_id].get(label, 0) + count

            print(f"[Repropagate] {len(ganhos)} sub-moléculas serão atualizadas")
            total_votos = sum(sum(v.values()) for v in ganhos.values())
            total_seen  = sum(seen_inc.values())
            print(f"[Repropagate] Total de votos a propagar: {total_votos}")
            print(f"[Repropagate] Total de seen_count a propagar: {total_seen}")

            if len(ganhos) == 0 and len(principais) > 0:
                print(f"\n[Repropagate] INFO: 0 sub-moléculas zeradas encontradas.")
                print(f"  Isso é normal se você acabou de rodar `rebuild` — todas")
                print(f"  as sub-moléculas já receberam votos diretos do dataset.")
                print(f"  Repropagate só é útil quando há sub-moléculas com")
                print(f"  seen_count=0 que precisam herdar evidência das principais.")

            amostra = []
            for sub_id in list(ganhos.keys())[:8]:
                rec_sub = self.molecules[sub_id]
                sig_sub = rec_sub["signature"]
                votes_antes = dict(rec_sub.get("complexity_votes", {}))
                votes_depois = {**votes_antes}
                for k, v in ganhos[sub_id].items():
                    votes_depois[k] = votes_depois.get(k, 0) + v
                amostra.append((sig_sub, votes_antes, votes_depois))

            if not dry_run:
                for sub_id, inc in seen_inc.items():
                    self.molecules[sub_id]["seen_count"] += inc
                for sub_id, novos_votos in ganhos.items():
                    rec_sub = self.molecules[sub_id]
                    votes = rec_sub.setdefault("complexity_votes", {})
                    for label, n in novos_votos.items():
                        votes[label] = votes.get(label, 0) + n
                    rec_sub["discriminative_scores"] =                         self._compute_disc_scores(votes)
                self._dirty = True

            print("[Repropagate] Concluído.")
            if not dry_run:
                self.save()

        return {
            "sub_mols_atualizadas":       len(ganhos),
            "votos_propagados":           total_votos,
            "seen_count_total_propagado": total_seen,
            "amostra":                    amostra,
            "dry_run":                    dry_run,
        }

    def diagnose(self) -> dict:
        """
        Diagnostica o estado da biblioteca, contando moléculas por formato de assinatura,
        seen_count e complexity_votes. Imprime relatório e retorna dict de estatísticas.
        """
        stats = {
            "total":              len(self.molecules),
            "hierarquica":        0,
            "comunidade":         0,
            "simples":            0,
            "com_seen_count":     0,
            "com_votos":          0,
            "hier_com_votos":     0,
            "com_com_votos":      0,
            "simples_com_votos":  0,
        }

        amostras_zeradas = []
        amostras_com_votos = []

        for mol_id, rec in self.molecules.items():
            sig = rec.get("signature", "")
            seen = rec.get("seen_count", 0)
            votes = rec.get("complexity_votes", {})

            if "(" in sig:
                tipo = "hierarquica"
            elif sig.startswith("{") and sig.endswith("}"):
                tipo = "comunidade"
            else:
                tipo = "simples"
            stats[tipo] += 1

            if seen > 0:
                stats["com_seen_count"] += 1
            if votes:
                stats["com_votos"] += 1
                _key_map = {
                    "hierarquica": "hier_com_votos",
                    "comunidade":  "com_com_votos",
                    "simples":     "simples_com_votos",
                }
                stats[_key_map[tipo]] += 1
                if len(amostras_com_votos) < 3:
                    amostras_com_votos.append((sig[:60], seen, dict(list(votes.items())[:3])))
            else:
                if seen == 0 and len(amostras_zeradas) < 3 and tipo != "comunidade":
                    amostras_zeradas.append((sig[:60], tipo))

        print(f"\n{'='*55}")
        print(f"  DIAGNÓSTICO DA BIBLIOTECA MOLECULAR")
        print(f"{'='*55}")
        print(f"  Total de moléculas: {stats['total']}")
        print()
        print(f"  Por formato de assinatura:")
        print(f"    Hierárquica  (For(For))  : {stats['hierarquica']}")
        print(f"    Comunidade   ({{tipo:n}})  : {stats['comunidade']}")
        print(f"    Simples      (For)       : {stats['simples']}")
        print()
        print(f"  Estado:")
        print(f"    Com seen_count > 0       : {stats['com_seen_count']} "
              f"({100*stats['com_seen_count']/max(stats['total'],1):.1f}%)")
        print(f"    Com complexity_votes     : {stats['com_votos']} "
              f"({100*stats['com_votos']/max(stats['total'],1):.1f}%)")

        if amostras_com_votos:
            print(f"\n  Amostras COM votos:")
            for sig, seen, votes in amostras_com_votos:
                print(f"    [{seen:5d}] {sig}")
                print(f"            votos: {votes}")

        if amostras_zeradas:
            print(f"\n  Amostras ZERADAS (não-comunidade):")
            for sig, tipo in amostras_zeradas:
                print(f"    [{tipo:11s}] {sig}")

        print()
        if stats["com_votos"] == 0:
            print(f"  [X] CRÍTICO: Nenhuma molécula tem votos. "
                  f"register_molecule não está funcionando.")
        elif stats["com_seen_count"] < stats["total"] * 0.1:
            print(f"  [!] AVISO: Apenas {stats['com_seen_count']} moléculas têm "
                  f"seen_count > 0. As outras precisam de propagação.")
        else:
            print(f"  [OK] Biblioteca em estado coerente.")
        print(f"{'='*55}\n")

        return stats

    def rebuild_from_mol_jsons(self, mol_dir: str,
                                 dry_run: bool = False,
                                 max_files: int = None) -> dict:
        """
        Reconstrói a biblioteca a partir dos mol.json no disco, sem reparsear código-fonte.
        Útil quando a biblioteca está sub-povoada mas os mol.json já existem.

        Não limpa a biblioteca antes — para recomeçar do zero, delete
        biblioteca_molecular.json antes de chamar. dry_run apenas conta sem modificar.
        """
        import os
        if not os.path.isdir(mol_dir):
            print(f"[X] Pasta nao encontrada: {mol_dir}")
            return {"erro": "pasta_nao_encontrada"}

        if dry_run:
            print("[!] DRY RUN — biblioteca nao sera modificada")

        caminhos = []
        for root, _, files in os.walk(mol_dir):
            for fn in files:
                if fn.endswith(".mol.json"):
                    caminhos.append(os.path.join(root, fn))
        if max_files:
            caminhos = caminhos[:max_files]

        print(f"[Rebuild] {len(caminhos)} mol.json encontrados")

        stats = {
            "lidos":        0,
            "registrados":  0,
            "sem_label":    0,
            "sem_signature":0,
            "erro_json":    0,
            "function_graphs_processados": 0,
        }

        for i, path in enumerate(caminhos):
            if i % 2000 == 0 and i > 0:
                print(f"  [{i}/{len(caminhos)}] registrados={stats['registrados']} "
                      f"sem_label={stats['sem_label']}")

            try:
                with open(path, encoding="utf-8") as f:
                    mol = json.load(f)
            except (json.JSONDecodeError, OSError):
                stats["erro_json"] += 1
                continue
            stats["lidos"] += 1

            # Coleta o mol raiz + function_graphs como fontes independentes
            fontes = [mol]
            extra = mol.get("extra", {})
            fgs = extra.get("function_graphs") or mol.get("function_graphs", [])
            fontes.extend(fgs)
            if fgs:
                stats["function_graphs_processados"] += len(fgs)

            for fonte in fontes:
                sig = fonte.get("signature", "")
                if not sig:
                    stats["sem_signature"] += 1
                    continue

                # Function_graphs herdam metadata do mol mãe, podendo sobrescrever
                meta_fonte = fonte.get("metadata", {}) or {}
                meta_raiz  = mol.get("metadata", {}) or {}
                meta = {**meta_raiz, **meta_fonte}

                lang = meta.get("language") or "unknown"

                label = (
                    fonte.get("complexity_label") or
                    mol.get("complexity_label") or
                    meta.get("complexity") or
                    meta.get("time_complexity")
                )

                if label is None or label == "" or label == -1 or label == "-1":
                    stats["sem_label"] += 1
                    label = None

                if not dry_run:
                    atoms_d = fonte.get("atoms", [])
                    edges_d = fonte.get("edges", [])
                    self.register_molecule(
                        signature=sig, language=lang,
                        complexity_label=label,
                        atoms=atoms_d, edges=edges_d,
                    )
                stats["registrados"] += 1

        print(f"\n{'='*55}")
        print(f"  REBUILD DA BIBLIOTECA — Resultado")
        print(f"{'='*55}")
        print(f"  Arquivos lidos        : {stats['lidos']}")
        print(f"  Function_graphs       : {stats['function_graphs_processados']}")
        print(f"  Registros feitos      : {stats['registrados']}")
        print(f"  Sem signature         : {stats['sem_signature']}")
        print(f"  Sem label             : {stats['sem_label']} "
              f"(registrados mesmo assim, sem voto)")
        print(f"  Erros de JSON         : {stats['erro_json']}")
        if dry_run:
            print(f"\n  [DRY RUN] Nada foi modificado.")
        print(f"{'='*55}\n")

        return stats

    def get_full_summary(self) -> dict:
        return {
            "molecules": self.molecules,
            "edge_pairs": self.edge_pairs,
        }
