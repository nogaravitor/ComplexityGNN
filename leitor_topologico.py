"""
Leitor Topológico: extrai conexões estruturais entre átomos (enlace e sequência).
Suporta todas as linguagens via leitor_base.

  "enlace"    — relação pai → filho na árvore (nesting estrutural)
  "sequencia" — ordem de aparição de irmãos no mesmo campo lista
"""
__version__ = "1.1"

from dataclasses import dataclass

from leitor_base import ParseNode, LeitorBase
from leitor_atomico import AtomicParser, _extract_props_from_parsenode, Atom
from biblioteca_atomica import BibliotecaAtomica
from biblioteca_topologica import BibliotecaTopologica


@dataclass
class Aresta:
    source_id: int
    target_id: int
    connection_type: str   # "enlace" | "sequencia"

    def to_dict(self) -> dict:
        return {
            "source": self.source_id,
            "target": self.target_id,
            "type": self.connection_type,
        }


class TopologicalParser:
    """
    Extrai os átomos e suas conexões estruturais de código multi-linguagem.
    A travessia DFS usa walk_named() — mesma ordem que AtomicParser e FlowParser —
    garantindo consistência de IDs entre passes.
    """

    def __init__(self, lib_atomic: BibliotecaAtomica,
                 lib_topo: BibliotecaTopologica):
        self.lib_atomic = lib_atomic
        self.lib_topo = lib_topo
        self.base = LeitorBase()

    def parse_code(self, code_str: str, language: str) -> dict:
        """Analisa um código e retorna átomos + arestas topológicas."""
        root = self.base.parse(code_str, language)
        atoms = []
        edges = []
        counter = 0
        node_to_id: dict = {}

        for node in root.walk_named():
            ctype = node.canonical_type
            props_obs = _extract_props_from_parsenode(node)
            self.lib_atomic.register_atom(language, ctype, list(props_obs.keys()))
            full_props = self.lib_atomic.classify_properties(language, ctype, props_obs)

            counter += 1
            node_to_id[id(node)] = counter
            atoms.append(Atom(
                atom_id=counter,
                atom_type=ctype,
                language=language,
                properties=full_props,
                category=self.lib_atomic.get_category(ctype),
                complexity_relevant=self.lib_atomic.is_complexity_relevant(ctype),
            ).to_dict())

        topo_batch = []
        self._build_edges(root, node_to_id, edges, topo_batch, language)
        self.lib_topo.batch_register(language, topo_batch)

        return {
            "atoms": atoms,
            "edges": [e.to_dict() for e in edges],
        }

    def _build_edges(self, node: ParseNode, id_map: dict,
                     edges: list, topo_batch: list, language: str):
        """Percorre a árvore e constrói as arestas de enlace e sequência."""
        if not node.is_named:
            for child in node.children:
                self._build_edges(child, id_map, edges, topo_batch, language)
            return

        current_id = id_map.get(id(node))
        if current_id is None:
            return

        named_children = [c for c in node.children if c.is_named]

        for i, child in enumerate(named_children):
            child_id = id_map.get(id(child))
            if child_id is None:
                continue

            edges.append(Aresta(current_id, child_id, "enlace"))
            topo_batch.append((node.canonical_type, "enlace", child.canonical_type))

            if i > 0:
                prev_child = named_children[i - 1]
                prev_id = id_map.get(id(prev_child))
                if prev_id:
                    edges.append(Aresta(prev_id, child_id, "sequencia"))
                    topo_batch.append((prev_child.canonical_type, "sequencia",
                                       child.canonical_type))

            self._build_edges(child, id_map, edges, topo_batch, language)

    def parse_file(self, file_path: str) -> dict | None:
        language = self.base.detect_language(file_path)
        if not language:
            return None
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                code = f.read()
            return self.parse_code(code, language)
        except (OSError, UnicodeDecodeError):
            return None


if __name__ == "__main__":
    lib_a = BibliotecaAtomica()
    lib_t = BibliotecaTopologica()
    leitor = TopologicalParser(lib_a, lib_t)

    code = """
def calcular(x):
    resultado = 0
    for i in range(x):
        if i % 2 == 0:
            resultado = resultado + i
    return resultado
"""
    result = leitor.parse_code(code, "python")
    enlace = sum(1 for e in result["edges"] if e["type"] == "enlace")
    seq = sum(1 for e in result["edges"] if e["type"] == "sequencia")
    print(f"Átomos: {len(result['atoms'])}")
    print(f"Arestas enlace: {enlace} | sequencia: {seq}")
    print(f"Padrões na biblioteca: {len(lib_t.patterns)}")
