"""
Leitor Atômico: extrai cada nó da ParseNode como um átomo com propriedades
e metadados semânticos. Suporta todas as linguagens via leitor_base.

A travessia DFS via walk_named() garante consistência de IDs entre os
leitores atômico, topológico e de fluxo.
"""
__version__ = "1.1"

import ast as _pyast
from dataclasses import dataclass, field
from typing import Optional

from leitor_base import ParseNode, LeitorBase
from biblioteca_atomica import BibliotecaAtomica


def _extract_props_from_parsenode(node: ParseNode) -> dict:
    """Extrai propriedades primitivas de uma ParseNode."""
    props: dict = {}

    if node.start_line:
        props["lineno"] = node.start_line
        if node.start_col is not None:
            props["col_offset"] = node.start_col
    if node.end_line:
        props["end_lineno"] = node.end_line

    # Para Python: usa os _fields escalares guardados no ParseNode
    # (inclui campos que podem ser None, como returns, type_comment, etc.)
    if node.py_primitive_fields:
        props.update(node.py_primitive_fields)

    # tree-sitter: nós como FunctionDef têm nome em named_fields['name']
    # enquanto Python AST guarda em py_primitive_fields['name'].
    # Extrai o nome antes de processar node.text para cobrir ambos os casos.
    if "name" not in props and "name" in node.named_fields:
        name_child = node.named_fields["name"]
        if name_child.text:
            props["name"] = name_child.text
    # Texto para nós folha (identificadores, literais, etc.)
    # Sobrescreve somente os campos de texto que são mais precisos aqui
    if node.text:
        if node.canonical_type == "Name":
            props["id"] = node.text
        elif node.canonical_type == "Constant":
            # py_primitive_fields já tem "value" — só atualiza se melhor
            if "value" not in props:
                val = node.text
                for cast in (int, float):
                    try:
                        props["value"] = cast(val)
                        break
                    except (ValueError, TypeError):
                        pass
                else:
                    props["value"] = val[:100]
        elif node.canonical_type == "Attribute":
            props["attr"] = node.text
        else:
            if len(node.text) <= 100 and "name" not in props:
                props["name"] = node.text

    return props


@dataclass
class Atom:
    atom_id: int
    atom_type: str          # tipo canônico (convenção Python AST)
    language: str
    properties: dict
    category: str = "UNKNOWN"
    complexity_relevant: bool = False
    soft_complexity: list = None   # distribuição empírica de complexidade (8 floats)

    def to_dict(self) -> dict:
        d = {
            "id": self.atom_id,
            "type": self.atom_type,
            "language": self.language,
            "category": self.category,
            "complexity_relevant": self.complexity_relevant,
            "properties": self.properties,
        }
        if self.soft_complexity is not None:
            d["soft_complexity"] = self.soft_complexity
        return d


class AtomicParser:
    """
    Extrai átomos de código em qualquer linguagem suportada.

    Usa walk_named() sobre a ParseNode raiz (DFS, apenas nós is_named=True),
    garantindo que atom_id N refere ao mesmo nó nos leitores atômico,
    topológico e de fluxo.
    """

    def __init__(self, library: BibliotecaAtomica):
        self.library = library
        self.base = LeitorBase()

    def parse_code(self, code_str: str, language: str) -> list:
        """
        Analisa um código e retorna a lista de átomos (formato dict).

        Args:
            code_str: código-fonte como string
            language: "python", "java", "javascript", "c", "cpp", "csharp", "php"
        """
        root = self.base.parse(code_str, language)
        atoms = []
        counter = 0

        for node in root.walk_named():
            canonical_type = node.canonical_type
            props_observed = _extract_props_from_parsenode(node)

            # Auto-construção da biblioteca
            self.library.register_atom(language, canonical_type,
                                       list(props_observed.keys()))

            # Classificação com propriedades completas (None para ausentes)
            full_props = self.library.classify_properties(
                language, canonical_type, props_observed
            )

            counter += 1
            atom = Atom(
                atom_id=counter,
                atom_type=canonical_type,
                language=language,
                properties=full_props,
                category=self.library.get_category(canonical_type),
                complexity_relevant=self.library.is_complexity_relevant(canonical_type),
                soft_complexity=self.library.get_soft_complexity_vector(
                    language, canonical_type),
            )
            atoms.append(atom.to_dict())

        return atoms

    def parse_file(self, file_path: str) -> list | None:
        """Detecta linguagem automaticamente e analisa o arquivo."""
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
    from biblioteca_atomica import BibliotecaAtomica

    lib = BibliotecaAtomica()
    leitor = AtomicParser(lib)

    codes = {
        "python": """
def bubble_sort(arr):
    n = len(arr)
    for i in range(n):
        for j in range(n - 1):
            if arr[j] > arr[j + 1]:
                arr[j], arr[j + 1] = arr[j + 1], arr[j]
""",
        "java": """
public class Foo {
    public int[] twoSum(int[] nums, int target) {
        for (int i = 0; i < nums.length; i++) {
            for (int j = i + 1; j < nums.length; j++) {
                if (nums[i] + nums[j] == target) return new int[]{i, j};
            }
        }
        return new int[]{};
    }
}
""",
    }

    for lang, code in codes.items():
        atoms = leitor.parse_code(code, lang)
        relevant = [a for a in atoms if a["complexity_relevant"]]
        print(f"\n[{lang}] {len(atoms)} átomos | {len(relevant)} relevantes para complexidade")
        for a in relevant:
            print(f"  [{a['id']:3d}] {a['type']:<20} [{a['category']}]")
