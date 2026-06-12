"""
Leitor de Fluxo: extrai o Grafo de Fluxo de Controle (CFG) multi-linguagem.

Para Python (via ast): CFG preciso com todos os tipos de aresta.
Para outras linguagens (via leitor_base/tree-sitter ou extrator estrutural):
  CFG baseado em correspondência de nomes de campo (body, condition, etc.)
  e heurísticas de tipo de nó.

Tipos de aresta:
  seq          — sequência entre declarações
  func_entry   — FunctionDef → primeiro nó do corpo
  branch_true  — If → ramo verdadeiro
  branch_false — If → ramo falso/else
  loop_entry   — For/While → corpo do loop
  loop_back    — back-edge: saída do corpo → nó do loop
  loop_exit    — For/While com else → else
  call         — Call → FunctionDef alvo
  exception    — Try → handler
"""
__version__ = "1.4"

from dataclasses import dataclass
from collections import defaultdict

from leitor_base import ParseNode, LeitorBase
from leitor_atomico import _extract_props_from_parsenode, Atom
from biblioteca_atomica import BibliotecaAtomica
from biblioteca_fluxo import BibliotecaFluxo


# Tipos de nó de controle de fluxo por grupo semântico
_LOOP_TYPES = frozenset({"For", "While"})
_BRANCH_TYPES = frozenset({"If", "Match"})
_FUNC_TYPES = frozenset({"FunctionDef", "AsyncFunctionDef", "Lambda", "ClassDef"})
_RETURN_TYPES = frozenset({"Return", "Break", "Continue", "Raise"})
_TRY_TYPES = frozenset({"Try"})
_CALL_TYPES = frozenset({"Call"})


@dataclass
class ArestaFluxo:
    source_id: int
    target_id: int
    flow_type: str

    def to_dict(self) -> dict:
        return {
            "source": self.source_id,
            "target": self.target_id,
            "type": self.flow_type,
        }


class FlowParser:
    """
    Constrói o CFG de código multi-linguagem em duas fases: atribui IDs em
    DFS walk_named() (mesma ordem que AtomicParser) e em seguida constrói
    as arestas de fluxo usando esses IDs.
    """

    def __init__(self, lib_atomic: BibliotecaAtomica,
                 lib_fluxo: BibliotecaFluxo):
        self.lib_atomic = lib_atomic
        self.lib_fluxo = lib_fluxo
        self.base = LeitorBase()

    def parse_code(self, code_str: str, language: str) -> dict:
        root = self.base.parse(code_str, language)

        # Fase 1: atribui IDs (DFS walk_named, mesma ordem que AtomicParser)
        id_map: dict = {}
        atoms_list = []
        counter = 0

        for node in root.walk_named():
            ctype = node.canonical_type
            props_obs = _extract_props_from_parsenode(node)
            self.lib_atomic.register_atom(language, ctype, list(props_obs.keys()))
            full_props = self.lib_atomic.classify_properties(language, ctype, props_obs)
            counter += 1
            id_map[id(node)] = counter
            atoms_list.append(Atom(
                atom_id=counter, atom_type=ctype, language=language,
                properties=full_props,
                category=self.lib_atomic.get_category(ctype),
                complexity_relevant=self.lib_atomic.is_complexity_relevant(ctype),
            ).to_dict())

        # Pré-varredura: registra todas as funções para resolver chamadas.
        # tree-sitter: FunctionDef.text="" (não-folha), nome em named_fields['name'].
        # Python AST: FunctionDef.text contém o nome diretamente.
        func_map: dict = {}
        for node in root.walk_named():
            if node.canonical_type not in _FUNC_TYPES:
                continue
            name = node.text or ""
            if not name and "name" in node.named_fields:
                name_child = node.named_fields["name"]
                name = name_child.text or ""
            if name:
                func_map[name] = id_map[id(node)]

        # Fase 2: arestas de fluxo — estado em atributos de instância
        # (evita o antipadrão lista-como-ponteiro [0])
        self._flow_edges: list = []
        self._current_depth: int = 0
        self._max_depth: int = 0

        named_stmts = [c for c in root.children if c.is_named]
        self._process_stmts(named_stmts, id_map, func_map)

        flow_edges     = self._flow_edges
        max_loop_depth = self._max_depth

        # Auto-construção das bibliotecas
        flow_batch = [
            (atoms_list[e.source_id - 1]["type"] if e.source_id <= len(atoms_list) else "?",
             e.flow_type,
             atoms_list[e.target_id - 1]["type"] if e.target_id <= len(atoms_list) else "?")
            for e in flow_edges
        ]
        self.lib_fluxo.batch_register(language, flow_batch, max_loop_depth)

        return {
            "flow_edges": [e.to_dict() for e in flow_edges],
            "max_loop_depth": max_loop_depth,
        }

    def _process_stmts(self, stmts: list, id_map: dict, func_map: dict) -> list:
        """
        Processa uma sequência de nós e cria arestas seq entre consecutivos.
        Estado de profundidade em self._current_depth / self._max_depth.
        Retorna lista de IDs de saída (exit points) do bloco.
        """
        if not stmts:
            return []

        exits = self._process_one(stmts[0], id_map, func_map)

        for stmt in stmts[1:]:
            node_id = id_map.get(id(stmt), -1)
            if node_id < 0:
                continue
            for exit_id in exits:
                self._flow_edges.append(ArestaFluxo(exit_id, node_id, "seq"))
            exits = self._process_one(stmt, id_map, func_map)

        return exits

    # Nós contêiner que envolvem statements reais (tree-sitter Python)
    # ex: expression_statement envolve assignment, call, etc.
    _TRANSPARENT_STMTS = frozenset({"Expr"})

    def _process_one(self, node: ParseNode, id_map: dict, func_map: dict) -> list:
        """Despacha o processamento de um nó pelo seu tipo canônico."""
        ctype   = node.canonical_type
        node_id = id_map.get(id(node), -1)

        # tree-sitter: expression_statement wraps the real statement.
        # Processar os filhos diretamente para que o nó real apareça no CFG.
        if ctype in self._TRANSPARENT_STMTS:
            named_children = [c for c in node.children if c.is_named]
            if named_children:
                return self._process_stmts(named_children, id_map, func_map)
            return [node_id] if node_id >= 0 else []

        if ctype in _FUNC_TYPES:
            return self._process_func(node, node_id, id_map, func_map)
        elif ctype in _LOOP_TYPES:
            return self._process_loop(node, node_id, id_map, func_map)
        elif ctype in _BRANCH_TYPES:
            return self._process_branch(node, node_id, id_map, func_map)
        elif ctype in _TRY_TYPES:
            return self._process_try(node, node_id, id_map, func_map)
        elif ctype in _RETURN_TYPES:
            self._detect_calls(node, node_id, id_map, func_map)
            return []
        else:
            self._detect_calls(node, node_id, id_map, func_map)
            return [node_id] if node_id >= 0 else []

    # Tipos de nó que são apenas contêineres de lista de statements
    # (usados pelo tree-sitter para envolver o corpo de funções/loops)
    _BLOCK_TYPES = frozenset({"block", "statement_block", "compound_statement",
                              "body", "suite", "do_clause"})

    def _get_field_children(self, node: ParseNode, *fnames) -> list:
        """
        Retorna filhos cujo field_name está em fnames, desembrulhando
        nós contêiner ("block", "statement_block", etc.) automaticamente.
        tree-sitter encapsula listas de statements num nó "block" intermediário;
        o Python AST nativo retorna os statements diretamente.
        """
        result = [c for c in node.children
                  if c.is_named and c.field_name in fnames]
        if result:
            if len(result) == 1 and result[0].canonical_type in self._BLOCK_TYPES:
                inner = [c for c in result[0].children if c.is_named]
                return inner if inner else result
            return result
        # Fallback tree-sitter: tenta named_fields
        for fn in fnames:
            child = node.named_fields.get(fn)
            if child and child.is_named:
                if child.canonical_type in self._BLOCK_TYPES:
                    inner = [c for c in child.children if c.is_named]
                    return inner if inner else [child]
                block = [c for c in child.children if c.is_named]
                return block if block else [child]
        return []

    def _get_body(self, node: ParseNode) -> list:
        """Obtém declarações do campo body (ou equivalente)."""
        stmts = self._get_field_children(node, "body", "consequence", "then")
        if stmts:
            return stmts
        # Fallback: filhos named que não parecem ser cabeçalho do nó
        skip_ftypes = {"Name","Call","Compare","BoolOp","BinOp","BoolOp",
                       "arguments","arg","Attribute","Constant","Subscript"}
        skip_fields = {"condition","alternative","else_clause","parameters",
                       "update","init","initializer","iter","target","test"}
        return [c for c in node.children
                if c.is_named
                and c.canonical_type not in skip_ftypes
                and c.field_name not in skip_fields]

    def _get_else(self, node: ParseNode) -> list:
        """Obtém declarações do campo orelse/else."""
        return self._get_field_children(node, "orelse", "alternative", "else_clause")

    def _process_func(self, node, node_id, id_map, func_map):
        body = self._get_body(node)
        named_body = [c for c in body if c.is_named]
        if named_body:
            first_id = id_map.get(id(named_body[0]), -1)
            if first_id >= 0:
                self._flow_edges.append(ArestaFluxo(node_id, first_id, "func_entry"))
            self._process_stmts(named_body, id_map, func_map)
        return [node_id]

    def _process_loop(self, node, node_id, id_map, func_map):
        self._current_depth += 1
        if self._current_depth > self._max_depth:
            self._max_depth = self._current_depth

        body = self._get_body(node)
        named_body = [c for c in body if c.is_named]
        if named_body:
            first_id = id_map.get(id(named_body[0]), -1)
            if first_id >= 0:
                self._flow_edges.append(ArestaFluxo(node_id, first_id, "loop_entry"))
            body_exits = self._process_stmts(named_body, id_map, func_map)
            for exit_id in body_exits:
                self._flow_edges.append(ArestaFluxo(exit_id, node_id, "loop_back"))

        self._current_depth -= 1

        else_stmts = self._get_else(node)
        if else_stmts:
            first_else = id_map.get(id(else_stmts[0]), -1)
            if first_else >= 0:
                self._flow_edges.append(ArestaFluxo(node_id, first_else, "loop_exit"))
            return self._process_stmts(else_stmts, id_map, func_map)
        return [node_id]

    def _process_branch(self, node, node_id, id_map, func_map):
        exits = []

        body = self._get_body(node)
        named_body = [c for c in body if c.is_named]
        if named_body:
            first_id = id_map.get(id(named_body[0]), -1)
            if first_id >= 0:
                self._flow_edges.append(ArestaFluxo(node_id, first_id, "branch_true"))
            exits.extend(self._process_stmts(named_body, id_map, func_map))

        else_stmts = self._get_else(node)
        if else_stmts:
            first_else = id_map.get(id(else_stmts[0]), -1)
            if first_else >= 0:
                self._flow_edges.append(ArestaFluxo(node_id, first_else, "branch_false"))
            exits.extend(self._process_stmts(else_stmts, id_map, func_map))
        else:
            exits.append(node_id)   # sem else: fluxo continua direto

        return exits

    def _process_try(self, node, node_id, id_map, func_map):
        exits = []
        body = self._get_body(node)
        named_body = [c for c in body if c.is_named]
        if named_body:
            first_id = id_map.get(id(named_body[0]), -1)
            if first_id >= 0:
                self._flow_edges.append(ArestaFluxo(node_id, first_id, "seq"))
            exits.extend(self._process_stmts(named_body, id_map, func_map))
        for child in node.children:
            if child.canonical_type == "ExceptHandler":
                handler_id = id_map.get(id(child), -1)
                if handler_id >= 0:
                    self._flow_edges.append(ArestaFluxo(node_id, handler_id, "exception"))
                handler_body = [c for c in child.children if c.is_named]
                if handler_body:
                    first_h = id_map.get(id(handler_body[0]), -1)
                    if first_h >= 0:
                        self._flow_edges.append(ArestaFluxo(handler_id, first_h, "seq"))
                    exits.extend(self._process_stmts(handler_body, id_map, func_map))
        return exits or [node_id]

    def _detect_calls(self, node: ParseNode, stmt_id: int,
                      id_map: dict, func_map: dict):
        """Detecta chamadas de função e cria arestas 'call'."""
        for child in node.walk_named():
            if child.canonical_type not in _CALL_TYPES:
                continue
            call_id = id_map.get(id(child), -1)
            if call_id < 0:
                continue
            func_name = None
            for grandchild in child.children:
                if grandchild.canonical_type == "Name" and grandchild.text:
                    func_name = grandchild.text
                    break
                elif grandchild.canonical_type == "Attribute" and grandchild.text:
                    func_name = grandchild.text
                    break
            if func_name and func_name in func_map:
                self._flow_edges.append(ArestaFluxo(call_id, func_map[func_name], "call"))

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
    from collections import Counter

    lib_a = BibliotecaAtomica()
    lib_f = BibliotecaFluxo()
    leitor = FlowParser(lib_a, lib_f)

    casos = {
        "O(n²) Python": ("python", """
def bubble_sort(arr):
    n = len(arr)
    for i in range(n):
        for j in range(n - 1):
            if arr[j] > arr[j + 1]:
                arr[j], arr[j + 1] = arr[j + 1], arr[j]
"""),
        "O(2^n) recursão": ("python", """
def power_set(nums):
    result = []
    def backtrack(index, path):
        if index == len(nums):
            result.append(path[:])
            return
        backtrack(index + 1, path)
        backtrack(index + 1, path)
    backtrack(0, [])
    return result
"""),
        "O(n²) Java": ("java", """
public void bubbleSort(int[] arr) {
    for (int i = 0; i < arr.length; i++) {
        for (int j = 0; j < arr.length - 1; j++) {
            if (arr[j] > arr[j+1]) {
                int temp = arr[j];
                arr[j] = arr[j+1];
                arr[j+1] = temp;
            }
        }
    }
}
"""),
    }

    for nome, (lang, code) in casos.items():
        result = leitor.parse_code(code, lang)
        tipos = Counter(e["type"] for e in result["flow_edges"])
        print(f"\n{nome} (max_depth={result['max_loop_depth']})")
        for tipo, n in sorted(tipos.items()):
            print(f"  {tipo:<15}: {n}")
