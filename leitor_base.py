"""
Leitor Base: adaptador universal de parsing para múltiplas linguagens.

Backends (ordem de preferência):
  1. tree-sitter    — preciso, multi-linguagem (pip install tree-sitter tree-sitter-python ...)
  2. Python ast     — built-in, apenas Python
  3. StructuralExtractor — tokenizador por profundidade, sem regex backtracking

FIX: _strip_comments_and_strings usa máquina de estados O(n), não regex,
     evitando catastrophic backtracking em inputs com muitas barras escapadas.
"""
from __future__ import annotations
__version__ = "1.2"

import ast as _pyast
from dataclasses import dataclass, field
from typing import Optional

EXTENSION_TO_LANGUAGE = {
    ".py":"python",".java":"java",".js":"javascript",".ts":"javascript",
    ".mjs":"javascript",".c":"c",".h":"c",".cpp":"cpp",".cc":"cpp",
    ".cxx":"cpp",".hpp":"cpp",".cs":"csharp",".php":"php",
}

TS_TYPE_TO_CANONICAL = {
    "module":"Module","program":"Module","source_file":"Module",
    "compilation_unit":"Module","translation_unit":"Module",
    "function_definition":"FunctionDef","function_declaration":"FunctionDef",
    "method_declaration":"FunctionDef","method_definition":"FunctionDef",
    "constructor_declaration":"FunctionDef","constructor_definition":"FunctionDef",
    "async_function_definition":"AsyncFunctionDef","async_function_declaration":"AsyncFunctionDef",
    "arrow_function":"Lambda","lambda_expression":"Lambda",
    "class_declaration":"ClassDef","class_definition":"ClassDef","interface_declaration":"ClassDef",
    "for_statement":"For","enhanced_for_statement":"For","foreach_statement":"For",
    "for_in_statement":"For","for_of_statement":"For","for_each_statement":"For",
    "while_statement":"While","do_statement":"While","do_while_statement":"While",
    "if_statement":"If","else_clause":"If","elif_clause":"If","switch_statement":"If",
    "switch_expression":"If","match_statement":"Match","conditional_expression":"IfExp",
    "try_statement":"Try","catch_clause":"ExceptHandler","catch":"ExceptHandler",
    "except_clause":"ExceptHandler","throw_statement":"Raise","raise_statement":"Raise",
    "return_statement":"Return","break_statement":"Break","continue_statement":"Continue",
    "assert_statement":"Assert","with_statement":"With",
    "call":"Call","call_expression":"Call","method_invocation":"Call","invocation_expression":"Call",
    "function_call_expression":"Call","object_creation_expression":"Call","new_expression":"Call",
    "assignment_expression":"Assign","assignment_statement":"Assign",
    "assignment":"Assign",                        # tree-sitter Python: x = y
    "named_expression":"Assign",                  # tree-sitter Python: x := y (walrus)
    "pattern_list":"Assign",                      # tree-sitter Python: a, b = ...
    "variable_declarator":"Assign","variable_declaration":"Assign",
    "local_variable_declaration":"Assign","augmented_assignment":"AugAssign",
    "augmented_assignment_statement":"AugAssign",
    "compound_assignment_expression":"AugAssign",
    "binary_expression":"BinOp","unary_expression":"UnaryOp",
    "boolean_expression":"BoolOp","comparison_expression":"Compare",
    "identifier":"Name","simple_identifier":"Name","attribute":"Attribute",
    "field_access":"Attribute","member_expression":"Attribute",
    "subscript_expression":"Subscript","element_access":"Subscript",
    "integer":"Constant","integer_literal":"Constant","float_literal":"Constant",
    "string":"Constant","string_literal":"Constant","true":"Constant","false":"Constant",
    "null_literal":"Constant","boolean_literal":"Constant",
    "list":"List","array":"List","array_initializer":"List","tuple":"Tuple",
    "dictionary":"Dict","object":"Dict",
    "list_comprehension":"ListComp","set_comprehension":"SetComp",
    "dictionary_comprehension":"DictComp","generator_expression":"GeneratorExp",
    "comprehension":"comprehension",
    "import_statement":"Import","import_from_statement":"ImportFrom",
    "import_declaration":"Import","using_directive":"Import","package_declaration":"Import",
    "expression_statement":"Expr","print_statement":"Expr",
}


@dataclass
class ParseNode:
    canonical_type: str
    raw_type: str
    start_line: int
    start_col: int
    end_line: int
    is_named: bool
    text: str
    language: str
    field_name: str = ""
    py_primitive_fields: dict = field(default_factory=dict)
    children: list = field(default_factory=list)
    named_fields: dict = field(default_factory=dict)
    parent: Optional["ParseNode"] = field(default=None, repr=False)

    def walk(self):
        yield self
        for child in self.children:
            yield from child.walk()

    def walk_named(self):
        if self.is_named:
            yield self
        for child in self.children:
            yield from child.walk_named()


def _normalize(raw_type: str) -> str:
    return TS_TYPE_TO_CANONICAL.get(raw_type, raw_type)


def _strip_comments_and_strings(code: str, language: str) -> str:
    """
    Remove strings e comentários usando máquina de estados linear.
    Não usa regex — elimina catastrophic backtracking em qualquer input.
    Preserva newlines para que contagens de linha permaneçam corretas.
    """
    result = []
    i, n = 0, len(code)
    is_python = language == "python"
    is_clike  = language in ("java", "javascript", "c", "cpp", "csharp", "php")

    while i < n:
        c = code[i]

        # Python triple-quoted strings
        if is_python and code[i:i+3] in ('"""', "'''"):
            delim = code[i:i+3]; i += 3; result.append(" ")
            while i < n:
                if code[i:i+3] == delim: i += 3; break
                if code[i] == "\n": result.append("\n")
                i += 1
            continue

        # C-style block comment /* ... */
        if c == "/" and i+1 < n and code[i+1] == "*" and is_clike:
            i += 2; result.append(" ")
            while i < n:
                if code[i] == "\n": result.append("\n")
                if code[i] == "*" and i+1 < n and code[i+1] == "/": i += 2; break
                i += 1
            continue

        # C-style line comment //
        if c == "/" and i+1 < n and code[i+1] == "/" and is_clike:
            while i < n and code[i] != "\n": i += 1
            continue

        # Python/PHP hash comment
        if c == "#" and (is_python or language == "php"):
            while i < n and code[i] != "\n": i += 1
            continue

        # Quoted strings (single or double)
        if c in ('"', "'"):
            q = c; i += 1; result.append(" ")
            while i < n:
                ch = code[i]
                if ch == "\\":
                    # Bounds check: evita IndexError em string terminada por \
                    if i + 1 < n: i += 2
                    else: i += 1
                    continue
                if ch == q: i += 1; break
                if ch == "\n" and not is_python: break
                i += 1
            continue

        result.append(c); i += 1
    return "".join(result)


_TS_LANGUAGES: dict = {}

def _load_ts_language(language: str):
    if language in _TS_LANGUAGES:
        return _TS_LANGUAGES[language]
    lang_obj = None
    pkg_map = {
        "python":"tree_sitter_python","java":"tree_sitter_java",
        "javascript":"tree_sitter_javascript","c":"tree_sitter_c",
        "cpp":"tree_sitter_cpp","csharp":"tree_sitter_c_sharp","php":"tree_sitter_php",
    }
    if language in pkg_map:
        try:
            import importlib
            from tree_sitter import Language
            mod = importlib.import_module(pkg_map[language])
            lang_obj = Language(mod.language())
        except (ImportError, AttributeError):
            pass
    if lang_obj is None:
        import os
        for so_path in ["build/my-languages.so",
                        os.path.join(os.path.dirname(__file__), "build/my-languages.so")]:
            if os.path.exists(so_path):
                try:
                    from tree_sitter import Language
                    lang_obj = Language(so_path, language)
                    break
                except Exception:
                    pass
    _TS_LANGUAGES[language] = lang_obj
    return lang_obj


def _ts_to_parsenode(ts_node, language: str, code_bytes: bytes) -> ParseNode:
    raw_type = ts_node.type
    canonical = _normalize(raw_type)
    start, end = ts_node.start_point, ts_node.end_point
    text = ""
    if ts_node.child_count == 0:
        raw = code_bytes[ts_node.start_byte:ts_node.end_byte]
        decoded = raw.decode("utf-8", errors="replace")
        if len(decoded) <= 200: text = decoded
    node = ParseNode(canonical_type=canonical, raw_type=raw_type,
                     start_line=start[0]+1, start_col=start[1],
                     end_line=end[0]+1, is_named=ts_node.is_named,
                     text=text, language=language)
    for i in range(ts_node.child_count):
        child_ts = ts_node.child(i)
        child_node = _ts_to_parsenode(child_ts, language, code_bytes)
        child_node.parent = node
        fname = ts_node.field_name_for_child(i)
        if fname:
            child_node.field_name = fname
            node.named_fields[fname] = child_node
        node.children.append(child_node)
    return node


def _parse_tree_sitter(code_str: str, language: str) -> Optional[ParseNode]:
    lang_obj = _load_ts_language(language)
    if lang_obj is None: return None
    try:
        from tree_sitter import Parser
        parser = Parser(lang_obj)
        code_bytes = code_str.encode("utf-8")
        tree = parser.parse(code_bytes)
        return _ts_to_parsenode(tree.root_node, language, code_bytes)
    except Exception:
        return None


def _pyast_to_parsenode(py_node: _pyast.AST, language: str = "python") -> ParseNode:
    raw_type = type(py_node).__name__
    start_line = getattr(py_node, "lineno", 1)
    start_col  = getattr(py_node, "col_offset", 0)
    end_line   = getattr(py_node, "end_lineno", start_line)
    text = ""
    if isinstance(py_node, _pyast.Constant):
        val = str(py_node.value)
        if len(val) <= 200: text = val
    if hasattr(py_node, "id") and isinstance(py_node.id, str): text = py_node.id
    elif hasattr(py_node, "name") and isinstance(py_node.name, str): text = py_node.name
    elif hasattr(py_node, "attr") and isinstance(py_node.attr, str): text = py_node.attr
    py_prim = {}
    for _f in getattr(py_node, "_fields", ()):
        _v = getattr(py_node, _f, None)
        if isinstance(_v, (int, str, float, bool, type(None))): py_prim[_f] = _v
    node = ParseNode(canonical_type=raw_type, raw_type=raw_type,
                     start_line=start_line, start_col=start_col, end_line=end_line,
                     is_named=True, text=text, language=language,
                     py_primitive_fields=py_prim)
    for field_name, value in _pyast.iter_fields(py_node):
        if isinstance(value, list):
            for item in value:
                if isinstance(item, _pyast.AST):
                    child = _pyast_to_parsenode(item, language)
                    child.parent = node; child.field_name = field_name
                    node.children.append(child)
                    if field_name in ("body","orelse","handlers","finalbody"):
                        node.named_fields.setdefault(field_name, child)
        elif isinstance(value, _pyast.AST):
            child = _pyast_to_parsenode(value, language)
            child.parent = node; child.field_name = field_name
            node.children.append(child)
            node.named_fields[field_name] = child
    return node


def _parse_python_ast(code_str: str) -> Optional[ParseNode]:
    try:
        tree = _pyast.parse(code_str)
        return _pyast_to_parsenode(tree)
    except SyntaxError:
        return None


_CONTROL_KEYWORDS = {
    "for":"For","foreach":"For","while":"While","do":"While",
    "if":"If","elif":"If","else":"If","switch":"If",
    "try":"Try","catch":"ExceptHandler","except":"ExceptHandler",
    "return":"Return","break":"Break","continue":"Continue",
    "class":"ClassDef","def":"FunctionDef","function":"FunctionDef",
}

# C/Java: return-type + identifier pattern for function detection
_RETURN_TYPES = frozenset({"void","int","float","double","long","boolean","bool",
                           "char","string","String","auto","var","let","const",
                           "Object","List","Map","Set","Array"})

_STACKABLE = frozenset({
    "Module","FunctionDef","AsyncFunctionDef","ClassDef","Lambda",
    "For","While","If","Match","Try","With",
    "ListComp","SetComp","DictComp","GeneratorExp",
})

_HIERARCHY_TYPES = _STACKABLE | frozenset({
    "Return","Break","Continue","Raise","Assert","Assign","AugAssign","ExceptHandler",
})


def _tokenize_control(clean: str, language: str) -> list:
    """
    Tokenizes control keywords from pre-stripped code.
    Returns list of (line_num, col, canonical_type).
    Handles C-style return-type function detection without regex.
    """
    tokens = []
    lines = clean.split("\n")
    is_clike = language in ("java","javascript","c","cpp","csharp","php")

    for line_num, line in enumerate(lines, 1):
        col = 0; n = len(line)
        prev_word = ""
        while col < n:
            if line[col].isspace(): col += 1; continue
            if line[col].isalpha() or line[col] == "_":
                start = col
                while col < n and (line[col].isalnum() or line[col] == "_"): col += 1
                word = line[start:col]
                # C/Java: return-type followed by identifier — detect function
                if is_clike and prev_word in _RETURN_TYPES and word.isidentifier():
                    # Check that a '(' follows (it's a function declaration)
                    rest = line[col:].lstrip()
                    if rest and rest[0] == "(":
                        tokens.append((line_num, start, "FunctionDef"))
                elif word in _CONTROL_KEYWORDS:
                    ctype = _CONTROL_KEYWORDS[word]
                    if ctype in _HIERARCHY_TYPES:
                        tokens.append((line_num, start, ctype))
                prev_word = word
            else:
                prev_word = ""; col += 1
    return tokens


def _structural_extract(code_str: str, language: str) -> ParseNode:
    """
    Extrator estrutural hierárquico usando tokenizer + rastreamento de profundidade.
    C-like: profundidade por chaves {}. Python: por indentação.
    """
    clean = _strip_comments_and_strings(code_str, language)
    lines = clean.split("\n")

    def make_node(ct, sl, depth=0) -> ParseNode:
        n = ParseNode(ct, ct.lower(), sl, 0, sl, True, "", language)
        n._depth = depth
        return n

    root = make_node("Module", 1); root._depth = -1

    is_clike  = language in ("java","javascript","c","cpp","csharp","php")
    is_python = language == "python"

    # Depth per line — use indentation for ALL languages.
    # Works for Python natively; works for C-like when code is indented
    # (which it always is for readable code). Much simpler than brace-counting
    # and handles compact one-liner styles correctly.
    line_depths: dict = {}
    for i, line in enumerate(lines, 1):
        stripped = line.lstrip()
        if not stripped:
            line_depths[i] = 0; continue
        indent = len(line) - len(stripped)
        # Detect minimum indent step (2 or 4 spaces, or tabs)
        step = 4
        if "\t" in line:
            step = 1
        elif indent > 0 and indent % 2 == 0 and indent % 4 != 0:
            step = 2
        line_depths[i] = indent // step

    tokens = _tokenize_control(clean, language)
    seen: set = set()
    events = []
    for line_num, col, ctype in tokens:
        key = (line_num, ctype)
        if key in seen: continue
        seen.add(key)
        events.append((line_num, line_depths.get(line_num, 0), ctype))
    events.sort(key=lambda x: (x[0], x[1]))

    stack = [root]
    for line_num, depth, ctype in events:
        node = make_node(ctype, line_num, depth)
        while len(stack) > 1 and stack[-1]._depth >= depth: stack.pop()
        parent = stack[-1]
        node.parent = parent; node.field_name = "body"
        parent.children.append(node)
        if ctype in _STACKABLE: stack.append(node)

    for n in root.walk():
        if hasattr(n, "_depth"): del n._depth
    return root


class LeitorBase:
    def parse(self, code_str: str, language: str) -> ParseNode:
        language = language.lower()
        result = _parse_tree_sitter(code_str, language)
        if result is not None: return result
        if language == "python":
            result = _parse_python_ast(code_str)
            if result is not None: return result
        return _structural_extract(code_str, language)

    @staticmethod
    def detect_language(file_path: str) -> Optional[str]:
        import os
        ext = os.path.splitext(file_path)[-1].lower()
        return EXTENSION_TO_LANGUAGE.get(ext)

    @staticmethod
    def is_supported(file_path: str) -> bool:
        import os
        ext = os.path.splitext(file_path)[-1].lower()
        return ext in EXTENSION_TO_LANGUAGE


def diagnostico() -> dict:
    results = {}
    for lang in ["python","java","javascript","c","cpp","csharp","php"]:
        obj = _load_ts_language(lang)
        results[lang] = "tree-sitter" if obj else (
            "python-ast" if lang == "python" else "structural-extractor")
    return results


if __name__ == "__main__":
    print("Backends:", diagnostico())
    base = LeitorBase()
    for lang, code in [
        ("python", "def f(n):\n    for i in range(n):\n        for j in range(n): pass"),
        ("java", "public void sort(int[] a) {\n    for(int i=0;i<a.length;i++)\n        for(int j=0;j<a.length-1;j++)\n            if(a[j]>a[j+1]){int t=a[j];a[j]=a[j+1];a[j+1]=t;}}")
    ]:
        from biblioteca_molecular import BibliotecaMolecular
        tree = base.parse(code, lang)
        sig = BibliotecaMolecular.build_signature(tree)
        print(f"{lang}: {sig}")
