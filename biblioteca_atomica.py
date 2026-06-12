"""
Biblioteca Atômica: tipos de nós, suas propriedades e votos suaves de complexidade.
Votos suaves armazenam a distribuição empírica de classes de complexidade por tipo de nó.
"""
__version__ = "2.1"

import json, os

def _normalizar_label(raw: str):
    """
    Converte um label bruto para a forma canônica (ex: "O(n²)").
    Retorna None para labels compostos sem classe única (ex: "O(N * W)"),
    que não devem votar em nenhuma classe específica.
    """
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
        return raw  # fallback sem feature_builder

ATOM_CATEGORIES = {
    "If":"CONTROL","For":"CONTROL","While":"CONTROL","AsyncFor":"CONTROL",
    "With":"CONTROL","AsyncWith":"CONTROL","Try":"CONTROL",
    "ExceptHandler":"CONTROL","Break":"CONTROL","Continue":"CONTROL",
    "Return":"CONTROL","Raise":"CONTROL","Assert":"CONTROL",
    "Match":"CONTROL","match_case":"CONTROL","IfExp":"CONTROL",
    "Module":"STRUCTURAL","FunctionDef":"STRUCTURAL","AsyncFunctionDef":"STRUCTURAL",
    "ClassDef":"STRUCTURAL","Lambda":"STRUCTURAL","arguments":"STRUCTURAL","arg":"STRUCTURAL",
    "Assign":"DATA_FLOW","AugAssign":"DATA_FLOW","AnnAssign":"DATA_FLOW",
    "Delete":"DATA_FLOW","Global":"DATA_FLOW","Nonlocal":"DATA_FLOW",
    "Call":"OPERATION","BinOp":"OPERATION","UnaryOp":"OPERATION",
    "BoolOp":"OPERATION","Compare":"OPERATION",
    "List":"LITERAL","Tuple":"LITERAL","Dict":"LITERAL","Set":"LITERAL","Constant":"LITERAL",
    "Name":"ACCESS","Attribute":"ACCESS","Subscript":"ACCESS","Slice":"ACCESS",
    "ListComp":"COMPREHENSION","SetComp":"COMPREHENSION","DictComp":"COMPREHENSION",
    "GeneratorExp":"COMPREHENSION","comprehension":"COMPREHENSION",
    "Import":"IMPORT","ImportFrom":"IMPORT",
    "Expr":"STATEMENT","Pass":"STATEMENT",
    "Add":"OPERATOR","Sub":"OPERATOR","Mult":"OPERATOR","Div":"OPERATOR",
    "FloorDiv":"OPERATOR","Mod":"OPERATOR","Pow":"OPERATOR",
    "Eq":"COMPARATOR","NotEq":"COMPARATOR","Lt":"COMPARATOR","LtE":"COMPARATOR",
    "Gt":"COMPARATOR","GtE":"COMPARATOR","And":"LOGICAL","Or":"LOGICAL",
    "Load":"CTX","Store":"CTX","Del":"CTX",
}
COMPLEXITY_RELEVANT_CATEGORIES = frozenset({"CONTROL","STRUCTURAL","COMPREHENSION","OPERATION"})
NUM_CLASSES = 8

class BibliotecaAtomica:
    def __init__(self, library_path=None):
        self.library_path = library_path
        self.registered_atoms = {}
        self.complexity_votes = {}
        self._load()

    @staticmethod
    def _key(language, atom_type):
        return f"{language}::{atom_type}"

    def _load(self):
        if not self.library_path or not os.path.exists(self.library_path):
            return
        try:
            with open(self.library_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            for k, v in raw.get("atoms", raw).items():
                props = v.get("properties", v) if isinstance(v, dict) else v
                self.registered_atoms[k] = set(props if isinstance(props, list) else [])
            self.complexity_votes = raw.get("complexity_votes", {})
        except Exception as e:
            print(f"[!] BibliotecaAtomica: {e}")

    def save(self):
        if not self.library_path:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.library_path)), exist_ok=True)
        with open(self.library_path, "w", encoding="utf-8") as f:
            json.dump({"atoms": {k: {"properties": sorted(v)} for k, v in sorted(self.registered_atoms.items())},
                       "complexity_votes": self.complexity_votes}, f, indent=2, ensure_ascii=False)

    def register_atom(self, language, atom_type, properties_found, complexity_label=None):
        k = self._key(language, atom_type)
        is_new = k not in self.registered_atoms
        if is_new:
            self.registered_atoms[k] = set()
        before = len(self.registered_atoms[k])
        self.registered_atoms[k].update(properties_found)
        learned = is_new or len(self.registered_atoms[k]) > before
        if complexity_label:
            norm = _normalizar_label(complexity_label)
            if norm:
                if k not in self.complexity_votes:
                    self.complexity_votes[k] = {}
                self.complexity_votes[k][norm] = self.complexity_votes[k].get(norm, 0) + 1
            learned = True
        if learned:
            self.save()
        return learned

    def register_code_atoms(self, language, atom_types, complexity_label):
        """Registra todos os tipos de nó de um código com seu rótulo de complexidade."""
        norm = _normalizar_label(complexity_label)
        if not norm:
            return
        complexity_label = norm
        for atype in set(atom_types):
            k = self._key(language, atype)
            if k not in self.complexity_votes:
                self.complexity_votes[k] = {}
            self.complexity_votes[k][complexity_label] = self.complexity_votes[k].get(complexity_label, 0) + 1
        self.save()

    def classify_properties(self, language, atom_type, observed):
        k = self._key(language, atom_type)
        known = self.registered_atoms.get(k, set())
        all_keys = known | set(observed.keys())
        return {key: observed.get(key, None) for key in sorted(all_keys)}

    def get_soft_complexity_vector(self, language, atom_type):
        """
        Retorna vetor normalizado [NUM_CLASSES] com a distribuição empírica de complexidade.
        Se não há dados para o idioma, agrega votos de outras linguagens (cross-language fallback).
        """
        k = self._key(language, atom_type)
        votes = self.complexity_votes.get(k, {})
        if not votes:
            merged = {}
            for ek, ev in self.complexity_votes.items():
                if ek.endswith(f"::{atom_type}"):
                    for label, cnt in ev.items():
                        merged[label] = merged.get(label, 0) + cnt
            votes = merged
        if not votes:
            return [1.0 / NUM_CLASSES] * NUM_CLASSES
        total = sum(votes.values())
        vec = [0.0] * NUM_CLASSES
        try:
            from conversor_grafo import normalize_label
            for label, count in votes.items():
                idx = normalize_label(label)
                if 0 <= idx < NUM_CLASSES:
                    vec[idx] += count / total
        except ImportError:
            pass
        return vec

    def get_category(self, atom_type):
        return ATOM_CATEGORIES.get(atom_type, "UNKNOWN")

    def is_complexity_relevant(self, atom_type):
        return self.get_category(atom_type) in COMPLEXITY_RELEVANT_CATEGORIES

    def knows(self, language, atom_type):
        return self._key(language, atom_type) in self.registered_atoms
