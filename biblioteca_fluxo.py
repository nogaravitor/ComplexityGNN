"""
Biblioteca de Fluxo: armazena e persiste padrões de fluxo de controle (CFG)
entre tipos de átomos, por linguagem.

Auto-constrói: ao encontrar um novo par (source_type, flow_type, target_type),
registra e salva em disco.

Estrutura interna:
    { "python::FunctionDef-->func_entry-->Assign": count, ... }

Uso pelo GNN:
    A biblioteca permite que a rede aprenda que:
      "loop_entry seguido de loop_entry indica O(n²)"
      "call dentro de If indica possível recursão com O(2^n)"
"""
__version__ = "1.0"

import json
import os


class BibliotecaFluxo:
    """
    Biblioteca persistente de padrões de fluxo de controle (CFG).

    Chave: "{language}::{source_type}-->{flow_type}-->{target_type}"
    Valor: contagem de ocorrências

    Além de padrões de arestas, mantém um contador de profundidade máxima
    de loop por linguagem — um sinal forte de complexidade.
    """

    FLOW_TYPES = frozenset({
        "seq", "func_entry",
        "branch_true", "branch_false",
        "loop_entry", "loop_back", "loop_exit",
        "call", "exception",
    })

    def __init__(self, library_path: str = None):
        self.library_path = library_path
        self.patterns: dict = {}       # {key: int}
        self.loop_depths: dict = {}    # {language: max_depth_seen}
        self._load()

    @staticmethod
    def _key(language: str, source_type: str, flow_type: str,
             target_type: str) -> str:
        return f"{language}::{source_type}-->{flow_type}-->{target_type}"

    def _load(self):
        if not self.library_path or not os.path.exists(self.library_path):
            return
        try:
            with open(self.library_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            for k, v in raw.get("patterns", {}).items():
                self.patterns[k] = int(v)
            for lang, d in raw.get("loop_depths", {}).items():
                self.loop_depths[lang] = int(d)
        except (json.JSONDecodeError, OSError) as e:
            print(f"[!] BibliotecaFluxo: falha ao carregar: {e}")

    def save(self):
        if not self.library_path:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.library_path)), exist_ok=True)
        with open(self.library_path, "w", encoding="utf-8") as f:
            json.dump(
                {"patterns": self.patterns, "loop_depths": self.loop_depths},
                f, indent=2, ensure_ascii=False,
            )

    # Auto-construção

    def register_flow(self, language: str, source_type: str,
                      flow_type: str, target_type: str) -> bool:
        k = self._key(language, source_type, flow_type, target_type)
        is_new = k not in self.patterns
        self.patterns[k] = self.patterns.get(k, 0) + 1
        if is_new:
            self.save()
        return is_new

    def batch_register(self, language: str, flows: list, max_loop_depth: int = 0):
        """
        Registra lista de (source_type, flow_type, target_type) de uma vez.
        Atualiza max_loop_depth se maior que o registrado.
        """
        learned = False
        for src, ftype, tgt in flows:
            k = self._key(language, src, ftype, tgt)
            is_new = k not in self.patterns
            self.patterns[k] = self.patterns.get(k, 0) + 1
            if is_new:
                learned = True

        if max_loop_depth > self.loop_depths.get(language, 0):
            self.loop_depths[language] = max_loop_depth
            learned = True

        if learned:
            self.save()

    # Consulta

    def get_flow_count(self, language: str, source_type: str,
                       flow_type: str, target_type: str) -> int:
        return self.patterns.get(
            self._key(language, source_type, flow_type, target_type), 0
        )

    def get_flow_types_from(self, language: str, source_type: str) -> dict:
        """Retorna {(flow_type, target_type): count} para um dado source."""
        prefix = f"{language}::{source_type}-->"
        result = {}
        for k, count in self.patterns.items():
            if k.startswith(prefix):
                rest = k[len(prefix):]
                parts = rest.split("-->")
                if len(parts) == 2:
                    result[(parts[0], parts[1])] = count
        return result

    def get_full_summary(self) -> dict:
        return {
            "patterns": dict(sorted(self.patterns.items())),
            "loop_depths": dict(sorted(self.loop_depths.items())),
        }
