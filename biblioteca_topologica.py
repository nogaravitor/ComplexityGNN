"""
Biblioteca Topológica: armazena e persiste padrões de conexão estrutural
(enlace e sequência) entre tipos de átomos, por linguagem.

Auto-constrói: ao encontrar um novo par (source_type, edge_type, target_type)
em qualquer linguagem, registra e salva em disco.

Estrutura interna:
    { "python::FunctionDef-->enlace-->For": count, ... }

Uso pelo GNN:
    A biblioteca permite que a rede aprenda padrões como:
      "FunctionDef normalmente contém For via enlace"
      "Assign normalmente é seguido por For via sequência"
    Isso enriquece as features de aresta no grafo.
"""
__version__ = "1.0"

import json
import os
from collections import defaultdict


class BibliotecaTopologica:
    """
    Biblioteca persistente de padrões de conexão estrutural.

    Chave: "{language}::{source_type}-->{edge_type}-->{target_type}"
    Valor: contagem de ocorrências
    """

    def __init__(self, library_path: str = None):
        self.library_path = library_path
        self.patterns: dict = {}   # {key: int}
        self._load()

    @staticmethod
    def _key(language: str, source_type: str, edge_type: str,
             target_type: str) -> str:
        return f"{language}::{source_type}-->{edge_type}-->{target_type}"

    def _load(self):
        if not self.library_path or not os.path.exists(self.library_path):
            return
        try:
            with open(self.library_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            # Suporta formato {"patterns": {...}} ou plano {"key": count}
            data = raw.get("patterns", raw) if isinstance(raw, dict) else {}
            for k, v in data.items():
                self.patterns[k] = int(v) if isinstance(v, (int, float)) else 0
        except (json.JSONDecodeError, OSError) as e:
            print(f"[!] BibliotecaTopologica: falha ao carregar: {e}")

    def save(self):
        if not self.library_path:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.library_path)), exist_ok=True)
        with open(self.library_path, "w", encoding="utf-8") as f:
            json.dump({"patterns": self.patterns}, f, indent=2, ensure_ascii=False)

    # Auto-construção

    def register_connection(self, language: str, source_type: str,
                            edge_type: str, target_type: str) -> bool:
        """
        Registra uma conexão observada. Incrementa o contador e salva se
        for a primeira vez que este padrão exato é visto.
        """
        k = self._key(language, source_type, edge_type, target_type)
        is_new = k not in self.patterns
        self.patterns[k] = self.patterns.get(k, 0) + 1
        if is_new:
            self.save()
        return is_new

    def batch_register(self, language: str, connections: list):
        """
        Registra uma lista de (source_type, edge_type, target_type) de uma vez.
        Salva uma única vez no final se houve algo novo.
        """
        learned = False
        for src, etype, tgt in connections:
            k = self._key(language, src, etype, tgt)
            is_new = k not in self.patterns
            self.patterns[k] = self.patterns.get(k, 0) + 1
            if is_new:
                learned = True
        if learned:
            self.save()

    # Classificação

    def get_successors(self, language: str, source_type: str,
                       edge_type: str = None) -> dict:
        """
        Retorna {target_type: count} para um dado source_type (e edge_type opcional).
        """
        prefix = f"{language}::{source_type}-->"
        if edge_type:
            prefix += f"{edge_type}-->"
        result = {}
        for k, count in self.patterns.items():
            if k.startswith(prefix):
                _, rest = k.split("-->", 1)
                parts = rest.split("-->")
                target = parts[-1]
                result[target] = result.get(target, 0) + count
        return result

    def get_pattern_count(self, language: str, source_type: str,
                          edge_type: str, target_type: str) -> int:
        """Quantas vezes este padrão foi observado."""
        return self.patterns.get(
            self._key(language, source_type, edge_type, target_type), 0
        )

    def get_full_summary(self) -> dict:
        return {"patterns": dict(sorted(self.patterns.items()))}
