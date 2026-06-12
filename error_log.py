"""
error_log.py — Registro persistente de erros do pipeline GNN.

Cada entrada é uma linha JSON com timestamp, level, file e message.
Suporta erros de parsing, timeouts, avisos e informações gerais.

Uso:
    from error_log import ErrorLog

    log = ErrorLog("gnn/logs/parse_errors.log")
    log.timeout("aho_corasick/solution.cpp", "parsing excedeu 60s")
    log.error("problema_42/sol.py", "SyntaxError: invalid syntax")
    log.warning("prob/sol.py", "PDG: AST falhou, usando heurística")
    log.summary()
"""

__version__ = "1.0"

import os
import json
from datetime import datetime
from collections import defaultdict


class ErrorLog:
    """
    Registro persistente de erros do pipeline de parsing.
    Cada entrada é uma linha JSON com: timestamp, level (ERROR/TIMEOUT/WARNING/INFO), file, message.
    """

    LEVELS = ("ERROR", "TIMEOUT", "WARNING", "INFO")

    def __init__(self, log_path: str = "gnn_errors.log"):
        self.log_path = log_path
        self._entries: list = []
        self._counts: dict = defaultdict(int)
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        self._load_existing()

    def _load_existing(self):
        """Carrega entradas existentes para memória (permite checar duplicatas)."""
        if not os.path.exists(self.log_path):
            return
        with open(self.log_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                    self._entries.append(entry)
                    self._counts[entry.get("level", "INFO")] += 1
                except json.JSONDecodeError:
                    pass

    def _write(self, level: str, file_path: str, message: str):
        entry = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "level":     level,
            "file":      file_path,
            "message":   message,
        }
        self._entries.append(entry)
        self._counts[level] += 1
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def error(self, file_path: str, message: str):
        """Registra erro de parsing (arquivo saltado)."""
        print(f"[!] ERRO   {file_path}: {message}")
        self._write("ERROR", file_path, message)

    def timeout(self, file_path: str, message: str = "parsing excedeu o timeout"):
        """Registra timeout (arquivo saltado por demora)."""
        print(f"[!] TIMEOUT {file_path}: {message}")
        self._write("TIMEOUT", file_path, message)

    def warning(self, file_path: str, message: str):
        """Registra aviso (arquivo processado com degradação)."""
        self._write("WARNING", file_path, message)

    def info(self, file_path: str, message: str):
        """Registra informação geral."""
        self._write("INFO", file_path, message)

    def failed_files(self) -> set:
        """Retorna conjunto de arquivos com ERRO ou TIMEOUT."""
        return {e["file"] for e in self._entries
                if e["level"] in ("ERROR", "TIMEOUT")}

    def warned_files(self) -> set:
        """Retorna conjunto de arquivos com WARNING."""
        return {e["file"] for e in self._entries if e["level"] == "WARNING"}

    def get_entries(self, level: str = None, file_path: str = None) -> list:
        """Filtra entradas por nível e/ou arquivo."""
        result = self._entries
        if level:
            result = [e for e in result if e["level"] == level]
        if file_path:
            result = [e for e in result if e["file"] == file_path]
        return result

    def summary(self, print_details: bool = True) -> dict:
        """Imprime e retorna sumário das ocorrências."""
        counts = dict(self._counts)
        total = sum(counts.values())

        print(f"\n══ Registro de Erros — {os.path.basename(self.log_path)} ══")
        print(f"  Total de entradas : {total}")
        for level in self.LEVELS:
            n = counts.get(level, 0)
            if n:
                print(f"  {level:<9}: {n}")

        if print_details and counts.get("TIMEOUT", 0) > 0:
            print("\n  Timeouts:")
            for e in self.get_entries("TIMEOUT"):
                print(f"    {e['file']}: {e['message']}")

        if print_details and counts.get("ERROR", 0) > 0:
            print("\n  Erros:")
            for e in self.get_entries("ERROR"):
                print(f"    {e['file']}: {e['message']}")

        return counts

    def clear(self):
        """Apaga o log (mantém o arquivo mas zera conteúdo)."""
        self._entries.clear()
        self._counts.clear()
        with open(self.log_path, "w", encoding="utf-8") as f:
            f.write("")
        print(f"[✓] Log limpo: {self.log_path}")

    def export_failed(self, output_path: str = None) -> list:
        """
        Retorna lista de arquivos com erro/timeout e, opcionalmente, grava em arquivo.
        Útil para reprocessar apenas os que falharam.
        """
        failed = sorted(self.failed_files())
        if output_path:
            with open(output_path, "w", encoding="utf-8") as f:
                f.write("\n".join(failed))
            print(f"[✓] {len(failed)} arquivos com falha exportados: {output_path}")
        return failed


# Instância global padrão; pode ser substituída antes de chamar process_directory.
_default_log: ErrorLog | None = None


def get_default_log(log_path: str = "gnn_errors.log") -> ErrorLog:
    """Retorna (ou cria) a instância de log padrão."""
    global _default_log
    if _default_log is None or _default_log.log_path != log_path:
        _default_log = ErrorLog(log_path)
    return _default_log


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        log = ErrorLog(os.path.join(d, "test.log"))
        log.error("prob/sol.py", "SyntaxError: invalid syntax")
        log.timeout("aho/solution.cpp", "excedeu 60s")
        log.warning("prob/sol2.py", "PDG: usando heurística")
        log.info("prob/sol3.py", "OK")
        counts = log.summary()
        assert counts["ERROR"] == 1
        assert counts["TIMEOUT"] == 1
        failed = log.failed_files()
        assert "prob/sol.py" in failed
        assert "aho/solution.cpp" in failed
        print("\n[✓] Testes do ErrorLog passaram")
