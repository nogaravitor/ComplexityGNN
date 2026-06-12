"""
reader_protocol.py — Protocolo que todos os leitores devem satisfazer.

Todo leitor implementa ReaderProtocol (ou herda de BaseReader), produz
MoleculeGraph e é independente dos demais. O MolecularOrchestrator decide
quais passes rodar e em que ordem: cada passe recebe um MoleculeGraph parcial
e devolve um enriquecido, o que permite reexecutar apenas o passe desejado
sem reparsear os outros.

Arquitetura de passes:
  ┌───────────────────────────────────────────────────────────────────┐
  │  MolecularOrchestrator                                            │
  │                                                                   │
  │  mol = MoleculeGraph()                                            │
  │  for pass in selected_passes:                                     │
  │      mol = pass.enrich(code, language, mol)   ← cada passe       │
  │                                                 recebe e devolve  │
  └───────────────────────────────────────────────────────────────────┘
"""
from __future__ import annotations
__version__ = "2.0"

import threading
from abc import ABC, abstractmethod
from typing import Optional

from schema import MoleculeGraph


# Cancelamento por thread (thread-local)
#
# Evita o race condition onde threads de arquivos que estouraram o timeout
# continuam rodando e mutam bibliotecas compartilhadas (lib_molecular etc.)
# concorrentemente com a próxima thread ativa.
#
# Uso:
#   set_thread_cancel(cancel_event)   # início de cada thread de parsing
#   cancel_event.set()                # quando o timeout estoura
#   if is_thread_cancelled(): break   # no orquestrador, entre cada passe

_cancel_local = threading.local()


def set_thread_cancel(event: threading.Event) -> None:
    """Registra o evento de cancelamento para a thread corrente."""
    _cancel_local.cancel_event = event


def is_thread_cancelled() -> bool:
    """
    Retorna True se a thread corrente foi sinalizada para cancelamento.
    Seguro chamar de qualquer passe — retorna False se nenhum evento foi registrado.
    """
    event = getattr(_cancel_local, "cancel_event", None)
    return event is not None and event.is_set()


class ReaderPass(ABC):
    """
    Interface que todo passe de leitura deve implementar.

    Um passe recebe (code_str, language, mol_parcial) e retorna mol_enriquecido.
    Não deve depender de outros passes — apenas de MoleculeGraph — e deve ser
    idempotente: rodar duas vezes não duplica dados (limpa a sua camada antes
    de repopular).

    Exemplo:
        mol = FlowReaderPass(lib_fluxo).enrich(code, "python", mol_sem_flow)
    """

    @property
    @abstractmethod
    def pass_name(self) -> str:
        """Nome único do passe, ex: 'atomic', 'flow', 'pdg'."""
        ...

    @property
    def pass_layer(self) -> str:
        """Camada de aresta produzida por este passe."""
        return "flow"

    @abstractmethod
    def enrich(self, code_str: str, language: str,
               mol: MoleculeGraph) -> MoleculeGraph:
        """Enriquece mol com as informações deste passe."""
        ...

    def can_run_standalone(self) -> bool:
        """
        True se este passe não depende de passes anteriores.
        AtomicPass pode rodar no código bruto; PDGPass depende de AtomicPass.
        """
        return True

    def required_passes(self) -> list:
        """
        Lista de pass_names que precisam ter rodado antes deste.
        O orquestrador usa isso para garantir ordem correta.
        """
        return []


class LibraryProtocol(ABC):
    """
    Interface que toda biblioteca persistente deve satisfazer.

    Garante que AnalisadorGrafo, GNN e Pipeline possam receber qualquer
    biblioteca sem conhecer a implementação.
    """

    @abstractmethod
    def save(self) -> None: ...

    @abstractmethod
    def get_full_summary(self) -> dict: ...


class AtomicLibraryProtocol(LibraryProtocol):
    @abstractmethod
    def register_atom(self, language: str, atom_type: str,
                      properties_found: list,
                      complexity_label: str = None) -> bool: ...

    @abstractmethod
    def get_soft_complexity_vector(self, language: str,
                                   atom_type: str) -> list: ...

    @abstractmethod
    def get_category(self, atom_type: str) -> str: ...

    @abstractmethod
    def is_complexity_relevant(self, atom_type: str) -> bool: ...

    @abstractmethod
    def register_code_atoms(self, language: str, atom_types: list,
                            complexity_label: str) -> None: ...


class MolecularLibraryProtocol(LibraryProtocol):
    @abstractmethod
    def register_molecule(self, signature: str, language: str,
                          complexity_label: str = None,
                          atoms: list = None,
                          edges: list = None) -> str: ...

    @abstractmethod
    def get_molecule(self, mol_id: str) -> Optional[dict]: ...

    @abstractmethod
    def get_complexity_hint(self, mol_id: str) -> Optional[str]: ...

    @abstractmethod
    def register_community_molecules(self, community_data: list,
                                     complexity_label: str = None) -> list: ...


class MolecularOrchestrator:
    """
    Coordena passes de leitura de forma modular.

    Cada passe é independente: você pode adicionar um passe novo sem tocar nos
    existentes, reexecutar apenas um passe (ex: PDG) sem reparsear os outros, ou
    trocar a implementação sem mudar a interface.

    Exemplo:
        orchestrator = MolecularOrchestrator(passes=[
            AtomicReaderPass(lib_atomic),
            TopologicalReaderPass(lib_topo),
            TransitiveEnlacePass(),
            FlowReaderPass(lib_flow),
            PDGReaderPass(),
            RecursionDetectionPass(),
            SignaturePass(lib_molecular),
            SoftVotesPass(lib_atomic),
            CommunityMoleculePass(lib_molecular),
        ])
        mol = orchestrator.parse(code, "python", metadata)

        # Reexecutar apenas o passe de PDG:
        mol = orchestrator.run_pass("pdg", code, "python", mol_existente)
    """

    def __init__(self, passes: list = None):
        """passes: lista de ReaderPass em ordem de execução. None → nenhum passe roda."""
        self._passes: list = passes or []
        self._pass_map: dict = {p.pass_name: p for p in self._passes}

    def register_pass(self, reader_pass: ReaderPass,
                      after: str = None) -> None:
        """
        Adiciona um passe novo.
        after: nome do passe após o qual inserir (None = no final).
        """
        if after and after in self._pass_map:
            idx = next(i for i, p in enumerate(self._passes)
                       if p.pass_name == after)
            self._passes.insert(idx + 1, reader_pass)
        else:
            self._passes.append(reader_pass)
        self._pass_map[reader_pass.pass_name] = reader_pass

    def remove_pass(self, pass_name: str) -> None:
        self._passes = [p for p in self._passes if p.pass_name != pass_name]
        self._pass_map.pop(pass_name, None)

    def replace_pass(self, pass_name: str,
                     new_pass: ReaderPass) -> None:
        """Troca a implementação de um passe sem mudar a ordem."""
        for i, p in enumerate(self._passes):
            if p.pass_name == pass_name:
                self._passes[i] = new_pass
                self._pass_map[pass_name] = new_pass
                return
        # Se não existe, adiciona no final
        self.register_pass(new_pass)

    def parse(self, code_str: str, language: str,
              metadata: dict = None,
              file_path: str = None,
              error_log=None) -> MoleculeGraph:
        """
        Executa todos os passes em ordem sobre o código dado e retorna
        MoleculeGraph completo.

        file_path: caminho do arquivo sendo processado, usado para identificar
                   a entrada no error_log quando um passe falha.
        error_log: se fornecido, falhas de passe são registradas como WARNING
                   e o arquivo é salvo parcialmente com os passes que funcionaram.
        """
        import traceback as _tb
        import time as _time
        mol = MoleculeGraph(metadata=(metadata or {}).copy())
        pass_times: dict = {}
        for reader_pass in self._passes:
            # Cancela se a thread foi abandonada por timeout — evita que threads
            # zumbi mutem bibliotecas compartilhadas ao mesmo tempo que a próxima
            # thread ativa as acessa (causaria RuntimeError durante iteração).
            if is_thread_cancelled():
                break
            _t0 = _time.perf_counter()
            try:
                mol = reader_pass.enrich(code_str, language, mol)
            except Exception as e:
                msg = (f"Passe '{reader_pass.pass_name}' falhou: "
                       f"{type(e).__name__}: {e}")
                print(f"[!] {msg}")
                if error_log is not None and file_path:
                    # WARNING: o arquivo ainda produz .mol.json parcial;
                    # apenas este passe foi pulado.
                    detail = msg + "\n" + _tb.format_exc(limit=4)
                    error_log.warning(file_path, detail)
            finally:
                pass_times[reader_pass.pass_name] = round(
                    _time.perf_counter() - _t0, 4)
        mol.extra["_parse_timing"] = pass_times
        return mol

    def run_pass(self, pass_name: str, code_str: str,
                 language: str, mol: MoleculeGraph) -> MoleculeGraph:
        """
        Reexecuta apenas o passe especificado sobre uma molécula existente.
        Todas as outras camadas ficam intactas.
        """
        if pass_name not in self._pass_map:
            raise KeyError(f"Passe '{pass_name}' não registrado. "
                           f"Disponíveis: {list(self._pass_map)}")
        return self._pass_map[pass_name].enrich(code_str, language, mol)

    def pass_names(self) -> list:
        return [p.pass_name for p in self._passes]

    def summary(self) -> str:
        lines = ["MolecularOrchestrator — passes registrados:"]
        for i, p in enumerate(self._passes):
            req = p.required_passes()
            req_str = f" (requer: {req})" if req else ""
            lines.append(f"  {i+1}. {p.pass_name}{req_str}")
        return "\n".join(lines)
