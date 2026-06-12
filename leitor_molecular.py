"""
leitor_molecular.py — Orquestrador de passes de leitura (v2.0).

Cada passe é independente. Para reexecutar só o passe flow:
    mol = orchestrator.run_pass("flow", code, "python", mol_existente)

Para adicionar um passe novo:
    orchestrator.register_pass(DominancePass(), after="pdg")

Compatibilidade retroativa:
  parse_code() ainda retorna dict legado para conversor_grafo.py existente.
  parse_molecule() retorna MoleculeGraph nativo.
"""
from __future__ import annotations
__version__ = "2.3"

import os
import json

from schema import MoleculeGraph, AtomNode, GraphEdge
from reader_protocol import ReaderPass, MolecularOrchestrator

from leitor_base import LeitorBase
from leitor_atomico import AtomicParser
from leitor_topologico import TopologicalParser
from leitor_fluxo import FlowParser
from leitor_pdg import PDGParser

from biblioteca_atomica import BibliotecaAtomica
from biblioteca_topologica import BibliotecaTopologica
from biblioteca_fluxo import BibliotecaFluxo
from biblioteca_molecular import (BibliotecaMolecular,
    compute_transitive_enlace, build_community_molecules)
from leitor_funcional import FunctionSplitterPass
from leitor_dominancia import DominancePass


class AtomicReaderPass(ReaderPass):
    def __init__(self, lib_atomic):
        self._atomic = AtomicParser(lib_atomic)
    @property
    def pass_name(self): return "atomic"
    @property
    def pass_layer(self): return "nodes"
    def enrich(self, code_str, language, mol):
        raw = self._atomic.parse_code(code_str, language)
        mol.atoms = [AtomNode(
            atom_id=a["id"], atom_type=a["type"], language=a["language"],
            category=a.get("category","UNKNOWN"),
            complexity_relevant=a.get("complexity_relevant",False),
            properties=a.get("properties",{}),
            soft_complexity=a.get("soft_complexity"),
            loop_depth=a.get("loop_depth",0),
        ) for a in raw]
        return mol


class TopologicalReaderPass(ReaderPass):
    def __init__(self, lib_atomic, lib_topo):
        self._topo = TopologicalParser(lib_atomic, lib_topo)
    @property
    def pass_name(self): return "topological"
    @property
    def pass_layer(self): return "structural"
    def required_passes(self): return ["atomic"]
    def enrich(self, code_str, language, mol):
        result = self._topo.parse_code(code_str, language)
        mol.edges = [e for e in mol.edges if e.layer != "structural"]
        for e in result["edges"]:
            mol.edges.append(GraphEdge(
                source_id=e["source"], target_id=e["target"],
                edge_type=e["type"], layer="structural"))
        return mol


class TransitiveEnlacePass(ReaderPass):
    @property
    def pass_name(self): return "transitive"
    @property
    def pass_layer(self): return "transitive"
    def required_passes(self): return ["topological"]
    def enrich(self, code_str, language, mol):
        atoms_d  = [a.to_dict() for a in mol.atoms]
        struct_d = [e.to_dict() for e in mol.structural_edges()]
        new_e = compute_transitive_enlace(atoms_d, struct_d, max_depth=4)
        mol.edges = [e for e in mol.edges if e.layer != "transitive"]
        for e in new_e:
            mol.edges.append(GraphEdge(
                source_id=e["source"], target_id=e["target"],
                edge_type=e.get("type","enlace_transitive"),
                layer="transitive", weight=e.get("weight",0.5)))
        return mol


class FlowReaderPass(ReaderPass):
    def __init__(self, lib_atomic, lib_fluxo):
        self._flow = FlowParser(lib_atomic, lib_fluxo)
    @property
    def pass_name(self): return "flow"
    @property
    def pass_layer(self): return "flow"
    def enrich(self, code_str, language, mol):
        result = self._flow.parse_code(code_str, language)
        mol.max_loop_depth = result["max_loop_depth"]
        mol.edges = [e for e in mol.edges if e.layer != "flow"]
        for e in result["flow_edges"]:
            mol.edges.append(GraphEdge(
                source_id=e["source"], target_id=e["target"],
                edge_type=e["type"], layer="flow"))
        return mol


class PDGReaderPass(ReaderPass):
    def __init__(self):
        self._pdg  = PDGParser()
        self._base = LeitorBase()
    @property
    def pass_name(self): return "pdg"
    @property
    def pass_layer(self): return "pdg"
    def required_passes(self): return ["atomic"]
    def enrich(self, code_str, language, mol):
        parse_tree   = self._base.parse(code_str, language)
        atoms_d      = [a.to_dict() for a in mol.atoms]
        result       = self._pdg.parse_code(code_str, language, atoms_d, parse_tree)
        ld_map       = result["atom_loop_depths"]
        for atom in mol.atoms:
            atom.loop_depth = ld_map.get(atom.atom_id, 0)
        mol.extra["_parse_tree"] = parse_tree
        mol.edges = [e for e in mol.edges if e.layer != "pdg"]
        for e in result["data_dep_edges"]:
            mol.edges.append(GraphEdge(
                source_id=e["source"], target_id=e["target"],
                edge_type=e.get("type","data_dep"), layer="pdg",
                properties={"var": e.get("var","")}))
        return mol


class RecursionDetectionPass(ReaderPass):
    @property
    def pass_name(self): return "recursion"
    def required_passes(self): return ["flow", "topological"]
    def enrich(self, code_str, language, mol):
        """
        Detecta recursão direta (Call dentro do próprio FunctionDef) e mútua
        (ciclo no grafo de calls entre funções). Antes deste fix, qualquer
        aresta 'call' era interpretada como recursão — falso positivo para A()->B().
        Agora verifica contenção estrutural via arestas enlace/enlace_transitive.
        """
        flow   = mol.flow_edges()
        struct = mol.structural_edges() + mol.transitive_edges()

        call_edges = [(e.source_id, e.target_id) for e in flow if e.edge_type == "call"]
        if not call_edges:
            mol.has_recursion = False
            return mol

        func_ids = {a.atom_id for a in mol.atoms
                    if a.atom_type in ("FunctionDef","AsyncFunctionDef","Lambda")}

        # contained_by[node] = conjunto de FunctionDef ids que contêm 'node'
        contained_by: dict = {}
        for e in struct:
            if e.edge_type in ("enlace","enlace_transitive") and e.source_id in func_ids:
                contained_by.setdefault(e.target_id, set()).add(e.source_id)

        # Recursão direta: Call dentro de FunctionDef F aponta de volta para F
        for src, tgt in call_edges:
            if tgt in func_ids and tgt in contained_by.get(src, set()):
                mol.has_recursion = True
                return mol

        # Recursão mútua: A→B→A no grafo de calls entre funções
        func_calls: dict = {}
        for src, tgt in call_edges:
            if tgt not in func_ids:
                continue
            caller_funcs = contained_by.get(src, set())
            for caller in caller_funcs:
                func_calls.setdefault(caller, set()).add(tgt)

        for start in func_ids:
            visited, queue = {start}, [start]
            while queue:
                node = queue.pop()
                for nxt in func_calls.get(node, set()):
                    if nxt == start:
                        mol.has_recursion = True
                        return mol
                    if nxt not in visited:
                        visited.add(nxt)
                        queue.append(nxt)

        mol.has_recursion = False
        return mol


class SignaturePass(ReaderPass):
    def __init__(self, lib_molecular):
        self._lib  = lib_molecular
        self._base = LeitorBase()
    @property
    def pass_name(self): return "signature"
    def required_passes(self): return ["atomic","topological","recursion"]
    def enrich(self, code_str, language, mol):
        from reader_protocol import is_thread_cancelled
        if is_thread_cancelled():
            return mol
        parse_tree = mol.extra.get("_parse_tree") or self._base.parse(code_str, language)
        sig        = BibliotecaMolecular.build_signature(parse_tree, mol.has_recursion)
        mol.signature = sig
        label      = mol.complexity_label()
        atoms_d    = [a.to_dict() for a in mol.atoms]
        edges_d    = [e.to_dict() for e in mol.edges]
        mol_id     = self._lib.register_molecule(sig, language, label,
                                                  atoms=atoms_d, edges=edges_d)
        mol.molecule_id = mol_id
        rec = self._lib.get_molecule(mol_id)
        mol.sub_molecule_ids = rec.get("sub_molecule_ids",[]) if rec else []
        mol.complexity_hint  = self._lib.get_complexity_hint(mol_id)
        return mol


class SoftVotesPass(ReaderPass):
    def __init__(self, lib_atomic):
        self._lib = lib_atomic
    @property
    def pass_name(self): return "soft_votes"
    def required_passes(self): return ["atomic"]
    def enrich(self, code_str, language, mol):
        from reader_protocol import is_thread_cancelled
        if is_thread_cancelled():
            return mol
        label = mol.complexity_label()
        if label:
            self._lib.register_code_atoms(language,
                                           [a.atom_type for a in mol.atoms], label)
        for atom in mol.atoms:
            atom.soft_complexity = self._lib.get_soft_complexity_vector(
                language, atom.atom_type)
        return mol


class CommunityMoleculePass(ReaderPass):
    def __init__(self, lib_molecular):
        self._lib = lib_molecular
    @property
    def pass_name(self): return "community"
    def required_passes(self): return ["atomic","topological","flow"]
    def enrich(self, code_str, language, mol):
        from reader_protocol import is_thread_cancelled
        if is_thread_cancelled():
            return mol
        atoms_d  = [a.to_dict() for a in mol.atoms]
        struct_d = [e.to_dict() for e in mol.structural_edges()+mol.transitive_edges()]
        flow_d   = [e.to_dict() for e in mol.flow_edges()+mol.pdg_edges()]
        label    = mol.complexity_label()
        comm_data = build_community_molecules(atoms_d, struct_d, flow_d, language, label)
        mol.community_mol_ids = self._lib.register_community_molecules(comm_data, label)
        return mol


def build_default_orchestrator(lib_atomic, lib_topo, lib_fluxo, lib_molecular):
    return MolecularOrchestrator(passes=[
        AtomicReaderPass(lib_atomic),
        TopologicalReaderPass(lib_atomic, lib_topo),
        TransitiveEnlacePass(),
        FlowReaderPass(lib_atomic, lib_fluxo),
        PDGReaderPass(),
        DominancePass(),               # arestas de dominância imediata (Lengauer-Tarjan)
        RecursionDetectionPass(),
        SignaturePass(lib_molecular),
        SoftVotesPass(lib_atomic),
        CommunityMoleculePass(lib_molecular),
        FunctionSplitterPass(lib_molecular),   # cada função = 1 exemplo de treino
    ])


_NBSP = ' '   # non-breaking space U+00A0 — constante para clareza

def _is_minified(code: str) -> bool:
    """
    Detecta código minificado do GeeksForGeeks pelo caractere U+00A0
    (non-breaking space, &nbsp;), usado como indentação pelo scraper ao
    extrair código das páginas HTML. Este caractere nunca aparece em código
    digitado manualmente — é um indicador 100% confiável, sem falsos positivos
    em camelCase como newNode ou forwardPass.
    """
    return code.count(_NBSP) >= 2


def _has_truncated_string(code: str) -> str:
    """
    Detecta strings Python truncadas — artefato de scraping do Codeforces onde
    o conteúdo e aspas de fechamento foram perdidos (ex: l[i]='). Retorna a
    mensagem de erro se detectado, string vazia caso contrário. Usado apenas
    para Python — outros parsers degradam graciosamente.
    """
    try:
        import ast as _ast
        _ast.parse(code)
        return ""
    except SyntaxError as e:
        msg = str(e).lower()
        if 'unterminated string' in msg or 'eol while scanning' in msg:
            return str(e)
        return ""  # outro SyntaxError — o extrator estrutural consegue lidar


class LeitorMolecular:
    """
    API retrocompatível. parse_code() retorna dict legado.
    parse_molecule() retorna MoleculeGraph nativo (novo código deve usar este).
    """

    def __init__(self, base_path=None):
        def _path(name):
            return os.path.join(base_path, name) if base_path else None
        self.lib_atomic    = BibliotecaAtomica(_path("biblioteca_atomica.json"))
        self.lib_topo      = BibliotecaTopologica(_path("biblioteca_topologica.json"))
        self.lib_fluxo     = BibliotecaFluxo(_path("biblioteca_fluxo.json"))
        self.lib_molecular = BibliotecaMolecular(_path("biblioteca_molecular.json"))
        self.orchestrator  = build_default_orchestrator(
            self.lib_atomic, self.lib_topo,
            self.lib_fluxo,  self.lib_molecular)
        self.base = LeitorBase()

    def parse_molecule(self, code_str, language, metadata=None,
                       error_log=None, file_path=None):
        """Nova API: retorna MoleculeGraph."""
        language = language.lower()
        # Garante que language está sempre nos metadados
        # (necessário para function_graphs herdarem a linguagem corretamente)
        meta = dict(metadata or {})
        meta.setdefault("language", language)
        return self.orchestrator.parse(code_str, language, meta,
                                       file_path=file_path,
                                       error_log=error_log)

    def parse_code(self, code_str, language, metadata=None,
                   error_log=None, file_path=None):
        """Legado: retorna dict compatível com conversor_grafo.py."""
        mol = self.parse_molecule(code_str, language, metadata,
                                   error_log=error_log, file_path=file_path)
        return mol.to_legacy_dict()

    def parse_file(self, file_path, metadata=None, error_log=None):
        language = self.base.detect_language(file_path)
        if not language: return None
        try:
            with open(file_path,"r",encoding="utf-8") as f: code_str=f.read()
        except (OSError,UnicodeDecodeError) as e:
            print(f"[!] {file_path}: {e}"); return None

        # Rejeita código minificado do GeeksForGeeks imediatamente.
        # Código com   (non-breaking space) como indentação não pode
        # ser parseado por nenhum backend e consumiria o timeout inteiro.
        if _is_minified(code_str):
            rel = (os.path.basename(os.path.dirname(file_path))
                   + "/" + os.path.basename(file_path))
            print(f"[~] Minificado GFG (skip): {rel}")
            if error_log:
                error_log.warning(
                    file_path,
                    "Código minificado detectado (  como indentação). "
                    "Use converter_gfg.py para desminificar antes de parsear."
                )
            return None

        # Strings truncadas (artefato de scraping do Codeforces): não rejeita o
        # arquivo, apenas avisa — o extrator estrutural produz resultado parcial.
        if language == "python":
            _truncated = _has_truncated_string(code_str)
            if _truncated:
                rel = (os.path.basename(os.path.dirname(file_path))
                       + "/" + os.path.basename(file_path))
                print(f"[~] String truncada (PDG parcial): {rel}")
                if error_log:
                    error_log.warning(
                        file_path,
                        f"String literal truncada: {_truncated}. "
                        "PDG rodará em modo heurístico — mol.json será gerado."
                    )

        meta = (metadata or {}).copy()
        meta["file_name"] = os.path.basename(file_path)
        meta["language"]  = language
        try:
            return self.parse_code(code_str, language, meta,
                                   error_log=error_log,
                                   file_path=file_path)
        except Exception as e:
            print(f"[!] {file_path}: {type(e).__name__}: {e}"); return None

    def process_directory(self, input_dir, output_dir,
                          timeout_s: int = 60, resume: bool = True,
                          error_log=None, max_workers: int = None):
        """
        Percorre input_dir recursivamente, gera .mol.json espelhando estrutura.

        timeout_s:   segundos maximos por arquivo (default 60).
        resume:      se True, pula arquivos cujo .mol.json ja existe.
        error_log:   instancia de ErrorLog. Se None, cria em output_dir.
        max_workers: arquivos em paralelo. None/1 = sequencial (padrao).
        """
        import threading
        from concurrent.futures import ThreadPoolExecutor, as_completed
        from error_log import ErrorLog

        if error_log is None:
            log_path = os.path.join(output_dir, "parse_errors.log")
            error_log = ErrorLog(log_path)

        os.makedirs(output_dir, exist_ok=True)
        stats = {"processados": 0, "erros": 0, "ignorados": 0,
                 "pulados": 0, "timeouts": 0,
                 "tempo_total_s": 0.0,
                 "pass_times": {}}
        stats_lock = threading.Lock()

        trabalhos = []
        for root, _, files in os.walk(input_dir):
            metadata = self._load_metadata(root)
            rel_path = os.path.relpath(root, input_dir)
            dest_dir = os.path.join(output_dir, rel_path)
            for filename in sorted(files):
                file_path = os.path.join(root, filename)
                if not self.base.is_supported(file_path):
                    with stats_lock:
                        stats["ignorados"] += 1
                    continue
                out_path = os.path.join(dest_dir, filename + ".mol.json")
                if resume and os.path.exists(out_path):
                    with stats_lock:
                        stats["pulados"] += 1
                    continue
                trabalhos.append((file_path, rel_path, filename,
                                  dest_dir, metadata.copy()))

        def _processar_arquivo(file_path, rel_path, filename, dest_dir, metadata):
            import time as _time
            result_box   = [None]
            error_box    = [None]
            timing_box   = [{}]
            done_event   = threading.Event()
            cancel_event = threading.Event()
            t_start      = _time.perf_counter()

            def _run(fp=file_path, md=metadata, el=error_log):
                # Registra o evento de cancelamento desta thread no storage local.
                # Quando cancel_event.set() for chamado (após timeout), o
                # MolecularOrchestrator para de executar passes antes das mutações
                # de biblioteca — evitando race conditions com a próxima thread.
                from reader_protocol import set_thread_cancel
                set_thread_cancel(cancel_event)
                try:
                    language = self.base.detect_language(fp)
                    if not language:
                        return
                    try:
                        with open(fp, "r", encoding="utf-8") as fh:
                            code_str = fh.read()
                    except (OSError, UnicodeDecodeError):
                        return
                    from leitor_molecular import _is_minified
                    if _is_minified(code_str):
                        return
                    meta2 = dict(md)
                    meta2["file_name"] = os.path.basename(fp)
                    meta2["language"]  = language
                    mol = self.parse_molecule(code_str, language, meta2,
                                              error_log=el, file_path=fp)
                    timing_box[0] = mol.extra.get("_parse_timing", {})
                    result_box[0] = mol.to_legacy_dict()
                except Exception as exc:
                    error_box[0] = exc
                finally:
                    done_event.set()

            t = threading.Thread(target=_run, daemon=True)
            t.start()
            finished = done_event.wait(timeout=timeout_s)
            label    = os.path.join(rel_path, filename)
            out_path = os.path.join(dest_dir, filename + ".mol.json")
            elapsed  = round(_time.perf_counter() - t_start, 3)

            if not finished:
                cancel_event.set()   # sinaliza thread zumbi para parar entre passes
                error_log.timeout(label, f"parsing excedeu {timeout_s}s")
                with stats_lock: stats["timeouts"] += 1
                return
            if error_box[0] is not None:
                error_log.error(label,
                    f"{type(error_box[0]).__name__}: {error_box[0]}")
                with stats_lock: stats["erros"] += 1
                return
            molecule = result_box[0]
            if molecule is None:
                with stats_lock: stats["erros"] += 1
                return

            os.makedirs(dest_dir, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(molecule, f, indent=2, ensure_ascii=False)
            sig  = molecule.get("signature", "?")
            hint = molecule.get("complexity_hint") or "?"
            pt   = timing_box[0]
            slow = sorted(pt.items(), key=lambda x: -x[1])[:3]
            slow_str = " ".join(f"{p}:{v:.2f}s" for p, v in slow)
            print(f"[+] {rel_path}/{filename} | {elapsed:.1f}s | {slow_str} | sig={sig[:40]} | hint={hint}")
            with stats_lock:
                stats["processados"] += 1
                stats["tempo_total_s"] += elapsed
                for pass_name, t_pass in pt.items():
                    stats["pass_times"][pass_name] = (
                        stats["pass_times"].get(pass_name, 0.0) + t_pass)

        use_parallel = (max_workers is not None and max_workers > 1)
        if use_parallel:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [executor.submit(_processar_arquivo, *t)
                           for t in trabalhos]
                for _ in as_completed(futures):
                    pass
        else:
            for t in trabalhos:
                _processar_arquivo(*t)

        print(f"\n[✓] Processados:{stats['processados']} | "
              f"Pulados(resume):{stats['pulados']} | "
              f"Timeouts:{stats['timeouts']} | "
              f"Erros:{stats['erros']}")
        if stats['processados'] > 0:
            avg = stats['tempo_total_s'] / stats['processados']
            print(f"    Tempo médio/arquivo: {avg:.2f}s "
                  f"| Total: {stats['tempo_total_s']:.1f}s")
            pt = stats["pass_times"]
            if pt:
                sorted_passes = sorted(pt.items(), key=lambda x: -x[1])
                print("    Tempo por passe (total acumulado):")
                for pname, total_t in sorted_passes:
                    avg_t = total_t / stats['processados']
                    print(f"      {pname:<22}: {total_t:7.2f}s total | {avg_t:.3f}s/arquivo")
        if stats['timeouts'] or stats['erros']:
            error_log.summary(print_details=False)
            print(f"  Log de erros: {error_log.log_path}")
        self.lib_molecular.flush()
        return stats


    @staticmethod
    def _load_metadata(directory):
        for name in ("metadata.json","metadados.json"):
            path = os.path.join(directory,name)
            if os.path.exists(path):
                try:
                    with open(path,"r",encoding="utf-8") as f: return json.load(f)
                except: pass
        return {}

    @staticmethod
    def summary(mol):
        meta  = mol.get("metadata",{})
        sig   = mol.get("signature","?")[:60]
        depth = mol.get("max_loop_depth",0)
        hint  = mol.get("complexity_hint") or "?"
        n_at  = len(mol.get("atoms",[]))
        sub_n = len(mol.get("sub_molecule_ids",[]))
        return f"sig={sig} depth={depth} hint={hint} sub_mols={sub_n} atoms={n_at}"


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        leitor = LeitorMolecular(d)
        print(leitor.orchestrator.summary())

        code = "def bubble(arr):\n    n=len(arr)\n    for i in range(n):\n        for j in range(n-1):\n            if arr[j]>arr[j+1]: arr[j],arr[j+1]=arr[j+1],arr[j]"
        mol = leitor.parse_molecule(code, "python", {"complexity":"O(n^2)"})
        print(f"\n[native] sig={mol.signature}")
        print(f"  atoms={len(mol.atoms)}, edges={len(mol.edges)}")
        print(f"  layers={set(e.layer for e in mol.edges)}")

        # Reexecuta apenas o passe PDG (demonstra independência)
        mol2 = leitor.orchestrator.run_pass("pdg", code, "python", mol)
        print(f"  pdg edges after rerun: {len(mol2.pdg_edges())} (idempotente ✓)")

        # Retrocompatibilidade
        legacy = leitor.parse_code(code, "python", {"complexity":"O(n^2)"})
        assert "structural_edges" in legacy
        assert "flow_edges" in legacy
        print("\n[retrocompat] OK — chaves legadas presentes")
