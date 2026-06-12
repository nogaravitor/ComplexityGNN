"""
Pipeline de treino completo: da database bruta ao modelo treinado.

Integra parsing (leitor_molecular), conversão para tensores PyG
(conversor_grafo), configuração de arquitetura (gnn_config) e
treinamento com ablation study (gnn_model_modular).

Uso rápido:
    python pipeline_treino.py --dataset gnn/database_codecomplex
                              --output  gnn/checkpoints
                              --epochs  100

Estudo ablativo:
    python pipeline_treino.py --dataset gnn/database_codecomplex
                              --ablacao
                              --output  gnn/ablation_results
"""
__version__ = "2.7"

import os
import json
import argparse
import tempfile
from pathlib import Path
from collections import Counter


def processar_database(source_dirs: list,
                       mol_dir: str,
                       biblioteca_dir: str,
                       log_path: str = None,
                       timeout_s: int = 120,
                       save_every: int = 50,
                       max_workers: int = None) -> dict:
    """
    Processa diretórios de código-fonte e gera arquivos .mol.json.

    Balanceamento de classes é feito via pesos no treinamento, não por
    augmentação, para evitar overfitting em templates sintéticos.
    log_path    : caminho para o log de erros (default: mol_dir/parse_errors.log).
    timeout_s   : timeout por arquivo em segundos (padrão 120).
    save_every  : frequência de save da BibliotecaMolecular (a cada N registros).
    max_workers : número de workers paralelos para o parse (None = auto).
    """
    from leitor_molecular import LeitorMolecular
    from error_log import ErrorLog

    try:
        from edge_registry import init_registry
        init_registry(os.path.join(biblioteca_dir, "edge_registry.json"))
    except ImportError:
        pass

    os.makedirs(mol_dir, exist_ok=True)
    os.makedirs(biblioteca_dir, exist_ok=True)

    leitor = LeitorMolecular(biblioteca_dir)
    stats  = {"processados": 0, "erros": 0, "contagens": {}}

    if log_path is None:
        log_path = os.path.join(mol_dir, "parse_errors.log")
    error_log = ErrorLog(log_path)

    for src_dir in source_dirs:
        if not os.path.isdir(src_dir):
            print(f"[!] Diretório não encontrado: {src_dir}")
            continue
        print(f"\n── Processando: {src_dir}")
        s = leitor.process_directory(src_dir, mol_dir,
                                     timeout_s=timeout_s,
                                     max_workers=max_workers,
                                     error_log=error_log)
        stats["processados"] += s["processados"]
        stats["erros"]       += s["erros"]

    _contar_moleculas(mol_dir, stats["contagens"])
    print(f"\n── Distribuição atual: {stats['contagens']}")

    print(f"\n── Distribuição final: {stats['contagens']}")
    if stats.get('erros',0) > 0:
        error_log.summary(print_details=True)
    print(f"   Total: {stats['processados']} | Erros: {stats['erros']}")
    return stats


def _contar_moleculas(mol_dir: str, contagens: dict) -> None:
    """Conta .mol.json por rótulo — lê só os primeiros 512 bytes (rápido)."""
    import re
    _pat = re.compile(r'"(?:complexity|time_complexity)"\s*:\s*"([^"]+)"')
    for root, _, files in os.walk(mol_dir):
        for fn in files:
            if not fn.endswith(".mol.json"):
                continue
            try:
                with open(os.path.join(root, fn), encoding="utf-8") as f:
                    head = f.read(512)
                m = _pat.search(head)
                if m:
                    label = m.group(1)
                    contagens[label] = contagens.get(label, 0) + 1
            except Exception:
                pass


def converter_dataset(mol_dir: str, dataset_dir: str,
                      biblioteca_dir: str) -> dict:
    """Converte .mol.json → .graph.json e .pt para a GNN."""
    from conversor_grafo import DatasetBuilder, PipelineCompleto

    print(f"\n── Convertendo moléculas → grafos")
    builder = DatasetBuilder(mol_dir)
    stats = builder.build(
        output_dir   = dataset_dir,
        save_json    = True,
        save_pt      = False,   # salva .pt separado no treino
        skip_unknown = True,
    )
    return stats


def treinar_modelo(mol_dir: str,
                   checkpoint_dir: str,
                   biblioteca_dir: str,
                   config=None,
                   epochs: int = 100,
                   max_workers: int = None) -> dict:
    """
    Treina o ComplexityGNNModular com a configuração padrão (ou fornecida).

    Lê .mol.json diretamente via mol_to_data_list, sem precisar do passo
    intermediário de DatasetBuilder. O registry de arestas é carregado do
    disco para que edge_dim coincida com o que foi gerado no parsing.
    """
    # Tipos de aresta persistidos (inclui dominance/post_dominance do parsing);
    # sem isso esses tipos recebem vetor-zero nas features.
    try:
        from edge_registry import init_registry
        init_registry(os.path.join(biblioteca_dir, "edge_registry.json"))
    except ImportError:
        pass

    from gnn_config import GNNConfig
    from gnn_model_modular import (
        ComplexityGNNModular, TreinadorModular,
        carregar_dataset_com_config,
    )
    from biblioteca_molecular import BibliotecaMolecular

    os.makedirs(checkpoint_dir, exist_ok=True)

    if config is None:
        config = GNNConfig(epochs=epochs)

    print(f"\n── Treinando: {config.name}")
    print(config.summary())

    lib_mol = None
    lib_path = os.path.join(biblioteca_dir, "biblioteca_molecular.json")
    if os.path.exists(lib_path):
        lib_mol = BibliotecaMolecular(lib_path)
        lib_mol.relink_all()
        print(f"  Biblioteca: {len(lib_mol.molecules)} moléculas")

    data_list = carregar_dataset_com_config(mol_dir, config, lib_mol, max_workers=max_workers)

    if not data_list:
        raise ValueError(f"Nenhum .mol.json válido em {mol_dir}. "
                         f"Execute processar_database primeiro.")

    from collections import Counter
    dist = Counter(int(d.y.item()) for d in data_list)
    class_names = {0:"O(1)",1:"O(log n)",2:"O(n)",3:"O(n log n)",
                   4:"O(n²)",5:"O(n³)",6:"O(2ⁿ)",7:"O(n!)"}
    print(f"  Dataset: {len(data_list)} grafos")
    print(f"  Distribuição: {{{', '.join(f'{class_names.get(k,k)}:{v}' for k,v in sorted(dist.items()))}}}")

    import torch as _torch, random as _random
    import numpy as _np
    _torch.manual_seed(42)
    _torch.cuda.manual_seed_all(42)
    _random.seed(42)
    _np.random.seed(42)

    # Edge features precisam de mais épocas para convergir
    if config.edge_feature_dim > 0 and config.patience < 20:
        config.patience = 20
        print(f"  [i] edge_dim={config.edge_feature_dim} → patience ajustado para 20")

    model = ComplexityGNNModular(config)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parâmetros: {n_params:,}")

    trainer = TreinadorModular(model, config, data_list, checkpoint_dir)
    history = trainer.treinar()
    metrics = trainer.avaliar_teste()

    return {"history": history, "metrics": metrics, "config": config.name}


def rodar_ablacao_completa(dataset_dir: str,
                            checkpoint_base: str,
                            biblioteca_dir: str,
                            epochs: int = 50,
                            selecionar: list = None,
                            resume: bool = True,
                            force: list = None) -> dict:
    """
    Executa todos os experimentos ablativos e salva sumário comparativo.

    dataset_dir: pasta com .mol.json (mesma que --mol-dir no CLI).
    selecionar : lista de nomes de configs a rodar (None = todos).
    resume     : se True, pula experimentos já concluídos com sucesso.
    force      : lista de nomes que devem ser re-rodados mesmo se concluídos.
    """
    from gnn_config import experimentos_ablacao, GNNConfig
    from gnn_model_modular import (
        ComplexityGNNModular, TreinadorModular,
        carregar_dataset_com_config,
    )
    from biblioteca_molecular import BibliotecaMolecular

    try:
        from edge_registry import init_registry
        init_registry(os.path.join(biblioteca_dir, "edge_registry.json"))
    except ImportError:
        pass

    exps = experimentos_ablacao()
    if selecionar:
        exps = {k: v for k, v in exps.items() if k in selecionar}

    summary_path = os.path.join(checkpoint_base, "ablation_summary.json")
    resultados = {}
    if resume and os.path.exists(summary_path):
        try:
            with open(summary_path, encoding="utf-8") as _f:
                resultados = json.load(_f)
            concluidos = [n for n, r in resultados.items() if "accuracy" in r]
            print(f"[i] Resume ativo: {len(concluidos)} experimento(s) já concluído(s) "
                  f"serão pulados.")
        except Exception as _e:
            print(f"[!] Falha ao ler summary anterior: {_e} — recomeçando do zero.")
            resultados = {}

    force_set = set(force or [])

    lib_mol = None
    lib_path = os.path.join(biblioteca_dir, "biblioteca_molecular.json")
    if os.path.exists(lib_path):
        lib_mol = BibliotecaMolecular(lib_path)

    mol_dir = dataset_dir

    for nome, cfg in exps.items():
        if (resume
                and nome in resultados
                and "accuracy" in resultados[nome]
                and nome not in force_set):
            print(f"[→] Pulando '{nome}' (já concluído; use --force {nome} para re-rodar)")
            continue
        cfg.epochs = epochs
        ckpt_dir = os.path.join(checkpoint_base, nome)
        os.makedirs(ckpt_dir, exist_ok=True)

        print(f"\n{'═'*60}")
        print(f"EXPERIMENTO: {nome}")
        print(cfg.summary())
        print('═'*60)

        try:
            data_list = carregar_dataset_com_config(mol_dir, cfg, lib_mol)
            if not data_list:
                print(f"[!] Sem dados para {nome}")
                continue

            model = ComplexityGNNModular(cfg)
            n_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"Parâmetros: {n_p:,}")

            trainer = TreinadorModular(model, cfg, data_list, ckpt_dir)
            trainer.treinar()
            m = trainer.avaliar_teste()
            resultados[nome] = {
                "accuracy":    m["accuracy"],
                "best_val":    trainer._best_val,
                "num_params":  n_p,
                "config_name": nome,
            }
        except Exception as e:
            print(f"[!] Erro em {nome}: {e}")
            resultados[nome] = {"error": str(e)}

    valid = {k: v for k, v in resultados.items() if "accuracy" in v}
    if valid:
        print(f"\n{'═'*65}")
        print("SUMÁRIO COMPARATIVO")
        print('═'*65)
        print(f"{'Experimento':<40} {'Val':>7} {'Teste':>7} {'Params':>10}")
        print("-"*65)
        for nome, r in sorted(valid.items(),
                               key=lambda x: x[1]["accuracy"], reverse=True):
            print(f"{nome:<40} {r['best_val']:>7.4f} {r['accuracy']:>7.4f} "
                  f"{r['num_params']:>10,}")

        out_path = os.path.join(checkpoint_base, "ablation_summary.json")
        with open(out_path, "w") as f:
            json.dump(resultados, f, indent=2)
        print(f"\n[✓] Sumário salvo: {out_path}")

    return resultados


def inferir_codigo(code: str,
                   checkpoint_path: str,
                   biblioteca_dir: str,
                   language: str = "python") -> dict:
    """
    Infere a complexidade a partir de código-fonte bruto.

    Carrega o registry de arestas persistido para que edge_dim coincida
    exatamente com o que foi usado no treino.
    Retorna: {'label': 'O(n²)', 'confidence': 0.94, 'top3': [...]}
    """
    try:
        from edge_registry import init_registry
        init_registry(os.path.join(biblioteca_dir, "edge_registry.json"))
    except ImportError:
        pass

    from leitor_molecular import LeitorMolecular
    from conversor_grafo import ConvsorGrafo
    from gnn_config import GNNConfig
    from gnn_model_modular import ComplexityGNNModular, mol_to_data
    from biblioteca_molecular import BibliotecaMolecular
    import torch
    import torch.nn.functional as F

    CLASS_NAMES = {0:"O(1)",1:"O(log n)",2:"O(n)",3:"O(n log n)",
                   4:"O(n²)",5:"O(n³)",6:"O(2ⁿ)",7:"O(n!)"}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = GNNConfig()
    s_node = ckpt.get("node_feature_dim")
    s_edge = ckpt.get("edge_feature_dim")
    if s_node: print(f"[+] Checkpoint: node={s_node} edge={s_edge} val_acc={ckpt.get('val_acc',0):.3f}")

    model = ComplexityGNNModular(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"[+] Modelo carregado: {checkpoint_path}")

    lib_mol = None
    lib_path = os.path.join(biblioteca_dir, "biblioteca_molecular.json")
    if os.path.exists(lib_path):
        lib_mol = BibliotecaMolecular(lib_path)

    leitor  = LeitorMolecular(biblioteca_dir)
    mol_raw = leitor.parse_code(code, language)

    from gnn_model_modular import mol_to_data_list
    examples = mol_to_data_list(mol_raw, cfg, lib_mol)
    if not examples:
        return {"erro": "Não foi possível converter para grafo"}

    resultados = []
    for data in examples:
        data = data.to(device)
        data.batch = torch.zeros(data.num_nodes, dtype=torch.long, device=device)
        with torch.no_grad():
            logits = model(data)
            probs  = F.softmax(logits, dim=-1).squeeze(0)
        pred_id = int(probs.argmax())
        top3    = probs.topk(3)
        func_name = data.source_file or ""   # preenchido pelo splitter
        resultados.append({
            "label":      CLASS_NAMES[pred_id],
            "class_id":   pred_id,
            "confidence": float(probs.max()),
            "func_name":  func_name,
            "top3": [{"label": CLASS_NAMES[int(i)], "prob": float(p)}
                     for p, i in zip(top3.values, top3.indices)],
        })

    best = max(resultados, key=lambda r: r["confidence"])
    return {
        "label":           best["label"],
        "class_id":        best["class_id"],
        "confidence":      best["confidence"],
        "signature":       mol_raw.get("signature", "?"),
        "complexity_hint": mol_raw.get("complexity_hint"),
        "top3":            best["top3"],
        "functions":       resultados,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Pipeline de treino para estimativa de complexidade computacional"
    )
    parser.add_argument("--dataset",    default="gnn/database_codecomplex",
                        help="Pasta raiz com código-fonte")
    parser.add_argument("--mol-dir",    default="gnn/database_mapeada",
                        help="Onde salvar .mol.json")
    parser.add_argument("--grafos-dir", default="gnn/dataset",
                        help="Onde salvar grafos .graph.json")
    parser.add_argument("--bibliotecas", default="gnn/bibliotecas",
                        help="Onde salvar as 4 bibliotecas")
    parser.add_argument("--output",     default="gnn/checkpoints",
                        help="Onde salvar checkpoints")
    parser.add_argument("--epochs",     type=int, default=100)
    parser.add_argument("--ablacao",    action="store_true",
                        help="Roda estudo ablativo em vez de treino único")
    parser.add_argument("--label-map",   default=None,
                        help="label_map.json de coletar_labels.py (mapeamentos customizados)")
    parser.add_argument("--ablacao-exp", nargs="+",
                        help="Experimentos ablativos específicos")
    parser.add_argument("--skip-parse",   action="store_true",
                        help="Pula parsing se .mol.json já existem")
    parser.add_argument("--skip-convert", action="store_true",
                        help="Pula conversão mol→grafos se .graph.json já existem")
    parser.add_argument("--skip-train",   action="store_true",
                        help="Pula treino (útil para só parsear ou só converter)")
    parser.add_argument("--infer",      type=str, default=None,
                        help="Arquivo de código para inferência")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Checkpoint para inferência")
    args = parser.parse_args()

    # Inferência rápida
    if args.infer:
        if not args.checkpoint:
            print("[!] --checkpoint obrigatório para inferência")
            return
        lang = "python"
        from leitor_base import LeitorBase
        detected = LeitorBase.detect_language(args.infer)
        if detected:
            lang = detected
        with open(args.infer) as f:
            code = f.read()
        result = inferir_codigo(code, args.checkpoint, args.bibliotecas, lang)
        print(f"\nArquivo:     {args.infer}")
        print(f"Complexidade: {result['label']} ({result['confidence']*100:.1f}%)")
        print(f"Assinatura:   {result['signature']}")
        print(f"Top-3: {result['top3']}")
        return

    print("=" * 65)
    print("PIPELINE DE TREINO — Estimativa de Complexidade Computacional")
    print("=" * 65)

    if getattr(args, 'label_map', None):
        from conversor_grafo import load_label_map
        load_label_map(args.label_map)

    # Etapa 1: Parsing
    if not args.skip_parse:
        print("\n[ETAPA 1] Parsing de código-fonte")
        processar_database(
            source_dirs    = [args.dataset],
            mol_dir        = args.mol_dir,
            biblioteca_dir = args.bibliotecas,
        )
    else:
        print("\n[ETAPA 1] Parsing: pulado (--skip-parse)")

    # Etapa 2: Conversão para grafos
    if not args.skip_convert:
        print("\n[ETAPA 2] Conversão mol.json → grafos")
        converter_dataset(args.mol_dir, args.grafos_dir, args.bibliotecas)
    else:
        print("\n[ETAPA 2] Conversão: pulado (--skip-convert)")

    # Etapa 3: Treino
    if args.skip_train:
        print("\n[ETAPA 3] Treino: pulado (--skip-train)")
        print("\n[✓] Pipeline parcial concluído")
        return

    if args.ablacao:
        print("\n[ETAPA 3] Estudo ablativo")
        rodar_ablacao_completa(
            dataset_dir     = args.mol_dir,
            checkpoint_base = args.output,
            biblioteca_dir  = args.bibliotecas,
            epochs          = args.epochs,
            selecionar      = args.ablacao_exp,
        )
    else:
        print("\n[ETAPA 3] Treino do modelo principal")
        from gnn_config import GNNConfig
        cfg = GNNConfig(epochs=args.epochs)
        treinar_modelo(
            mol_dir        = args.mol_dir,
            checkpoint_dir = args.output,
            biblioteca_dir = args.bibliotecas,
            config         = cfg,
            epochs         = args.epochs,
        )

    print("\n[✓] Pipeline concluído")


if __name__ == "__main__":
    main()
