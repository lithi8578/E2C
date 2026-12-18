"""Interactive REPL / stdin CLI supporting both Phase 0 (pure libchewing) and Phase 3 (LM Beam Search)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .beam_decoder import EXP_3D_LOGIT_PROBE_TOP3, BeamConfig, rerank_decode_result
from .chewing_engine import ChewingEngine, ChunkResult
from .clipboard import copy_osc52
from .keymap import keys_to_zhuyin
from .lm_scorer import LlamaCppScorer
from .models import DEFAULT_MODEL_KEY, DEFAULT_MODEL_NAME, MODEL_REGISTRY, resolve_model_path
from .parser import Segment, parse_input


def _resolve_model_path(explicit: str | None, *, no_model: bool) -> str | None:
    path, notice = resolve_model_path(explicit, no_model=no_model)
    if notice:
        print(notice, file=sys.stderr)
    return path


def _print_result(
    engine: ChewingEngine,
    raw_line: str,
    *,
    scorer: LlamaCppScorer | None,
    beam_cfg: BeamConfig,
    show_candidates: bool,
    top_k: int,
    copy: bool,
) -> None:
    need_cands = show_candidates or (scorer is not None)
    res = engine.decode_line(raw_line, with_candidates=need_cands, max_candidates=max(top_k, 25))

    if scorer is not None:
        scorer.clear_cache()
        beam_res = rerank_decode_result(res, scorer, beam_cfg)
        best_text = beam_res.best_text
        if beam_cfg.top_n <= 1:
            print(best_text)
        else:
            for cand in beam_res.candidates[: beam_cfg.top_n]:
                print(f"  {cand.prob:4.2f}  {cand.text}")
        if show_candidates:
            print(
                f"--- 展開位置: {beam_res.expanded_tiers} | "
                f"耗時: {beam_res.elapsed_ms:.1f} ms | LM 呼叫: {beam_res.lm_eval_count} ---",
                file=sys.stderr,
            )
    else:
        best_text = res.default_text
        print(best_text)

    if show_candidates:
        print("--- libchewing 候選細節 ---")
        for seg in res.segments:
            if isinstance(seg, Segment):
                print(f"[原樣] {seg.text!r}")
                continue
            assert isinstance(seg, ChunkResult)
            for p in seg.positions:
                phrase_str = ", ".join(p.phrase_candidates[:5]) if p.phrase_candidates else "-"
                char_str = ", ".join(p.char_candidates[:top_k]) if p.char_candidates else "-"
                print(
                    f"  [{p.pos:02d}] {p.default_char} ({p.syllable.keys!r} -> {p.syllable.zhuyin}) | "
                    f"詞: [{phrase_str}] | 字(前{top_k}): [{char_str}]"
                )

    if copy and best_text:
        copy_osc52(best_text)
        print("(已透過 OSC 52 複製第一名到剪貼簿)", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="e2c",
        description="注音亂碼轉中文（支援純 libchewing 或接輕量 GGUF 模型 Beam Search 評分）",
    )
    parser.add_argument(
        "-m",
        "--model",
        type=str,
        default=None,
        help=(
            f"輕量 GGUF 模型路徑或預設代號（預設自動尋找 {DEFAULT_MODEL_NAME}，"
            "可用 --list-models 查看支援清單）"
        ),
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="列出內建支援的模型預設代號與下載網址後結束",
    )
    parser.add_argument(
        "--no-model",
        action="store_true",
        help="停用語言模型，只用純 libchewing 即時輸出",
    )
    parser.add_argument(
        "-n",
        "--top-n",
        type=int,
        default=3,
        help="搭配 --model 時印出前 N 名候選句與相對機率（預設 3）",
    )
    parser.add_argument(
        "-c",
        "--copy",
        action="store_true",
        help="將第一名結果透過 OSC 52 複製到剪貼簿",
    )
    parser.add_argument(
        "--candidates",
        action="store_true",
        help="顯示每個位置的詞級與字級候選清單",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="搭配 --candidates 時顯示前幾個單字候選（預設 10）",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="台灣繁體中文：\n",
        help="語言模型前綴提示字串（預設：'台灣繁體中文：\\n'）",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="llama.cpp CPU 執行緒數",
    )
    parser.add_argument(
        "--gpu-layers",
        type=int,
        default=0,
        help="載入到 GPU 的層數（0=純CPU，-1=全上GPU）",
    )
    parser.add_argument(
        "--zhuyin-only",
        action="store_true",
        help="只顯示大千按鍵對應的注音符號，不呼叫 libchewing",
    )
    parser.add_argument(
        "--lib-path",
        type=str,
        default=None,
        help="手動指定 libchewing 共享函式庫路徑",
    )
    args = parser.parse_args(argv)

    if args.list_models:
        for key, spec in MODEL_REGISTRY.items():
            tag = " [預設]" if key == DEFAULT_MODEL_KEY else ""
            print(f"{key}{tag}  ({spec.approx_size_mb} MB)  {spec.filename}")
            print(f"    {spec.notes}")
            print(f"    {spec.url}")
        return 0

    try:
        resolved_model = _resolve_model_path(args.model, no_model=args.no_model)
    except FileNotFoundError as exc:
        print(f"[錯誤] {exc}", file=sys.stderr)
        return 2
    scorer = (
        LlamaCppScorer(
            resolved_model,
            n_threads=args.threads,
            n_gpu_layers=args.gpu_layers,
            prefix=args.prefix,
        )
        if resolved_model and not args.zhuyin_only
        else None
    )
    beam_cfg = BeamConfig(
        name=EXP_3D_LOGIT_PROBE_TOP3.name,
        detection_mode=EXP_3D_LOGIT_PROBE_TOP3.detection_mode,
        probe_delta_threshold=EXP_3D_LOGIT_PROBE_TOP3.probe_delta_threshold,
        lookahead_surprisal=EXP_3D_LOGIT_PROBE_TOP3.lookahead_surprisal,
        unprobed_fallback_surprisal=EXP_3D_LOGIT_PROBE_TOP3.unprobed_fallback_surprisal,
        top_k_low=EXP_3D_LOGIT_PROBE_TOP3.top_k_low,
        top_k_high=EXP_3D_LOGIT_PROBE_TOP3.top_k_high,
        use_phrases=EXP_3D_LOGIT_PROBE_TOP3.use_phrases,
        max_phrases_low=EXP_3D_LOGIT_PROBE_TOP3.max_phrases_low,
        max_phrases_high=EXP_3D_LOGIT_PROBE_TOP3.max_phrases_high,
        spread_backward=EXP_3D_LOGIT_PROBE_TOP3.spread_backward,
        spread_forward=EXP_3D_LOGIT_PROBE_TOP3.spread_forward,
        max_expanded_positions=EXP_3D_LOGIT_PROBE_TOP3.max_expanded_positions,
        beam_width=EXP_3D_LOGIT_PROBE_TOP3.beam_width,
        prior_weight=EXP_3D_LOGIT_PROBE_TOP3.prior_weight,
        top_n=args.top_n,
    )

    def handle_line(line: str, engine: ChewingEngine | None) -> None:
        if args.zhuyin_only:
            parts: list[str] = []
            for seg in parse_input(line):
                if seg.kind == "literal":
                    parts.append(seg.text)
                else:
                    parts.append(keys_to_zhuyin(seg.text))
            out = " ".join(p for p in parts if p)
            print(out)
            if args.copy and out:
                copy_osc52(out)
                print("(已透過 OSC 52 複製到剪貼簿)", file=sys.stderr)
            return

        assert engine is not None
        _print_result(
            engine,
            line,
            scorer=scorer,
            beam_cfg=beam_cfg,
            show_candidates=args.candidates,
            top_k=args.top_k,
            copy=args.copy,
        )

    engine = None if args.zhuyin_only else ChewingEngine(lib_path=args.lib_path)
    try:
        if not sys.stdin.isatty():
            for raw in sys.stdin:
                line = raw.rstrip("\r\n")
                if line:
                    handle_line(line, engine)
            return 0

        mode = f"LM Beam Search ({Path(resolved_model).name})" if (scorer and resolved_model) else "純 libchewing"
        print(
            f"E2C REPL [{mode}]（輸入注音亂碼按 Enter，標點/英文用 `...` 包裹，Ctrl+D 離開）",
            file=sys.stderr,
        )
        try:
            import readline  # noqa: F401  # enables ←/→/Backspace/history editing in input()
        except ImportError:
            pass
        while True:
            try:
                line = input("> ")
            except EOFError:
                print(file=sys.stderr)
                break
            except KeyboardInterrupt:
                print(file=sys.stderr)
                break
            if not line:
                continue
            handle_line(line, engine)
    finally:
        if engine is not None:
            engine.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
