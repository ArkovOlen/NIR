"""
Сгенерировать статическое изображение графа архитектуры из ONNX-файла.

В работе Netron используется для интерактивной визуализации архитектуры.
Поскольку среда выполнения headless, мы экспортируем граф в PNG через
GraphViz, чтобы PNG можно было приложить к отчёту.

Запуск:
    python -m src.render_netron --onnx models/mlp.onnx --out results/plots/netron_graph.png
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import onnx
from onnx.tools.net_drawer import GetOpNodeProducer, GetPydotGraph


def render(onnx_path: str, out_path: str) -> None:
    model = onnx.load(onnx_path)
    pydot_graph = GetPydotGraph(
        model.graph,
        name=model.graph.name or "MLP",
        rankdir="TB",
        node_producer=GetOpNodeProducer(
            embed_docstring=False,
            color="#dceefb",
            style="filled",
            fontname="Helvetica",
        ),
    )
    dot_path = Path(out_path).with_suffix(".dot")
    pydot_graph.write_dot(str(dot_path))

    # рендерим через системный dot (graphviz)
    dot_bin = shutil.which("dot")
    if dot_bin is None:
        raise RuntimeError("graphviz `dot` not found in PATH")
    subprocess.run(
        [dot_bin, "-Tpng", str(dot_path), "-o", out_path],
        check=True,
    )
    print(f"Rendered ONNX graph: {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="models/mlp.onnx")
    ap.add_argument("--out", default="results/plots/netron_graph.png")
    args = ap.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    render(args.onnx, args.out)


if __name__ == "__main__":
    main()
