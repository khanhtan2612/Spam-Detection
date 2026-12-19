import argparse
import os
from pathlib import Path
import sys

import nbformat
from nbclient import NotebookClient

from scripts.ipynb_to_markdown import convert_notebook

CELL_TIMEOUT = 3600


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Chạy notebook từ đầu rồi xuất báo cáo Markdown.")
    parser.add_argument("--notebook", type=Path, default=Path("svd_pca_spam.ipynb"))
    args = parser.parse_args()
    notebook_path = args.notebook.resolve()
    root = notebook_path.parent

    runtime = root / ".jupyter_runtime"
    runtime.mkdir(exist_ok=True)
    os.environ["JUPYTER_RUNTIME_DIR"] = str(runtime)
    os.environ["IPYTHONDIR"] = str(runtime / "ipython")
    os.environ["MPLCONFIGDIR"] = str(root / ".mplconfig")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(max(1, (os.cpu_count() or 2) // 2)))

    notebook = nbformat.read(notebook_path, as_version=4)
    client = NotebookClient(notebook, timeout=CELL_TIMEOUT, kernel_name="python3",
                            resources={"metadata": {"path": str(root)}})
    client.create_kernel_manager().kernel_spec.argv[0] = sys.executable
    print(f"Đang chạy notebook bằng: {sys.executable}", flush=True)
    executed = client.execute()
    nbformat.write(executed, notebook_path)
    report = convert_notebook(notebook_path, root / "KET_QUA_MO_HINH.md")
    count = sum(cell.cell_type == "code" for cell in executed.cells)
    print(f"Đã chạy thành công {count} ô code: {notebook_path.name}")
    print(f"Báo cáo: {report}")


if __name__ == "__main__":
    main()
