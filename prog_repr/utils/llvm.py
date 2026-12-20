from pathlib import Path
from llvmlite import binding as llvm


def load_module(path):

    path = Path(path)

    if path.suffix.lower() == ".bc":
        module = llvm.parse_bitcode(path.read_bytes())
    else:
        module = llvm.parse_assembly(
            path.read_text(encoding="utf-8")
        )

    module.verify()

    return module