import shutil
import subprocess
import tempfile

from pathlib import Path

import networkx as nx
from networkx.drawing.nx_pydot import read_dot

from ..configs.svf import SVFConfig


class SVFTool:

    def __init__(self, config: SVFConfig):

        self.config = config

    def _extapi_args(self) -> list[str]:

        if self.config.extapi is None:
            return []

        path = self.config.extapi.expanduser().resolve()

        if not path.is_file():
            raise FileNotFoundError(path)

        return [f"-extapi={path}"]

    def extract_svf_graphs(
        self,
        path: Path
    ) -> dict[str, nx.MultiDiGraph]:

        path = Path(path).resolve()

        binary = self.config.wpa.expanduser().resolve()

        with tempfile.TemporaryDirectory() as tmpdir:

            tmpdir = Path(tmpdir)

            subprocess.run(
                [
                    str(binary),
                    "-ander",
                    "-svfg",
                    "-dump-icfg",
                    "-dump-vfg",
                    "-dump-callgraph",
                    *self._extapi_args(),
                    str(path)
                ],
                cwd=tmpdir,
                check=True,
                capture_output=True,
                text=True,
                timeout=self.config.timeout
            )

            files = {
                "icfg_graph": "icfg_initial.dot",
                "call_graph": "callgraph_final.dot",
                "svfg_graph": "svfg_final.dot"
            }

            graphs = {}

            for name, filename in files.items():

                dot_path = tmpdir / filename

                if not dot_path.is_file():
                    raise FileNotFoundError(dot_path)

                graphs[name] = read_dot(dot_path)

            return graphs

    def extract_vfg_graph(
        self,
        path: Path
    ) -> nx.MultiDiGraph:

        path = Path(path).resolve()

        if self.config.svf_ex is None:
            raise ValueError("svf-ex is not configured")

        binary = self.config.svf_ex.expanduser().resolve()

        with tempfile.TemporaryDirectory() as tmpdir:

            tmpdir = Path(tmpdir)

            bc_path = tmpdir / "input.bc"

            if path.suffix.lower() == ".bc":

                shutil.copy2(path, bc_path)

            elif path.suffix.lower() == ".ll":

                subprocess.run(
                    [
                        str(self.config.llvm_as),
                        str(path),
                        "-o",
                        str(bc_path)
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=self.config.timeout
                )

            else:
                raise ValueError("LLVM IR or bitcode is required")

            subprocess.run(
                [
                    str(binary),
                    *self._extapi_args(),
                    str(bc_path)
                ],
                cwd=tmpdir,
                check=True,
                capture_output=True,
                text=True,
                timeout=self.config.timeout
            )

            dot_path = tmpdir / "vfg_full.dot"

            if not dot_path.is_file():
                raise FileNotFoundError(dot_path)

            graph = read_dot(dot_path)

            graph.graph["graph_type"] = "VFG"

            return graph