import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET

from pathlib import Path

import networkx as nx

from ..core.sample import ProgramSample
from ..core.method import RepresentationMethod
from ..core.specification import RepresentationSpec
from ..configs.joern import JoernConfig


class CPGMethod(RepresentationMethod[nx.MultiDiGraph]):

    def __init__(self, config: JoernConfig):

        self.config = config

        parse = shutil.which(str(config.parse))
        export = shutil.which(str(config.export))

        if parse is None or export is None:
            raise RuntimeError("Joern executables not found")

        self.parse_binary = Path(parse).resolve()
        self.export_binary = Path(export).resolve()

    @property
    def spec(self) -> RepresentationSpec:

        return RepresentationSpec(
            name="cpg",
            input_formats=(".c", ".cpp", ".cc", ".cxx", ".c++"),
            output_format="graph",
            output_type=nx.MultiDiGraph
        )

    def supports(self, sample: ProgramSample) -> bool:

        source = sample.source_path

        return (
            source is not None
            and source.suffix.lower() in self.spec.input_formats
            and source.is_file()
        )

    def transform(
        self,
        sample: ProgramSample
    ) -> nx.MultiDiGraph:

        if not self.supports(sample):
            raise ValueError("Incompatible CPG input")

        graph = self.extract_cpg_graph(sample)

        self.spec.validate_output(graph)

        return graph

    def _frontend_args(
        self,
        sample: ProgramSample,
        cwd: Path
    ) -> list[str]:

        source = sample.source_path.resolve()

        result = [
            "--include",
            str(source.parent)
        ]

        args = iter(sample.compiler_args)

        for arg in args:

            if arg in {"-D", "-I"}:

                value = next(args, None)

                if not value or value.startswith("-"):
                    raise ValueError(f"Missing value for {arg}")

                option = arg

            elif arg.startswith("-D") or arg.startswith("-I"):

                option = arg[:2]
                value = arg[2:]

            else:

                raise ValueError(
                    f"Unsupported compiler argument for Joern: {arg}"
                )

            if option == "-D":

                if "=" not in value:
                    value = f"{value}=1"

                result.extend([
                    "--define",
                    value
                ])

            elif option == "-I":

                include_path = Path(value)

                if not include_path.is_absolute():
                    include_path = cwd / include_path

                result.extend([
                    "--include",
                    str(include_path.resolve())
                ])

        result.extend(self.config.frontend_args)

        return result

    def extract_cpg_graph(
        self,
        sample: ProgramSample
    ) -> nx.MultiDiGraph:

        source = sample.source_path.resolve()

        cwd = (
            self.config.working_directory.resolve()
            if self.config.working_directory is not None
            else source.parent
        )

        frontend_args = self._frontend_args(
            sample,
            cwd
        )

        with tempfile.TemporaryDirectory() as tmpdir:

            tmpdir = Path(tmpdir)

            # 1. Подготовка входного файла

            input_dir = tmpdir / "source"
            input_dir.mkdir()

            shutil.copy2(
                source,
                input_dir / source.name
            )

            cpg_path = tmpdir / "cpg.bin"
            export_path = tmpdir / "export"

            # 2. Генерация CPG

            parse_result = subprocess.run(
                [
                    str(self.parse_binary),
                    str(input_dir),
                    "--language", self.config.language,
                    "--output", str(cpg_path),
                    "--frontend-args",
                    *frontend_args
                ],
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=self.config.timeout
            )

            if (
                parse_result.returncode != 0
                or not cpg_path.is_file()
            ):

                raise RuntimeError(
                    f"Joern parse failed: {source}\n"
                    f"{parse_result.stdout}\n"
                    f"{parse_result.stderr}"
                )

            # 3. Экспорт CPG

            export_result = subprocess.run(
                [
                    str(self.export_binary),
                    str(cpg_path),
                    "--repr", "all",
                    "--format", "graphml",
                    "--out", str(export_path)
                ],
                capture_output=True,
                text=True,
                timeout=self.config.timeout
            )

            if export_result.returncode != 0:

                raise RuntimeError(
                    f"Joern export failed: {source}\n"
                    f"{export_result.stdout}\n"
                    f"{export_result.stderr}"
                )

            # 4. Поиск GraphML независимо от расширения

            exported_files = [
                p for p in export_path.rglob("*")
                if p.is_file()
            ]

            graph_files = []

            for file in exported_files:

                try:

                    with file.open("rb") as stream:

                        _, root = next(
                            ET.iterparse(
                                stream,
                                events=("start",)
                            )
                        )

                        if root.tag.split("}")[-1] == "graphml":
                            graph_files.append(file)

                except (ET.ParseError, StopIteration):
                    continue

            if len(graph_files) != 1:

                raise RuntimeError(
                    f"Unexpected GraphML files: {graph_files}\n"
                    f"Exported files: {exported_files}\n"
                    f"STDOUT: {export_result.stdout}\n"
                    f"STDERR: {export_result.stderr}"
                )

            # 5. Преобразование в NetworkX

            graph = nx.read_graphml(
                graph_files[0],
                force_multigraph=True
            )

            if graph.number_of_nodes() == 0:
                raise ValueError(f"Empty CPG: {source}")

            if not graph.is_directed():
                raise ValueError(f"Unexpected undirected CPG: {source}")

            graph.graph["graph_type"] = "CPG"
            graph.graph["source"] = str(source)

            return graph