# Representations of Programs (prog-repr)

Python-библиотека для построения статистических, векторных и графовых представлений программ на C/C++ и LLVM IR.

## Установка и запуск

```bash
git clone https://github.com/TimurGilmutpr/Representations_of_programs.git
cd Representations_of_programs
```

### Docker

```bash
docker build --progress=plain --build-arg BUILD_JOBS=12 -t prog-repr:0.1.0 .
mkdir -p generated_data
docker run -d --name prog-repr --gpus all \
    -p 127.0.0.1:8888:8888 \
    -v "$(pwd)/generated_data:/home/dev/project/generated_data" \
    prog-repr:0.1.0
docker logs prog-repr
```

Без NVIDIA GPU запустите контейнер без `--gpus all`.
JupyterLab доступен по адресу [http://localhost:8888](http://localhost:8888), токен — в логах контейнера.

### Без Docker (Ubuntu x86-64)

```bash
bash install_dependencies_final.sh
```

Скрипт устанавливает Miniconda (если отсутствует), создаёт окружение Python 3.11, устанавливает зависимости, применяет патчи, собирает инструменты и подготавливает датасет.



## Представления

- **Статистические:** LLVM Statistics, CFG Statistics, AutoPhase-based.
- **Последовательности:** Opcode Sequence, Code2Vec contexts.
- **Векторные:** Opcode TF-IDF, IR2Vec (Symbolic / Flow-Aware), Code2Vec embedding.
- **Графовые:** CFG, ICFG, DFG, PDG, Call Graph, VFG, SVFG, AST, CPG, ProGraML-like.

## Примеры использования

CFG одной программы:

```python
from pathlib import Path
from prog_repr import ProgramSample
from prog_repr.methods import CFGMethod

sample = ProgramSample(id="example", ir_path=Path("example.ll"))
graph = CFGMethod().transform(sample)
```

CFG для десяти программ датасета:

```python
from pathlib import Path
from prog_repr import Dataset, Representation
from prog_repr.datasets import load_csv_dataset
from prog_repr.methods import CFGMethod

base = Path("ml-guided-static-analysis/dataset")
dataset = load_csv_dataset(
    csv_path=base / "dataset.csv",
    ir_column="path",
    base_dir=base.parent.resolve(),
)
dataset = Dataset(dataset.samples[:10])
cfg_df = Representation(method=CFGMethod(), dataset=dataset).build().to_dataframe()
```

Примеры всех представлений: [lib_test_10.ipynb](lib_test_10.ipynb), [lib_test_all.ipynb](lib_test_all.ipynb).

## Структура

- `prog_repr/` — ядро библиотеки, методы, конфигурации и загрузчики датасетов.
- `patches/` — зафиксированные коммиты и патчи IR2Vec/SVF.
- `Dockerfile`, `install_dependencies_final.sh` — автоматизированная установка.