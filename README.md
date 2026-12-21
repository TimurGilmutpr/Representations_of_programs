# Representations of Programs (prog-repr)

Python-библиотека для построения статистических, векторных и графовых представлений программ на C/C++ и LLVM IR. Предоставляет единый интерфейс обработки отдельных программ и датасетов без привязки к конкретному формату разметки.

## Запуск

Для запуска необходим Docker. Для использования NVIDIA GPU дополнительно нужны драйвер NVIDIA и настроенная поддержка GPU в Docker. На CPU библиотека также может работать.

### 1. Клонирование и сборка

```bash
git clone https://github.com/TimurGilmutpr/Representations_of_programs.git
cd Representations_of_programs

docker build --progress=plain --build-arg BUILD_JOBS=12 -t prog-repr:0.1.0 .
```


### 2. Запуск контейнера

```bash
mkdir -p generated_data

docker run -d \
    --name prog-repr \
    --gpus all \
    -p 127.0.0.1:8888:8888 \
    -v "$(pwd)/mycert.pem:/home/dev/mycert.pem:ro" \
    -v "$(pwd)/mykey.key:/home/dev/mykey.key:ro" \
    -v "$(pwd)/generated_data:/home/dev/project/generated_data" \
    prog-repr:0.1.0
```


После изменения Dockerfile или исходников пересоберите образ. Чтобы запустить контейнер из нового образа, сохраните изменённые ноутбуки, удалите старый контейнер командой `docker rm -f prog-repr` и повторите `docker run`.

## Поддерживаемые представления

| Тип | Представления |
| --- | --- |
| Статистические | LLVM Statistics, CFG Statistics, AutoPhase-based |
| Последовательности | Opcode Sequence |
| Векторные | Opcode TF-IDF, IR2Vec (Symbolic / Flow-Aware), Code2Vec embedding |
| Графовые | CFG, ICFG, DFG, PDG, Call Graph, VFG, SVFG, AST, CPG, ProGraML-like |
| Контексты путей | Code2Vec contexts |

AutoPhase, ProGraML-like и Code2Vec адаптированы под задачи проекта. Для TF-IDF и обучаемых эмбеддингов параметры и словари следует формировать на обучающей выборке.

## Пример использования

В терминале JupyterLab можно скомпилировать собственный C/C++-файл в LLVM IR:

```bash
clang-21 -O0 -S -emit-llvm example.c -o example.ll
```

Построение CFG одной программы:

```python
from pathlib import Path
from prog_repr import ProgramSample
from prog_repr.methods import CFGMethod

sample = ProgramSample(id="example", ir_path=Path("example.ll"))
graph = CFGMethod().transform(sample)
```

Построение CFG для десяти программ подготовленного датасета:

```python
from pathlib import Path
from prog_repr import Dataset, Representation
from prog_repr.datasets import load_csv_dataset
from prog_repr.methods import CFGMethod

BASE = Path("ml-guided-static-analysis/dataset")
dataset = load_csv_dataset(
    csv_path=BASE / "dataset.csv",
    ir_column="path",
    base_dir=BASE.parent.resolve(),
)
dataset = Dataset(dataset.samples[:10])

cfg_df = Representation(
    method=CFGMethod(), dataset=dataset
).build().to_dataframe()
```

Примеры остальных представлений и конфигураций внешних инструментов находятся в ноутбуках. Использование Juliet в демонстрации не ограничивает библиотеку этим датасетом.

## Структура проекта

```text
prog_repr/
├── core/                 # Общие интерфейсы, типы и обработка датасетов
├── configs/              # Конфигурации внешних инструментов
├── datasets/             # Загрузчики данных
├── methods/              # Реализации представлений
├── utils/                # Вспомогательные функции
└── code2vec_model.py
patches/                  # Зафиксированные коммиты и патчи IR2Vec/SVF
Dockerfile
.dockerignore
pyproject.toml
requirements.txt
lib_test_10.ipynb
lib_test_all.ipynb
```

## Автор

Тимур Гильмутдинов
