# Representations of Programs (prog-repr)

Исследовательская Python-библиотека для построения представлений программ на C/C++ и LLVM IR. Предоставляет общий интерфейс извлечения статистических признаков, последовательностей, векторных и графовых представлений без привязки к конкретному датасету.

Библиотека разрабатывается в рамках исследования методов машинного обучения для статического анализа программ. На текущем этапе основная задача — построение представлений программ.

## Поддерживаемые представления

| Представление | Класс | Вход | Результат |
| --- | --- | --- | --- |
| LLVM Statistics | `LLVMStatsMethod` | LLVM IR | Словарь признаков |
| Opcode Sequence | `OpcodeSequenceMethod` | LLVM IR | Список опкодов |
| Opcode TF-IDF | `TFIDFMethod` | LLVM IR | Разреженный вектор |
| CFG Statistics | `CFGFeaturesMethod` | LLVM IR | Словарь признаков |
| AutoPhase-based | `AutoPhaseMethod` | LLVM IR | Вектор из 56 признаков |
| IR2Vec Symbolic / Flow-Aware | `IR2VecMethod` | LLVM IR | Вектор |
| CFG | `CFGMethod` | LLVM IR | Граф NetworkX |
| ICFG | `ICFGMethod` | LLVM IR | Граф NetworkX |
| Call Graph | `CallGraphMethod` | LLVM IR | Граф NetworkX |
| SVFG | `SVFGMethod` | LLVM IR | Граф NetworkX |
| VFG | `VFGMethod` | LLVM IR | Граф NetworkX |
| DFG | `DFGMethod` | LLVM IR | Граф NetworkX |
| PDG | `PDGMethod` | LLVM IR | Граф NetworkX |
| AST | `ASTMethod` | C/C++, при сопоставлении — также LLVM IR | Граф NetworkX |
| CPG | `CPGMethod` | C/C++ | Граф NetworkX |
| Code2Vec contexts | `Code2VecContextsMethod` | C/C++ и AST | Контексты путей |
| Code2Vec embedding | `Code2VecEmbeddingMethod` | Контексты путей / образец | Вектор обученной модели |
| ProGraML-like | `ProGraMLMethod` | LLVM IR | Граф NetworkX |

Реализации AutoPhase, code2vec и ProGraML-like адаптированы под задачи проекта. Полная эквивалентность оригинальным реализациям не установлена. Для получения содержательных эмбеддингов Code2Vec необходима обученная модель и соответствующие словари.

## 1. Рабочее окружение

Указаны версии из рабочего окружения автора, в котором выполнялась проверка представлений.

| Компонент | Версия |
| --- | --- |
| ОС | Ubuntu 26.04.1 LTS, x86-64 |
| Python | 3.11.18 |
| Системные LLVM и Clang | 21.1.8 |
| llvmlite | 0.50.0 (встроенный LLVM 22.1.0) |
| CMake | 4.2.3 |
| OpenJDK | 25.0.5.1 |
| Системный Z3 | 4.13.3 |
| Z3, скачанный сборочным скриптом SVF | 4.15.4 |
| PyTorch | 2.15.0 (в окружении автора — CUDA 13.2) |

LLVM, используемый Python-пакетом llvmlite, и системный LLVM — разные компоненты. Системный LLVM 21 нужен для компиляции программ, сборки IR2Vec и SVF. Замена его на LLVM 22 только из-за версии llvmlite не требуется.

Для GPU необходима подходящая сборка PyTorch и совместимый драйвер. GPU не обязателен для графовых представлений; модель Code2Vec может работать на CPU.

## 2. Клонирование проекта

```bash
git clone https://github.com/TimurGilmutpr/Representations_of_programs.git
cd Representations_of_programs
```

Команды установки внешних инструментов ниже выполняются из корня проекта, если не указано иное.

## 3. Системные зависимости

Для Ubuntu с доступными пакетами LLVM 21:

```bash
sudo apt update

sudo apt install build-essential cmake ninja-build git curl wget \
    xz-utils unzip zip tcl \
    llvm-21 llvm-21-dev llvm-21-tools clang-21 \
    libeigen3-dev libz3-dev z3 \
    zlib1g-dev libzstd-dev libedit-dev libncurses-dev \
    libssl-dev libpcre2-dev libcurl4-openssl-dev \
    graphviz openjdk-25-jdk
```

Если дистрибутив не предоставляет пакеты LLVM 21, используйте подходящий репозиторий с [apt.llvm.org](https://apt.llvm.org/). Не заменяйте версию Clang в командах без проверки совместимости.

```bash
llvm-config-21 --version
llvm-config-21 --prefix
llvm-config-21 --cmakedir
llvm-config-21 --has-rtti
clang-21 --version
cmake --version
z3 --version
java -version
```

Для приведённого ниже режима сборки SVF требуется LLVM с RTTI (`--has-rtti` должен вывести `YES`).

## 4. Python-окружение

Создание окружения с Conda:

```bash
conda create -n disser_env python=3.11
conda activate disser_env

python -m pip install --upgrade pip
```

Для повторения проверенного набора прямых зависимостей:

```bash
python -m pip install -r requirements.txt
python -m pip install -e ".[notebook,dev]"
```

`requirements.txt` содержит версии, обнаруженные в рабочем окружении, но не полный список транзитивных зависимостей. Доступность всех этих сборок в выбранном индексе и установка в чистом окружении отдельно не проверены.

Для обычной установки без фиксации остальных пакетов:

```bash
python -m pip install -e .
```

Дополнительные зависимости для запуска ноутбуков:

```bash
python -m pip install -e ".[notebook]"
```

Для разработки и форматирования:

```bash
python -m pip install -e ".[dev]"
```

Параметр `-e` устанавливает пакет в редактируемом режиме: изменения исходного кода доступны без повторной установки.

### PyTorch и CUDA

В окружении автора установлена версия `torch==2.15.0` со сборкой CUDA 13.2. Если требуемая сборка не доступна из используемого индекса либо нужна CPU-версия, выберите команду установки на [официальной странице PyTorch](https://pytorch.org/get-started/locally/). Для воспроизведения исходного окружения нужна именно совместимая сборка указанной версии; при установке другой версии это следует учитывать.

Проверка:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
python -c "from llvmlite import binding as llvm; print(llvm.llvm_version_info)"
python -c "import prog_repr; import prog_repr.methods; print('prog_repr OK')"
```

При работе через VS Code / Jupyter выберите ядро `disser_env`. При необходимости зарегистрируйте его:

```bash
python -m ipykernel install --user --name disser_env --display-name "Python (disser_env)"
```

## 5. IR2Vec: сборка с LLVM 21 и применение патча

Используется оригинальная исследовательская реализация из репозитория [IITH-Compilers/IR2Vec](https://github.com/IITH-Compilers/IR2Vec), а не одноимённый Python-пакет.

Зафиксированный коммит:

```text
76b3142a5d845d9d7caef548698f47a7a372e8c8
```

Код оригинальной реализации адаптирован для сборки с LLVM 21. Изменения сохранены в проекте:

```text
patches/ir2vec_commit.txt
patches/ir2vec_llvm21.patch
```

Патч изменяет `src/CMakeLists.txt` и `src/FlowAware.cpp`.

### Клонирование и применение патча

```bash
git clone https://github.com/IITH-Compilers/IR2Vec.git IR2Vec

git -C IR2Vec checkout --detach 76b3142a5d845d9d7caef548698f47a7a372e8c8

git -C IR2Vec apply --check ../patches/ir2vec_llvm21.patch
git -C IR2Vec apply ../patches/ir2vec_llvm21.patch
```

Не применяйте патч повторно к уже изменённым файлам. Проверка того, что обратное применение возможно, без изменения исходников:

```bash
git -C IR2Vec apply --reverse --check ../patches/ir2vec_llvm21.patch
```

### Сборка

```bash
cmake -S IR2Vec -B IR2Vec/build \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLVM_DIR="$(llvm-config-21 --cmakedir)" \
    -DLT_LLVM_INSTALL_DIR="$(llvm-config-21 --prefix)"

cmake --build IR2Vec/build -j "$(nproc)"
```

Сборка запускается из корневого CMake-проекта IR2Vec, как в инструкции upstream. В рабочем CMakeCache автора зафиксировано `LLVM_DIR=/usr/lib/llvm-21/lib/cmake/llvm`, тип сборки — Release. Команда выше сформирована по этим параметрам и [инструкции IR2Vec](https://github.com/IITH-Compilers/IR2Vec#building-from-source); чистая повторная сборка по ней ещё не проверена.

Ожидаемый исполняемый файл:

```text
IR2Vec/build/bin/ir2vec
```

Проверка:

```bash
test -x IR2Vec/build/bin/ir2vec && echo "IR2Vec OK"
IR2Vec/build/bin/ir2vec --help
```

## 6. SVF: сборка с LLVM 21

[SVF](https://github.com/SVF-tools/SVF) используется для построения ICFG, Call Graph, SVFG и VFG.

Зафиксированный коммит (также в `patches/svf_commit.txt`):

```text
a6e2f0af1e18bb73b0f1a7e070dd5ac16f1e7113
```

```bash
git clone https://github.com/SVF-tools/SVF.git SVF

git -C SVF checkout --detach a6e2f0af1e18bb73b0f1a7e070dd5ac16f1e7113

cd SVF

LLVM_DIR="$(llvm-config-21 --prefix)" \
SVF_BUILD_JOBS=12 \
bash build.sh rtti

cd ..
```

Число потоков `SVF_BUILD_JOBS` можно уменьшить в зависимости от доступной памяти. Сборочный скрипт использует установленный LLVM 21. В рабочем запуске он самостоятельно скачал и распаковал Z3 4.15.4 в `SVF/z3.obj`. Системный Z3 4.13.3 не использовался как вручную заданный `Z3_DIR`.

Для этого коммита SVF собственный патч в проекте не предусмотрен.

После сборки необходимы:

```text
SVF/Release-build/bin/wpa
SVF/Release-build/bin/svf-ex
SVF/Release-build/lib/extapi.bc
```

Проверка:

```bash
ls -l SVF/Release-build/bin/{wpa,svf-ex}
ls -l SVF/Release-build/lib/extapi.bc
```

## 7. Joern: установка для CPG

Для построения CPG используются утилиты `joern-parse` и `joern-export` из [Joern](https://github.com/joernio/joern).

На машине автора они доступны из `/usr/local/bin`, Java — OpenJDK 25.0.5.1. Точный тег установленного выпуска Joern пока не зафиксирован.

Вариант установки готового выпуска по [официальной инструкции Joern](https://docs.joern.io/installation/):

```bash
mkdir -p "$HOME/joern-install"
cd "$HOME/joern-install"

curl -fL https://github.com/joernio/joern/releases/latest/download/joern-install.sh \
    -o joern-install.sh

chmod u+x joern-install.sh
./joern-install.sh --interactive
```

После выполнения установщика убедитесь, что каталог с исполняемыми файлами добавлен в `PATH`. Если использованы другие пути, их можно указать в `JoernConfig`.

```bash
command -v joern-parse
command -v joern-export
joern --version
```

При отсутствии поддержки флага `--version` номер выпуска можно посмотреть при запуске `joern`. Для точного воспроизведения следует заменить `latest` на тег проверенного выпуска; установка последнего выпуска может изменить поведение CPG.

Вернитесь в корень проекта для запуска Python-примеров.

## 8. Использование библиотеки

### 8.1. Построение представления одной программы

Подготовим небольшой образец LLVM IR:

```bash
cat > example.c <<'C'
int maximum(int a, int b) {
    return a > b ? a : b;
}
C

clang-21 -O0 -S -emit-llvm example.c -o example.ll
```

```python
from pathlib import Path
from prog_repr import ProgramSample
from prog_repr.methods import CFGMethod

sample = ProgramSample(
    id="example",
    ir_path=Path("example.ll").resolve(),
    source_path=Path("example.c").resolve(),
)

method = CFGMethod()
graph = method.transform(sample)

print(method.spec)
print(graph.number_of_nodes(), graph.number_of_edges())
```

### 8.2. Построение представления датасета

```python
from prog_repr import Dataset, Representation
from prog_repr.methods import CFGMethod

dataset = Dataset([sample])

cfg_df = Representation(
    method=CFGMethod(),
    dataset=dataset,
).build().to_dataframe()

print(cfg_df)
```

Для числовых векторов и словарей колонку `representation` можно развернуть в таблицу признаков средствами pandas. Для графов сохраняйте объекты NetworkX в формате Pickle:

```python
cfg_df.to_pickle("cfg_df.pkl.gz")
```

Формат Excel не предназначен для сохранения структуры объектов NetworkX. Не загружайте Pickle-файлы из недоверенных источников.

### 8.3. Загрузка произвольного CSV

```python
from pathlib import Path
from prog_repr.datasets import load_csv_dataset

dataset = load_csv_dataset(
    csv_path="dataset/dataset.csv",
    ir_column="path",
    base_dir=Path.cwd(),
)
```

CSV должен содержать колонку с путём к LLVM IR. Остальные колонки могут использоваться как метаданные. Имена колонок настраиваются при загрузке. Для AST и CPG укажите соответствующие исходники и аргументы компиляции в `ProgramSample`.

Жёсткая привязка к CWE, меткам good/bad и структуре конкретного набора данных в ядре библиотеки не требуется.

### 8.4. Настройка внешних инструментов

IR2Vec:

```python
from pathlib import Path
from prog_repr.configs import IR2VecConfig
from prog_repr.methods import IR2VecMethod

method = IR2VecMethod(
    config=IR2VecConfig(
        binary=Path("IR2Vec/build/bin/ir2vec").resolve(),
        mode="sym",
        dimension=300,
        timeout=300,
    )
)

vector = method.transform(sample)
```

Для Flow-Aware используется `mode="fa"`.

SVF:

```python
from pathlib import Path
from prog_repr.configs import SVFConfig
from prog_repr.utils.svf import SVFTool
from prog_repr.methods import ICFGMethod

root = Path("SVF/Release-build").resolve()

config = SVFConfig(
    wpa=root / "bin/wpa",
    svf_ex=root / "bin/svf-ex",
    extapi=root / "lib/extapi.bc",
    llvm_as="llvm-as-21",
    timeout=300,
)

tool = SVFTool(config=config)

icfg = ICFGMethod(tool).transform(sample)
```

Для извлечения ICFG, Call Graph и SVFG за один запуск анализа:

```python
graphs = tool.extract_svf_graphs(sample.ir_path)
```

AST:

```python
from prog_repr.configs import ClangConfig
from prog_repr.methods import ASTMethod

method = ASTMethod(
    config=ClangConfig(
        clang="clang-21",
        clang_cpp="clang++-21",
        timeout=120,
    ),
    match_llvm_functions=True,
)

ast_graph = method.transform(sample)
```

Режим `match_llvm_functions=False` позволяет строить AST без LLVM IR. Аргументы препроцессора и include-пути передаются через `ProgramSample.compiler_args`.

CPG:

```python
from prog_repr.configs import JoernConfig
from prog_repr.methods import CPGMethod

method = CPGMethod(config=JoernConfig(timeout=300))
cpg = method.transform(sample)
```

### 8.5. Обучаемые представления

Методы, которым необходимо обучение на корпусе программ, используют интерфейс `FittableRepresentationMethod`.

```python
from prog_repr import Representation
from prog_repr.methods import TFIDFMethod

# train_dataset и test_dataset должны быть подготовлены заранее.
method = TFIDFMethod()
method.fit(train_dataset)

train_df = Representation(method=method, dataset=train_dataset).build().to_dataframe()
test_df = Representation(method=method, dataset=test_dataset).build().to_dataframe()
```

Обучать TF-IDF на полном датасете до разбиения train/test нельзя, если результаты используются для оценки качества классификации. Это также относится к словарям и параметрам модели Code2Vec.

## 9. Структура проекта

```text
prog_repr/
├── __init__.py
├── core/                 # ProgramSample, Dataset, Representation, интерфейсы
├── configs/              # Конфигурации внешних инструментов
├── datasets/             # Загрузчики данных
├── methods/              # Реализации представлений
├── utils/                # Вспомогательные операции LLVM и SVF
└── code2vec_model.py      # Модель и кодирование контекстов code2vec
patches/                   # Зафиксированные коммиты и патч IR2Vec
pyproject.toml             # Метаданные и зависимости пакета
requirements.txt           # Проверенные версии прямых зависимостей
README.md
```

Для добавления нового представления реализуется отдельный наследник `RepresentationMethod` с методами `supports`, `transform` и свойством `spec`. Изменять общую логику `Representation` при добавлении метода не нужно.

## 10. Ноутбуки и данные

Для работы с ноутбуками используется окружение `disser_env`. Тестовый сценарий на десяти программах (`lib_test_10.ipynb`) строит представления и сохраняет результаты в `generated_data/`.



## Автор

Тимур Гильмутдинов