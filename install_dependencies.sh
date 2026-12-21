#!/usr/bin/env bash
set -eo pipefail

cd "$(dirname "$0")"
ROOT="$PWD"
BUILD_JOBS=12

# 1. Системные зависимости
sudo apt-get update

sudo apt-get install -y --no-install-recommends \
    ca-certificates curl wget gnupg bzip2 unzip zip xz-utils git \
    build-essential cmake ninja-build tcl \
    libeigen3-dev libz3-dev z3 zlib1g-dev libzstd-dev \
    libedit-dev libncurses-dev libssl-dev libpcre2-dev \
    libcurl4-openssl-dev libxml2-dev graphviz \
    openjdk-25-jdk-headless

# Репозиторий LLVM для Ubuntu 24.04, если LLVM 21 недоступен
if ! apt-cache show llvm-21 >/dev/null 2>&1; then
    source /etc/os-release
    if [ "$VERSION_CODENAME" != noble ]; then
        echo "LLVM 21 не найден в репозиториях Ubuntu"
        exit 1
    fi

    sudo curl -fsSL https://apt.llvm.org/llvm-snapshot.gpg.key \
        -o /usr/share/keyrings/apt.llvm.org.asc

    echo "deb [signed-by=/usr/share/keyrings/apt.llvm.org.asc] https://apt.llvm.org/noble/ llvm-toolchain-noble-21 main" \
        | sudo tee /etc/apt/sources.list.d/llvm-21.list

    sudo apt-get update
fi

sudo apt-get install -y \
    llvm-21 llvm-21-dev llvm-21-tools clang-21

# 2. Miniconda
if ! command -v conda >/dev/null \
    && [ ! -x "$HOME/miniconda3/bin/conda" ]; then

    wget -O /tmp/miniconda.sh \
        https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh

    bash /tmp/miniconda.sh -b -p "$HOME/miniconda3"
    rm /tmp/miniconda.sh
fi

if command -v conda >/dev/null; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
else
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
fi

# Создание окружения
if ! conda run -n disser_env python --version >/dev/null 2>&1; then
    conda create -y --override-channels -c conda-forge \
        -n disser_env python=3.11 pip
fi

conda activate disser_env

python -c 'import sys; assert sys.version_info[:2] == (3, 11)'

export PATH="/usr/lib/llvm-21/bin:$PATH"
export JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64

# 3. Python-зависимости
python -m pip install --upgrade pip
python -m pip install -r requirements.txt \
    cmake==4.2.3 jupyterlab==4.6.4

# 4. Joern
JOERN_DIR="$CONDA_PREFIX/opt/joern"

if [ ! -d "$JOERN_DIR" ]; then
    mkdir -p "$JOERN_DIR"

    curl -fL \
        https://github.com/joernio/joern/releases/download/v4.0.715/joern-cli-linux-x86_64.zip \
        -o /tmp/joern-cli.zip

    unzip -q /tmp/joern-cli.zip -d "$JOERN_DIR"
    rm /tmp/joern-cli.zip
fi

JOERN_BIN="$(dirname "$(find "$JOERN_DIR" -name joern-parse -print -quit)")"

# Команды Joern будут доступны при активации Conda
for tool in joern joern-parse joern-export; do
    test -x "$JOERN_BIN/$tool"
    if [ ! -e "$CONDA_PREFIX/bin/$tool" ] \
        && [ ! -L "$CONDA_PREFIX/bin/$tool" ]; then
        printf '#!/usr/bin/env bash\nexport JAVA_HOME=%q\nexport PATH=%q:"$PATH"\nexec %q "$@"\n' \
            "$JAVA_HOME" "$JOERN_BIN" "$JOERN_BIN/$tool" \
            > "$CONDA_PREFIX/bin/$tool"

        chmod +x "$CONDA_PREFIX/bin/$tool"
    fi
done

# Клонирование репозитория и применение патча
prepare_repo() {
    local url="$1" dir="$2" commit="$3" patch="$4"

    if [ ! -d "$dir" ]; then
        git clone "$url" "$dir"
        git -C "$dir" checkout --detach "$commit"
    fi

    test "$(git -C "$dir" rev-parse HEAD)" = "$commit"

    if ! git -C "$dir" apply --reverse --check "$patch" 2>/dev/null; then
        git -C "$dir" apply "$patch"
    fi
}

# 5. IR2Vec
prepare_repo \
    https://github.com/IITH-Compilers/IR2Vec.git \
    IR2Vec \
    "$(cat patches/ir2vec_commit.txt)" \
    "$ROOT/patches/ir2vec_llvm21.patch"

cmake -S IR2Vec -B IR2Vec/build \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLVM_DIR="$(llvm-config-21 --cmakedir)" \
    -DLT_LLVM_INSTALL_DIR="$(llvm-config-21 --prefix)"

cmake --build IR2Vec/build -j "$BUILD_JOBS"

# 6. SVF
prepare_repo \
    https://github.com/SVF-tools/SVF.git \
    SVF \
    "$(cat patches/svf_commit.txt)" \
    "$ROOT/patches/svf_vfg.patch"

test "$(llvm-config-21 --has-rtti)" = YES

(
    cd SVF

    LLVM_DIR="$(llvm-config-21 --prefix)" \
        SVF_BUILD_JOBS="$BUILD_JOBS" \
        bash build.sh rtti
)

# 7. Подготовка датасета
if [ ! -d ml-guided-static-analysis ]; then
    git clone https://github.com/TimurGilmutpr/ml-guided-static-analysis.git
fi

if [ ! -f ml-guided-static-analysis/dataset/dataset.csv ]; then
    (
        cd ml-guided-static-analysis
        bash prepare_dataset.sh
    )
fi

# 8. Установка библиотеки
python -m pip install -e ".[notebook,dev]"
python -m pip check

python -m ipykernel install --user \
    --name disser_env \
    --display-name "Python (disser_env)"

mkdir -p generated_data

echo "Установка завершена."
echo "Выполните: conda activate disser_env"
