#!/usr/bin/env bash
set -Eeuo pipefail
trap 'echo "Ошибка в строке $LINENO: $BASH_COMMAND" >&2' ERR

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
ROOT="$PWD"
BUILD_JOBS="${BUILD_JOBS:-12}"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf -- "$TMP_DIR"' EXIT

# 1. Системные зависимости
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
    ca-certificates curl wget gnupg bzip2 unzip zip xz-utils git \
    build-essential cmake ninja-build tcl \
    libeigen3-dev libz3-dev z3 zlib1g-dev libzstd-dev \
    libedit-dev libncurses-dev libssl-dev libpcre2-dev \
    libcurl4-openssl-dev libxml2-dev graphviz \
    openjdk-25-jdk-headless

source /etc/os-release
if [[ "${VERSION_CODENAME:-}" == noble ]] && ! apt-cache show llvm-21 >/dev/null 2>&1; then
    sudo curl -fsSL https://apt.llvm.org/llvm-snapshot.gpg.key \
        -o /usr/share/keyrings/apt.llvm.org.asc
    echo "deb [signed-by=/usr/share/keyrings/apt.llvm.org.asc] https://apt.llvm.org/noble/ llvm-toolchain-noble-21 main" \
        | sudo tee /etc/apt/sources.list.d/llvm-21.list >/dev/null
    sudo apt-get update
fi

sudo apt-get install -y llvm-21 llvm-21-dev llvm-21-tools clang-21

# 2. Установка Miniconda и создание окружения
ENV_NAME="disser_env"

# Ищем установленную Conda, в том числе вне текущего PATH.
if ! command -v conda >/dev/null 2>&1; then
    for prefix in "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniforge3" /opt/conda; do
        if [[ -x "$prefix/bin/conda" ]]; then
            export PATH="$prefix/bin:$PATH"
            break
        fi
    done
fi

if ! command -v conda >/dev/null 2>&1; then
    echo "=== Miniconda ==="
    curl -fsSL https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh \
        -o "$TMP_DIR/miniconda.sh"
    bash "$TMP_DIR/miniconda.sh" -b -p "$HOME/miniconda3"
    export PATH="$HOME/miniconda3/bin:$PATH"
fi

# В неинтерактивном Bash conda activate требует инициализации shell.
set +u
CONDA_BASE="$(conda info --base)"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda init bash

if ! conda env list | awk -v name="$ENV_NAME" '$1 == name { found=1 } END { exit !found }'; then
    conda create -y --override-channels -c conda-forge \
        -n "$ENV_NAME" python=3.11 pip
fi

conda activate "$ENV_NAME"
set -u

python -c 'import sys; sys.exit("Для disser_env необходим Python 3.11") if sys.version_info[:2] != (3, 11) else None'

export PATH="/usr/lib/llvm-21/bin:$CONDA_PREFIX/bin:$PATH"
export JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64

# LLVM 21 доступен и при последующей активации окружения Conda.
mkdir -p "$CONDA_PREFIX/etc/conda/activate.d" "$CONDA_PREFIX/etc/conda/deactivate.d"
cat > "$CONDA_PREFIX/etc/conda/activate.d/prog_repr_llvm.sh" <<'ACTIVATE'
if [[ "$PATH" != /usr/lib/llvm-21/bin:* ]]; then
    export PATH="/usr/lib/llvm-21/bin:$PATH"
    export _PROG_REPR_LLVM_ADDED=1
fi
ACTIVATE
cat > "$CONDA_PREFIX/etc/conda/deactivate.d/prog_repr_llvm.sh" <<'DEACTIVATE'
if [[ "${_PROG_REPR_LLVM_ADDED:-}" == 1 ]]; then
    export PATH="${PATH#/usr/lib/llvm-21/bin:}"
    unset _PROG_REPR_LLVM_ADDED
fi
DEACTIVATE

# 3. Python-зависимости
python -m pip install --upgrade pip
python -m pip install -r requirements.txt cmake==4.2.3 jupyterlab==4.6.4

# Проверяем Adam в новом процессе Python, а не в старом ядре Jupyter.
TORCH_TEST='import torch; torch.optim.Adam(torch.nn.Linear(2, 1).parameters()); print("PyTorch Adam OK:", torch.__version__)'
if ! python -c "$TORCH_TEST"; then
    python -m pip install --force-reinstall --no-deps torch==2.15.0
    python -c "$TORCH_TEST"
fi

# 4. Joern
echo "=== Joern ==="
JOERN_DIR="$CONDA_PREFIX/opt/joern"

if [[ ! -d "$JOERN_DIR" ]]; then
    curl -fL \
        https://github.com/joernio/joern/releases/download/v4.0.715/joern-cli-linux-x86_64.zip \
        -o "$TMP_DIR/joern.zip"
    mkdir -p "$TMP_DIR/joern" "$(dirname "$JOERN_DIR")"
    unzip -q "$TMP_DIR/joern.zip" -d "$TMP_DIR/joern"
    mv "$TMP_DIR/joern" "$JOERN_DIR"
fi

joern_parse="$(find "$JOERN_DIR" -name joern-parse -print -quit)"
: "${joern_parse:?joern-parse не найден в каталоге Joern}"
JOERN_BIN="$(dirname "$joern_parse")"

for tool in joern-parse joern-export; do
    chmod u+x "$JOERN_BIN/$tool"
    printf '#!/usr/bin/env bash\nexport JAVA_HOME=%q\nexport PATH=%q:"$PATH"\nexec %q "$@"\n' \
        "$JAVA_HOME" "$JOERN_BIN" "$JOERN_BIN/$tool" > "$TMP_DIR/$tool"
    install -m 755 "$TMP_DIR/$tool" "$CONDA_PREFIX/bin/$tool"
done

# Клонирование фиксированного коммита и применение патча.
prepare_repo() {
    local url="$1" dir="$2" commit="$3" patch="$4"

    if [[ ! -d "$dir" ]]; then
        git clone "$url" "$dir"
        git -C "$dir" checkout --detach "$commit"
    fi

    if [[ "$(git -C "$dir" rev-parse HEAD)" != "$commit" ]]; then
        echo "В $dir другой коммит. Ожидается $commit." >&2
        return 1
    fi

    if ! git -C "$dir" apply --reverse --check "$patch" 2>/dev/null; then
        git -C "$dir" apply "$patch"
    fi
}

# 5. IR2Vec
echo "=== IR2Vec ==="
prepare_repo https://github.com/IITH-Compilers/IR2Vec.git IR2Vec \
    "$(cat patches/ir2vec_commit.txt)" "$ROOT/patches/ir2vec_llvm21.patch"

cmake -S IR2Vec -B IR2Vec/build \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLVM_DIR="$(llvm-config-21 --cmakedir)" \
    -DLT_LLVM_INSTALL_DIR="$(llvm-config-21 --prefix)"
cmake --build IR2Vec/build -j "$BUILD_JOBS"

# 6. SVF
echo "=== SVF ==="
prepare_repo https://github.com/SVF-tools/SVF.git SVF \
    "$(cat patches/svf_commit.txt)" "$ROOT/patches/svf_vfg.patch"

(
    cd SVF
    LLVM_DIR="$(llvm-config-21 --prefix)" \
        SVF_BUILD_JOBS="$BUILD_JOBS" bash build.sh rtti
)

# 7. Подготовка датасета
echo "=== Dataset ==="
if [[ ! -d ml-guided-static-analysis ]]; then
    git clone https://github.com/TimurGilmutpr/ml-guided-static-analysis.git
fi

if [[ ! -f ml-guided-static-analysis/dataset/dataset.csv ]]; then
    (
        cd ml-guided-static-analysis
        bash prepare_dataset.sh
    )
fi

# 8. Установка библиотеки и ядра Jupyter
python -m pip install -e ".[notebook,dev]"
python -m pip check
python -m ipykernel install --user \
    --name "$(basename "$CONDA_PREFIX")" \
    --display-name "Python ($(basename "$CONDA_PREFIX"))"

echo "Установка завершена."
echo "Откройте новый терминал и выполните:"
echo "  conda activate $ENV_NAME"
echo "  jupyter lab"
echo "Если Jupyter был открыт, перезапустите сервер и ядро."



