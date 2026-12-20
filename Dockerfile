# Используем свежий образ с Ubuntu 24.04 и CUDA 13.2
FROM nvidia/cuda:13.2.0-base-ubuntu24.04

# Отключаем интерактивные запросы apt
ENV DEBIAN_FRONTEND=noninteractive
ARG BUILD_JOBS=12
ARG JOERN_VERSION=v4.0.715
ARG TORCH_INDEX_URL=""

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# Системные зависимости и LLVM 21
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl wget gnupg bzip2 unzip zip xz-utils git \
    build-essential cmake ninja-build tcl \
    libeigen3-dev libz3-dev z3 zlib1g-dev libzstd-dev \
    libedit-dev libncurses-dev libssl-dev libpcre2-dev \
    libcurl4-openssl-dev libxml2-dev graphviz \
    openjdk-25-jdk-headless \
    && curl -fsSL https://apt.llvm.org/llvm-snapshot.gpg.key \
       -o /usr/share/keyrings/apt.llvm.org.asc \
    && echo "deb [signed-by=/usr/share/keyrings/apt.llvm.org.asc] https://apt.llvm.org/noble/ llvm-toolchain-noble-21 main" \
       > /etc/apt/sources.list.d/llvm-21.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
       llvm-21 llvm-21-dev llvm-21-tools clang-21 \
    && rm -rf /var/lib/apt/lists/*

# Miniconda и Python 3.11
ENV CONDA_DIR=/opt/conda

RUN curl -fsSL https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh \
    -o /tmp/miniconda.sh \
    && bash /tmp/miniconda.sh -b -p "${CONDA_DIR}" \
    && rm /tmp/miniconda.sh \
    && "${CONDA_DIR}/bin/conda" create -y --override-channels -c conda-forge \
       -n disser_env python=3.11 pip \
    && "${CONDA_DIR}/bin/conda" clean -afy

# PATH важен для prepare_dataset.sh: clang, clang++ и llvm-config должны быть версии 21.
ENV PATH="/usr/lib/llvm-21/bin:/opt/conda/envs/disser_env/bin:/opt/conda/bin:${PATH}"
ENV JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64

RUN if ! getent group 1000 >/dev/null; then groupadd -g 1000 dev; fi \
    && if getent passwd 1000 >/dev/null; then \
        old_user="$(getent passwd 1000 | cut -d: -f1)"; \
        if [ "$old_user" != dev ]; then \
            usermod -l dev -d /home/dev -m -s /bin/bash "$old_user"; \
        fi; \
        usermod -g 1000 dev; \
    else \
        useradd -m -u 1000 -g 1000 -s /bin/bash dev; \
    fi \
    && mkdir -p /home/dev/project/generated_data \
    && chown -R dev:1000 /home/dev /opt/conda

# Joern (без интерактивного установщика).
# Архив для Linux x86_64. Версию можно заменить через --build-arg.
RUN mkdir -p /opt/joern \
    && curl -fL "https://github.com/joernio/joern/releases/download/${JOERN_VERSION}/joern-cli-linux-x86_64.zip" \
       -o /tmp/joern-cli.zip \
    && unzip -q /tmp/joern-cli.zip -d /opt/joern \
    && rm /tmp/joern-cli.zip \
    && joern_parse="$(find /opt/joern -name joern-parse -print -quit)" \
    && test -n "$joern_parse" \
    && ln -s "$(dirname "$joern_parse")" /opt/joern-path \
    && test -x /opt/joern-path/joern-parse \
    && test -x /opt/joern-path/joern-export

ENV PATH="/opt/joern-path:${PATH}"

USER dev
WORKDIR /home/dev/project

# Зависимости Python и CMake, использованный в рабочем окружении.
COPY --chown=dev:1000 requirements.txt ./
RUN python -m pip install --no-cache-dir --upgrade pip \
    && if [ -n "${TORCH_INDEX_URL}" ]; then \
        python -m pip install --no-cache-dir torch==2.15.0 --index-url "${TORCH_INDEX_URL}"; \
    fi \
    && python -m pip install --no-cache-dir -r requirements.txt \
       cmake==4.2.3 jupyterlab==4.6.4

# IR2Vec: зафиксированный коммит и собственный патч для LLVM 21.
COPY --chown=dev:1000 patches/ ./patches/

RUN git clone https://github.com/IITH-Compilers/IR2Vec.git IR2Vec \
    && git -C IR2Vec checkout --detach "$(cat patches/ir2vec_commit.txt)" \
    && git -C IR2Vec apply --check ../patches/ir2vec_llvm21.patch \
    && git -C IR2Vec apply ../patches/ir2vec_llvm21.patch \
    && cmake -S IR2Vec -B IR2Vec/build \
       -DCMAKE_BUILD_TYPE=Release \
       -DLLVM_DIR="$(llvm-config-21 --cmakedir)" \
       -DLT_LLVM_INSTALL_DIR="$(llvm-config-21 --prefix)" \
    && cmake --build IR2Vec/build -j "${BUILD_JOBS}"

# SVF: зафиксированный коммит, LLVM 21 с RTTI, Z3 скачивает build.sh.
RUN git clone https://github.com/SVF-tools/SVF.git SVF \
    && git -C SVF checkout --detach "$(cat patches/svf_commit.txt)" \
    && cd SVF \
    && test "$(llvm-config-21 --has-rtti)" = YES \
    && LLVM_DIR="$(llvm-config-21 --prefix)" SVF_BUILD_JOBS="${BUILD_JOBS}" bash build.sh rtti

# Подготовка Juliet: копируются только скрипты, не готовый датасет.
# prepare_dataset.sh сам скачивает архив, проверяет SHA256 и формирует dataset.csv.
COPY --chown=dev:1000 docker/dataset/ ./ml-guided-static-analysis/

RUN cd ml-guided-static-analysis \
    && clang --version \
    && clang++ --version \
    && bash prepare_dataset.sh

# Установка библиотеки и ноутбук.
COPY --chown=dev:1000 pyproject.toml README.md ./
COPY --chown=dev:1000 prog_repr/ ./prog_repr/
COPY --chown=dev:1000 lib_test_10.ipynb ./

RUN python -m pip install --no-cache-dir -e ".[notebook,dev]" \
    && python -m pip check \
    && python -c "import prog_repr.methods; print('prog_repr OK')" \
    && python -m ipykernel install --user --name disser_env --display-name "Python (disser_env)"

EXPOSE 8888

# TLS-файлы монтируются при docker run, не копируются в образ.
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--certfile=/home/dev/mycert.pem", "--keyfile=/home/dev/mykey.key"]
