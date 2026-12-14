# Representations of Programs

Исследовательская библиотека для построения векторных и графовых представлений программ на C/C++ и LLVM IR.

**Статус проекта:** в разработке. Реализуются и проверяются базовые методы представления программ. Экспериментальная оценка и дальнейшее расширение библиотеки находятся в процессе разработки.

## Представления программ

| Векторные представления | Графовые представления |
| --- | --- |
| LLVM Statistics | CFG |
| Opcode TF-IDF | ICFG |
| CFG Structural Features | Call Graph |
| AutoPhase-based | DFG |
| IR2Vec Symbolic | VFG |
| IR2Vec Flow-Aware | SVFG |
| Code2Vec-based | PDG |
| | ProGraML-like |
| | AST |
| | CPG |

Реализации AutoPhase, ProGraML и code2vec адаптированы под задачи проекта. Их полная эквивалентность оригинальным реализациям не установлена.

## Окружение

- Linux
- Python 3.11
- LLVM / Clang 21.1.8
- llvmlite, NumPy, pandas, scikit-learn, NetworkX, PyTorch
- IR2Vec, SVF, Joern

## Установка

### Системные зависимости

```bash
sudo apt update
sudo apt install build-essential cmake ninja-build git \
    llvm-21 llvm-21-dev clang-21 libeigen3-dev \
    libz3-dev z3 libzstd-dev libedit-dev \
    libcurl4-openssl-dev graphviz
```

### Как исполнять

```bash
conda create -n disser_env python=3.11
conda activate disser_env
pip install -r requirements.txt
```

### Внешние инструменты

Для извлечения отдельных представлений необходимо установить и настроить:

- [IR2Vec](https://github.com/IITH-Compilers/IR2Vec) — векторные представления LLVM IR;
- [SVF](https://github.com/SVF-tools/SVF) — межпроцедурный анализ и графы потока значений;
- [Joern](https://github.com/joernio/joern) — Code Property Graph;
- Clang — извлечение AST.

Для сборки IR2Vec с LLVM 21 используются изменения исходного кода, сохранённые в каталоге `patches/`. Пути к исполняемым файлам внешних инструментов должны соответствовать настройкам класса `Representations`.

## Основные компоненты

- `REPRESENATATION_LIB.py` — извлечение представлений программ.
- `CODE2VEC_MODEL.py` — адаптация нейросетевой архитектуры code2vec.
- `lib_test.ipynb` — примеры использования и проверки методов.
- `patches/` — изменения внешних инструментов для совместимости с окружением проекта.

## Экспериментальные данные

Для предварительной проверки используется Juliet Test Suite, включающий в текущей выборке 4704 программных образца из категорий CWE-23, CWE-78 и CWE-134. Пока взял то, что смог собрать для En&T 2026

## Дальнейшая разработка

- Проверка корректности и воспроизводимости представлений.
- Оценка вычислительной сложности и времени извлечения признаков.
- Исследование методов векторизации графов.
- Сравнение представлений для задач статического анализа.
- Разработка представления запросов достижимости.

## Автор

Тимур Гильмутдинов