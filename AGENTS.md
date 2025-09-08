# AGENTS.md

Purpose
-------

This document defines code generation and documentation conventions for this repository so contributions remain consistent and easy to maintain.

General Principles
------------------

- Prefer clarity over cleverness. Keep implementations simple and focused on the task.
- Use Python type hints for all public functions and dataclasses.
- Follow PEP 8 for style and naming: `snake_case` for functions/variables, `CamelCase` for classes, and `UPPER_CASE` for constants.
- Use `pathlib.Path` for filesystem paths. Avoid hard-coded OS-specific separators.
- Handle errors explicitly with clear exceptions. The CLI may `print` user-facing messages; library code should not `print`.
- Keep functions small and cohesive. Extract helpers when logic gets long or mixed.
- Avoid one-letter variable names except for conventional indices (`i`, `j`, `k`) in short scopes.

Comments & Docstrings (Required)
---------------------------------

- All symbols (such as commas, parentheses, and colons) must be English half-width symbols, not Chinese full-width symbols.
- Use Google-style docstrings with triple double quotes `"""`.
- Public functions, methods, classes, and modules must have docstrings. Internal helpers (`_name`) should have a docstring if non-trivial.
- Docstrings should include:
  - A concise summary line (one sentence ending with a period).
  - `Args:` with parameter descriptions.
  - `Returns:` describing return values.
  - `Raises:` if the function may raise exceptions.
  - For `torch.Tensor` and `numpy.ndarray`, explicitly specify shape and dtype. If `torch.Tensor`, include device if relevant.
- Keep language concise. Chinese descriptions are welcome, but punctuation must remain half-width English.

Function Docstring Example
--------------------------

```python
def some_function(arg1: np.ndarray, arg2: "torch.Tensor", arg3: int) -> tuple[np.ndarray, float]:
    """
    Code explanation.

    Args:
        arg1: 参数解释, numpy.ndarray 形状为 (H, W) 或 (H, W, C), dtype=uint8/float32.
        arg2: 参数解释, torch.Tensor 形状为 (N, C, H, W), dtype=float32, device=cpu/cuda.
        arg3: 参数解释, 整数参数, 用于控制阈值或迭代次数.

    Returns:
        ret1: 返回值解释, numpy.ndarray 形状为 (H, W) 或 (H, W, C), dtype 与输入匹配.
        ret2: 返回值解释, float 标量, 表示评分或损失.

    Raises:
        ValueError: 当输入形状或取值不合法时.
    """
    ...
```

Class Docstring Example
-----------------------

```python
class ExampleAligner:
    """
    对齐器类, 负责估计相似变换并应用到图像.

    Attributes:
        n_features: ORB 关键点数量, int.
        ransac_thresh: RANSAC 重投影阈值, float, 单位为像素.
    """

    def __init__(self, n_features: int = 2000, ransac_thresh: float = 2.0) -> None:
        self.n_features = n_features
        self.ransac_thresh = ransac_thresh
```

Module Docstring Template
-------------------------

```python
"""
模块简述. 说明该模块提供的主要功能与关键概念.

Notes:
    - OpenCV 使用 BGR 通道顺序.
    - 所有像素坐标以列为 x, 行为 y, 原点在左上角.
"""
```

Inline Comments
---------------

- Prefer docstrings over inline comments for explaining interfaces.
- Use inline comments sparingly for non-obvious logic. Do not narrate obvious code.
- Keep comments up to date when code changes.

Error Handling & Messages
-------------------------

- Validate inputs early and raise `ValueError` or `TypeError` with actionable messages.
- File I/O functions should raise `FileNotFoundError` or `IOError` as appropriate.
- CLI commands should surface errors clearly and exit non-zero when a hard failure occurs; warn and continue for per-file issues where feasible.

Data Conventions
----------------

- Image arrays are `numpy.ndarray` with shapes `(H, W)` for grayscale or `(H, W, 3)` for color. Unless stated otherwise, color uses BGR to match OpenCV.
- Coordinates are floats in pixel units; `(cx, cy)` denotes `(x, y)` as `(col, row)`.
- Randomized procedures should use a fixed seed when determinism is important in tests or reproducible outputs.

CLI Conventions
---------------

- Subcommands should be verbs (`detect`, `crop`, `align`, `process`).
- Arguments use `--kebab-case` with clear help text and sane defaults.
- CLI functions should be thin, delegating logic to library modules.

Todos & Notes
-------------

- Use `TODO(name): description` for follow-ups, optionally with date `YYYY-MM-DD`.
- Example: `# TODO(alice, 2025-09-08): Support RAW (CR2/NEF) via rawpy.`

