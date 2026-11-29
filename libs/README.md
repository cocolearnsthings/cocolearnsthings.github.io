# libs

Code, environments and results behind the blog posts. Hugo does not build this directory.

Each project is a self-contained uv project with its own `README.md`, `pyproject.toml` and `uv.lock`.
Projects do not share an environment. A change to the pins of one project does not change other projects.

## Projects

| Project | Posts | What it does |
|---|---|---|
| [`math-and-gpus/`](math-and-gpus/) | [Math and GPUs](../content/posts/math-and-gpus/) | Measures `A @ (B + C)` against `A @ B + A @ C` on an H100 with cuBLAS, Triton, CUDA and CUTLASS kernels. Linux x86_64 only. |

## Run a project

Read the `README.md` of the project first. Most projects need a GPU. The usual commands are:

```bash
cd libs/<project>
uv sync --locked --no-active
```

## Add a project

1. Make `libs/<project>/`. Use the name of the post folder or series folder in `content/posts/`.
2. Add a `README.md`, a `pyproject.toml` and a `uv.lock` (`uv init`, then `uv add ...`).
3. Commit the results that the post cites (CSV, JSON, Markdown tables). Do not commit `.venv/`, logs or large profiler traces.
   `libs/.gitignore` ignores the usual build and environment files.
4. Add a row to the table above.
5. In the post, link to the files on GitHub, for example
   `https://github.com/cocolearnsthings/cocolearnsthings.github.io/blob/main/libs/<project>/<file>`.
