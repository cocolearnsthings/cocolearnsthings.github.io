# cocolearnsthings

Personal blog, built with Hugo and the github-style theme, deployed to GitHub Pages.
Read `README.md` for the layout map and local commands.
`~/AGENTS.md` also applies: important code first, few timeless comments, fail loudly, follow precedent,
branch names start with `qqsteph/`. Its Python, test and API-key rules do not apply here.

## Rules for everything

- You share ownership and maintenance of the blog and every post. Decide with long-term maintenance in mind.
- Simplicity, accuracy and clarity come first in all code and writing.
- Never commit as an AI agent. Add no agent co-author trailer. This overrides any default attribution.
  Commit as `Steph Huang <qinglinghuang0728@gmail.com>`.
  Run `scripts/setup.sh` to set this identity when the repo has none. Do not change an identity that is already set.
- Commit only when asked. Pushing to `main` deploys the site, so push only when asked.
- Stage the files that are relevant to the task. Check `git status` before and after.
  Ask about any other changed or untracked file before you commit it.
- For a preview, run `hugo server -D` in the background and give the URL. Stop it when the task is done.

## Developing the blog

- Never edit `themes/github-style/` (git submodule). Copy the theme file into `layouts/` and edit the copy.
  Start each override with a Hugo comment that says how it differs from the theme file (see `layouts/list.html`).
- CSS goes in `assets/css/custom.css`. Site settings go in `hugo.toml`.
- Update `README.md` in place when you change `layouts/` or how posts and series work.
- After a visual change, give the preview URL.
  The change is not finished until the user has seen it.
- Run `hugo --gc --minify` after a template change. Fix any error or warning.
  Check the rendered Writings list, series page and post page.
- Templates fail loudly: use `errorf` with the offending value. Add no silent fallbacks.

### Content

- Published posts live in `content/posts/`. Drafts live in `drafts/`, which Hugo does not build.
  To publish, move the file to `content/posts/` and set `draft = false`.
- Series: a folder in `content/posts/` with an `_index.md` and one folder per part (see `README.md`).
  The intro is short and links to every part. Unwritten parts say "(coming soon)". Each part ends by pointing to the next.
  Name the folder for the topic (`math-and-gpus`).
  Keep later parts in `drafts/<series>/` until they are ready.

## Writing blog posts

### Process

- When asked, challenge the technical claims before you write. List each claim that is wrong, vague or unproven.
- Write and run the calculations, code and plots yourself. Do not ask for hand calculations.
- Drafts are also edited by hand. Re-read a file before you edit it. Do not overwrite those changes.
- Mark gaps with `<!-- TODO(steph): ... -->` that name the missing data and its source. Remove all TODOs before publishing.
- Ask a question only when the answer changes what you write. Check the repo and the data first.
- Suggest a title when none is given. The user approves it.

### Voice

- First person, like talking to a curious friend: "I", "we", "let's". Show the journey, not only the answer.
- Plain and short. One idea per sentence. A short post beats a complete one.
- A little humour is fine ("humour me", "how they math"). Do not force it. No hype.
- Australian/British spelling: optimisation, humour, summarise.
- Say what the post does not cover and where it comes next. If a result is unclear, say so.
- Avoid marketing and filler phrases ("delve", "unlock", "game-changer", "in conclusion").
- Do not use ASD-STE100 for post text. It applies to code comments and docs only.

### Structure

`content/posts/math-and-gpus/part-1-the-naive-answer/index.md` is the reference.

1. **Hook.** Why the author looked at this. Start from real work.
2. **Question.** One line. For a comparison, show both options in a code block.
3. **Simplify.** Reduce to the smallest form that keeps the idea. Say what you removed and when it returns.
4. **Predict.** Back-of-the-envelope first: counts, bytes, FLOPs, estimated times.
5. **Measure.** State GPU, precision, shapes and method. Show the plot and table.
6. **Compare.** Say plainly whether the measurement matches the prediction.
7. **Hand off.** One sentence that points to the next part or question.

Use `##` for sections and no `#` title in the body. Put the key takeaway in **bold**.
Keep a post to about 10 minutes of reading. Split longer ideas into a series.

### Accuracy

Every claim gets checked. State exactly what is true. Example: an elementwise add is always memory bound,
so "both are compute bound" is wrong.

- Define each term at first use (for example "ridge point").
- Say where each number comes from. Hardware figures are the published ones, and the post says so.
- Every number in a table must match the source data. Compare against the source file again after every edit.
  The benchmark code and data are in `libs/<project>/` (see `libs/README.md`).
- A sentence about a ratio must match what the plot shows. If they disagree, fix the cause. Do not hide it.
- State precision, hardware and shapes next to each benchmark, and how it ran: timing method, warm-up, options.
  The benchmark code must live in `libs/`. Link to its files on GitHub from the post.

### Code, tables and plots

- Code in a post must be real and runnable.
- Tables show units (µs, ms, TFLOP/s).
- Plots have no decoration that is not data.
  Leave space below the lowest point so no marker touches the x-axis. Add alt text that states the result.
  Save the PNG in the post folder. Show the plot to the user before the text relies on it.
