# cocolearnsthings

A blog built with [Hugo](https://gohugo.io/) and the [github-style](https://github.com/MeiK2333/github-style) theme, deployed to GitHub Pages via GitHub Actions.

## Directory breakdown

```
.
|-- archetypes/       # Templates used when scaffolding new content (`hugo new content ...`)
|-- assets/
|   |-- css/custom.css     # Site styles (series tiles, Coco image, `#half` post images, embedded HTML files)
|   |-- embeds/            # Standalone HTML files that posts show with the `embed` shortcode. Hugo rejects HTML files in content/.
|   |-- images/            # Source images (full-size avatar)
|-- content/
|   |-- _index.md     # Home page: title and README box text
|   |-- about.md      # About page (`layout = "about"`)
|   |-- posts/        # Blog posts. Write your writing here. Shown in the Writings tab.
|-- layouts/          # Overrides of github-style templates
|   |-- about.html    # About page: profile sidebar with the page content in the main column
|   |-- list.html     # List pages; a series folder inside posts/ renders like an article
|   |-- _partials/
|   |   |-- about-body.html    # About page content box
|   |   |-- extended_head.html # Loads assets/css/custom.css with a fingerprinted URL
|   |   |-- header.html        # Top bar with the site title as text
|   |   |-- menus.html         # Desktop tabs: Overview, Writings, About
|   |   |-- mobile-menus.html  # Mobile tabs: Overview, Writings, About
|   |   |-- overview.html      # Home: README box and post calendar graph, no post list
|   |   |-- posts.html         # Writings list: a series folder is one entry with its posts nested below it
|   |   |-- user-profile.html  # Profile sidebar (bio, GitHub link) and main column
|   |-- _shortcodes/
|   |   |-- embed.html         # `{{< embed src="demo.html" title="..." height="900" >}}`: an HTML file from assets/embeds/ in an iframe
|-- libs/             # Code, environments and results behind the posts. One uv project per post or series. Hugo does not build it.
|   |-- README.md          # Index of projects and how to add one
|   |-- math-and-gpus/     # GEMM benchmarks for the Math and GPUs series (H100, Linux x86_64)
|-- static/           # Files copied as-is to the site root
|   |-- images/avatar.png  # 520px avatar for the profile sidebar
|   |-- images/coco.png    # 128px picture of Coco for the About page
|-- AGENTS.md         # Rules for coding agents and anyone editing the blog: development and post writing
|-- scripts/setup.sh  # One-time setup for a clone: Hugo, theme submodule and commit identity
|-- themes/github-style/   # github-style theme (git submodule)
|-- hugo.toml         # Site configuration (author, bio, avatar and GitHub user are in [params])
|-- .github/workflows/hugo.yml  # CI workflow that builds and deploys to GitHub Pages
```

## Local dev

Run the setup script once after cloning. It installs Hugo with Homebrew, pulls the theme and sets the commit identity:

```bash
scripts/setup.sh
```

Run the dev server:

```bash
hugo server -D
```

Then open **http://localhost:1313/**.

- `-D` includes draft posts — omit it to preview only what would actually be published
- The server live-reloads as you edit files under `content/`

## Theme overrides

The theme hard-codes the `post` section. This site uses `posts`. The overrides in
`layouts/_partials/` change this. When you update the theme (`git -C themes/github-style pull`),
compare each override with the theme file of the same name in
`themes/github-style/layouts/partials/` and copy the upstream changes across.

## Writing a series

1. Make a folder under `content/posts/`, for example `content/posts/math-and-gpus/`.
2. Add `_index.md` to the folder with the main article: title, date and text.
   Do not name it `index.md`. Hugo then treats the parts as files of one article, and their pages disappear.
   Writings shows the main article as one entry. Its page renders like a normal article.
3. Put `<!--more-->` after the intro paragraph in `_index.md`. Writings shows only the text above it.
   Without it, relative links in the intro go to the wrong page on the Writings page.
4. Add each part as a folder with an `index.md`, for example `part-1-the-naive-answer/index.md`.
   Writings shows the part titles as links under the main article, oldest first. It does not show their text.
5. A companion page of a part (for example `part-2-variants/index.md`, the code behind Part 2) is also a folder with an `index.md`.
   Put `[build]` with `list = 'never'` in its front matter. Hugo then builds the page, but Writings does not show it as a part.
   Link to it from the part that it belongs to.

## Writing a new post

```bash
hugo new content posts/my-post-title.md
```

This creates a new file in `content/posts/` using the archetype in `archetypes/default.md`. Set `draft = false` in the front matter when it's ready to publish.

## Deployment

Pushing to `main` triggers `.github/workflows/hugo.yml`, which builds the site and publishes it to GitHub Pages. Make sure the repo's **Settings → Pages → Source** is set to **GitHub Actions**.
