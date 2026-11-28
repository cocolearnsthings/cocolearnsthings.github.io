# cocolearnsthings

A blog built with [Hugo](https://gohugo.io/) and the [PaperMod](https://github.com/adityatelange/hugo-PaperMod) theme, deployed to GitHub Pages via GitHub Actions.

## Directory breakdown

```
.
|-- archetypes/       # Templates used when scaffolding new content (`hugo new content ...`)
|-- assets/
|   |-- css/extended/custom.css  # Site styles; PaperMod loads them after its own CSS
|   |-- images/       # Images for templates to resize with `resources.Get`
|-- content/
|   |-- _index.md     # Home page intro
|   |-- photos/       # Images shown in the home page photo grid
|   |-- posts/        # Blog posts — write your writing here
|-- data/             # Structured data files (YAML/JSON/TOML) available to templates
|-- i18n/             # Translation strings
|-- layouts/          # Custom template overrides for the theme
|   |-- home.html     # Home page: intro, photo grid, 3 latest posts
|-- static/           # Files copied as-is to the site root (images, favicon, etc.)
|-- themes/PaperMod/  # PaperMod theme (git submodule)
|-- hugo.toml         # Site configuration
|-- .github/workflows/hugo.yml  # CI workflow that builds and deploys to GitHub Pages
```

## Local dev

Install Hugo (extended version):

```bash
brew install hugo
```

Run the dev server:

```bash
hugo server -D
```

Then open **http://localhost:1313/**.

- `-D` includes draft posts — omit it to preview only what would actually be published
- The server live-reloads as you edit files under `content/`

## Writing a new post

```bash
hugo new content posts/my-post-title.md
```

This creates a new file in `content/posts/` using the archetype in `archetypes/default.md`. Set `draft = false` in the front matter when it's ready to publish.

## Deployment

Pushing to `main` triggers `.github/workflows/hugo.yml`, which builds the site and publishes it to GitHub Pages. Make sure the repo's **Settings → Pages → Source** is set to **GitHub Actions**.
