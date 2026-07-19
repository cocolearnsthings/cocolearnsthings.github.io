# cocolearnsthings

A blog built with [Hugo](https://gohugo.io/) and the [PaperMod](https://github.com/adityatelange/hugo-PaperMod) theme, deployed to GitHub Pages via GitHub Actions.

## Directory breakdown

```
.
|-- archetypes/       # Templates used when scaffolding new content (`hugo new content ...`)
|-- assets/           # Files processed by Hugo's pipeline (e.g. Sass, bundled JS)
|-- content/
|   |-- posts/        # Blog posts — write your writing here
|   |-- search.md      # Search page (provided by PaperMod)
|-- data/             # Structured data files (YAML/JSON/TOML) available to templates
|-- i18n/             # Translation strings
|-- layouts/          # Custom template overrides for the theme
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

Then open **http://localhost:1313/cocolearnsthings/** (the `/cocolearnsthings/` path comes from the configured `baseURL`).

- `-D` includes draft posts — omit it to preview only what would actually be published
- The server live-reloads as you edit files under `content/`

## Writing a new post

```bash
hugo new content posts/my-post-title.md
```

This creates a new file in `content/posts/` using the archetype in `archetypes/default.md`. Set `draft = false` in the front matter when it's ready to publish.

## Deployment

Pushing to `main` triggers `.github/workflows/hugo.yml`, which builds the site and publishes it to GitHub Pages. Make sure the repo's **Settings → Pages → Source** is set to **GitHub Actions**.
