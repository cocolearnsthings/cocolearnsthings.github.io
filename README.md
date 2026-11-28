# cocolearnsthings

A blog built with [Hugo](https://gohugo.io/) and the [github-style](https://github.com/MeiK2333/github-style) theme, deployed to GitHub Pages via GitHub Actions.

## Directory breakdown

```
.
|-- archetypes/       # Templates used when scaffolding new content (`hugo new content ...`)
|-- assets/images/    # Source images (full-size avatar)
|-- content/
|   |-- _index.md     # Home page: title and README box text
|   |-- about.md      # About page (`layout = "about"`)
|   |-- posts/        # Blog posts. Write your writing here. Shown in the Writings tab.
|-- layouts/          # Overrides of github-style templates
|   |-- about.html    # About page: profile sidebar with the page content in the main column
|   |-- _partials/
|   |   |-- about-body.html    # About page content box
|   |   |-- header.html        # Top bar with the site title as text
|   |   |-- menus.html         # Desktop tabs: Overview, Writings, About
|   |   |-- mobile-menus.html  # Mobile tabs: Overview, Writings, About
|   |   |-- overview.html      # Home: README box and post calendar graph, no post list
|   |   |-- posts.html         # Writings list, including posts in subfolders such as a series
|   |   |-- user-profile.html  # Profile sidebar and main column
|-- static/           # Files copied as-is to the site root
|   |-- images/avatar.png  # 520px avatar for the profile sidebar
|-- themes/github-style/   # github-style theme (git submodule)
|-- hugo.toml         # Site configuration (author, bio and avatar are in [params])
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

## Theme overrides

The theme hard-codes the `post` section. This site uses `posts`. The overrides in
`layouts/_partials/` change this. When you update the theme (`git -C themes/github-style pull`),
compare each override with the theme file of the same name in
`themes/github-style/layouts/partials/` and copy the upstream changes across.

## Writing a new post

```bash
hugo new content posts/my-post-title.md
```

This creates a new file in `content/posts/` using the archetype in `archetypes/default.md`. Set `draft = false` in the front matter when it's ready to publish.

## Deployment

Pushing to `main` triggers `.github/workflows/hugo.yml`, which builds the site and publishes it to GitHub Pages. Make sure the repo's **Settings → Pages → Source** is set to **GitHub Actions**.
